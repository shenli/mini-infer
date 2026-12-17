from collections import defaultdict

import torch

from mini_infer.scheduler import Request
from mini_infer.scheduler.prefill import PrefillChunk
from mini_infer.forward_batch import (
    ForwardBatch,
    ForwardMode,
    ForwardTask,
    pack_prefill_inputs,
)
from mini_infer.kv_cache import (
    BatchedKVCache, PaddedDecodeKVCache, PagedKVCache, PagedKVCacheManager
)
from mini_infer.sampling import sample
from mini_infer.attention.base import (
    PagedAttentionBackend,
    PackedPrefillAttentionBackend,
)
from mini_infer.attention.context import (
    PagedDecodeContext,
    PackedPrefillContext,
)
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
    PackedPrefillMetadata,
)

from mini_infer.cuda_graph_runner import (
    CUDAGraphManager,
)
from mini_infer.forward_batch import (
    DecodeGraphInputs,
)
from mini_infer.attention.context import (
    StaticPagedDecodeContext,
)

class ModelRunner:
    """
    ModeRunner is like a execution framework, convert the scheduled batch tasks into the format which model can run, 
    then drive the model/gpu to run the forward tasks. Now it support the three APIs:
    
    * runner.run(requests, mode): for vanila prefill/decode tasks, the tasks will be run in this order: all decode tasks -> all prefill tasks
    * runner.run_prefill_chunks(chunks): for chunked prefill tasks
    * runner.run_mixed(decode_requests, prefill_chunks): for mixed decode/prefill tasks
    """
    def __init__(
        self, 
        model, 
        device, 
        eos_token_ids,
        *, 
        enable_padded_decode: bool = True,
        paged_backend: PagedAttentionBackend | None = None,
        packed_prefill_backend: (
            PackedPrefillAttentionBackend | None
        ) = None,
        kv_cache_manager: PagedKVCacheManager | None = None,
        cuda_graph_manager: CUDAGraphManager | None = None,
        enable_batched_kv_write: bool = False,
    ):
        self.model = model
        self.device = device
        self.eos_token_ids = eos_token_ids
        self.enable_padded_decode = enable_padded_decode

        self.paged_backend = paged_backend
        self.packed_prefill_backend = packed_prefill_backend

        self.kv_cache_manager = kv_cache_manager

        self.cuda_graph_manager = cuda_graph_manager
        if (
            cuda_graph_manager is not None
            and paged_backend is None
        ):
            raise ValueError(
                "CUDA Graph requires a paged decode backend"
            )

        self.enable_batched_kv_write = (
            enable_batched_kv_write
        )

        # for benchmark
        self.reset_stats()
        
    def reset_stats(self) -> None:

        self.forward_count = 0

        self.decode_forward_count = 0
        self.decode_request_count = 0

        self.prefill_forward_count = 0
        self.prefill_request_count = 0
        self.prefill_token_count = 0

        self.mixed_forward_count = 0

        self.cuda_graph_forward_count = 0
        self.eager_forward_count = 0
        
    @torch.inference_mode()
    def run(
        self,
        requests: list[Request],
        mode: ForwardMode,
    ) -> None:

        if not requests:
            return

        
        if (
            mode == ForwardMode.DECODE
            and self.paged_backend is not None
        ):
            # this is the M5: metadata+slots
            batch = self._prepare_paged_decode_batch(requests)
            self._forward(batch)
            return

        if (
            mode == ForwardMode.DECODE
            and self.enable_padded_decode
        ):
            # this is the M4: padding + mask
            batch = self._prepare_decode_batch(requests)

            self._forward(batch)

            return
        
        if (
            mode == ForwardMode.PREFILL
            and self.packed_prefill_backend is not None
        ):
            batch = self._prepare_packed_prefill_batch(
                requests
            )

            self._forward(batch)

            return

        # Existing grouped execution.
        groups = defaultdict(list)

        for req in requests:

            if req.kv_cache is None:
                raise RuntimeError("Missing KV cache")

            past_len = req.kv_cache.get_seq_length()

            input_len = (
                req.prompt_len
                if mode == ForwardMode.PREFILL
                else 1
            )

            groups[(past_len, input_len)].append(req)

        for group in groups.values():
            batch = self._prepare_batch(group, mode)
            self._forward(batch)


    @torch.inference_mode()
    def run_prefill_chunks(
        self,
        chunks: list[PrefillChunk],
    ) -> None:

        if not chunks:
            return

        if self.packed_prefill_backend is None:
            raise ValueError(
                "Chunked prefill requires a packed prefill backend"
            )

        requests = [
            chunk.request
            for chunk in chunks
        ]

        if len({
            req.request_id
            for req in requests
        }) != len(requests):
            raise ValueError(
                "A request may have only one chunk per batch"
            )

        batch = self._prepare_packed_prefill_batch(
            requests,
            chunks=chunks,
        )

        self._forward(batch)
    
    @torch.inference_mode()
    def run_mixed(
        self,
        decode_requests: list[Request],
        prefill_chunks: list[PrefillChunk],
    ) -> None:

        batch = self._prepare_mixed_batch(
            decode_requests=decode_requests,
            prefill_chunks=prefill_chunks,
        )

        self._forward(batch)


    def _prepare_batch(
        self,
        requests: list[Request],
        mode: ForwardMode,
    ) -> ForwardBatch:

        if mode == ForwardMode.PREFILL:
            ids = [
                req.prompt_ids
                for req in requests
            ]
        else:
            ids = [
                [req.output_ids[-1]]
                for req in requests
            ]

        input_ids = torch.tensor(
            ids,
            dtype=torch.long,
            device=self.device,
        )

        caches = [req.kv_cache for req in requests]

        kv_cache = (
            caches[0]
            if len(caches) == 1
            else BatchedKVCache(caches)
        )

        return ForwardBatch(
            mode=mode,
            requests=requests,
            input_ids=input_ids,
            kv_cache=kv_cache,
        )

    def _execute_model(
        self,
        batch: ForwardBatch,
    ) -> torch.Tensor:
        """
        Execute a prepared forward batch using either
        CUDA Graph or eager execution.

        CUDA Graph execution writes KV data on the GPU
        without updating per-request CPU-side cache state.
        The reserved slots are committed after replay.
        """

        graph_inputs = batch.cuda_graph_inputs

        if graph_inputs is not None:

            if batch.mode != ForwardMode.DECODE:
                raise RuntimeError(
                    "CUDA Graph only supports decode"
                )

            manager = self.cuda_graph_manager

            if manager is None:
                raise RuntimeError(
                    "CUDA Graph manager not configured"
                )

            # 1. Execute the captured model forward.
            logits = manager.run(
                input_ids=batch.input_ids,
                positions=batch.positions,
                write_slots=graph_inputs.write_slots,
                metadata=graph_inputs.metadata,
                max_kv_len=graph_inputs.max_kv_len,
            )

            if logits.shape[:2] != (
                len(batch.requests),
                1,
            ):
                raise RuntimeError(
                    "Unexpected CUDA Graph output shape"
                )

            # 2. Commit CPU-side KV cache state.
            for req in batch.requests:

                cache = req.kv_cache

                if not isinstance(cache, PagedKVCache):
                    raise RuntimeError(
                        "Expected PagedKVCache"
                    )

                cache.commit_append(1)

            self.cuda_graph_forward_count += 1

            return logits

        # Eager execution.
        logits = self.model(
            batch.input_ids,
            positions=batch.positions,
            mask=batch.attention_mask,
            kv_cache=batch.kv_cache,
            paged_context=batch.paged_context,
            last_token_only=True,
            last_token_indices=batch.last_token_indices,
        )

        if isinstance(
            batch.paged_context,
            StaticPagedDecodeContext,
        ):

            for req in batch.requests:

                cache = req.kv_cache

                if not isinstance(cache, PagedKVCache):
                    raise RuntimeError(
                        "Expected PagedKVCache"
                    )

                cache.commit_append(1)

        self.eager_forward_count += 1

        return logits


    def _forward(
        self,
        batch: ForwardBatch,
    ) -> None:

        # 1. Execute model forward.
        logits = self._execute_model(batch)[:, -1, :]

        if logits.size(0) != len(batch.requests):
            raise RuntimeError(
                "Logits and request counts must match"
            )

        # 2. Record statistics.
        self._record_forward_stats(batch)

        # 3. Determine which requests should sample.
        tokens = []
        sampled_requests = []

        if batch.tasks is not None:

            for i, task in enumerate(batch.tasks):

                req = task.request

                # Advance prefill progress for chunked
                # and mixed execution.
                if task.is_prefill and (
                    batch.mode == ForwardMode.MIXED
                    or batch.prefill_chunks is not None
                ):

                    req.advance_prefill(
                        task.query_len
                    )

                if not task.should_sample:
                    continue

                token = sample(
                    logits[i:i + 1],
                    req.sampling_params,
                )

                tokens.append(token)
                sampled_requests.append(req)

        else:

            # Legacy execution paths.
            if batch.prefill_chunks is not None:

                for chunk in batch.prefill_chunks:

                    chunk.request.advance_prefill(
                        chunk.num_tokens
                    )

            for i, req in enumerate(batch.requests):

                if batch.prefill_chunks is not None:

                    chunk = batch.prefill_chunks[i]

                    if not chunk.is_last:
                        continue

                token = sample(
                    logits[i:i + 1],
                    req.sampling_params,
                )

                tokens.append(token)
                sampled_requests.append(req)

        # 4. Intermediate-only chunks produce no tokens.
        if not tokens:
            return

        # 5. Transfer sampled token IDs to CPU.
        next_tokens = torch.cat(tokens).tolist()

        # 6. Update request states.
        for req, token_id in zip(
            sampled_requests,
            next_tokens,
            strict=True,
        ):

            req.append_token(
                token_id,
                self.eos_token_ids,
            )
    
    def _prepare_decode_batch(
        self,
        requests: list[Request],
    ) -> ForwardBatch:

        caches = []
        past_lengths = []
        input_ids = []

        for req in requests:

            if req.kv_cache is None:
                raise RuntimeError("Missing KV cache")

            if not req.output_ids:
                raise RuntimeError("Request has not completed prefill")

            caches.append(req.kv_cache)

            past_lengths.append(
                req.kv_cache.get_seq_length()
            )

            input_ids.append(
                [req.output_ids[-1]]
            )

        # [B, 1]
        input_ids = torch.tensor(
            input_ids,
            dtype=torch.long,
            device=self.device,
        )

        max_kv_len = max(past_lengths) + 1

        # [B]
        past_lengths = torch.tensor(
            past_lengths,
            dtype=torch.long,
            device=self.device,
        )

        # [B, 1]
        positions = past_lengths.unsqueeze(-1)

        # KV length after the current token is written.
        kv_lengths = past_lengths + 1

        # [T_max]
        key_positions = torch.arange(
            max_kv_len,
            device=self.device,
        )

        # [B, T_max]
        attention_mask = (
            key_positions.unsqueeze(0)
            < kv_lengths.unsqueeze(1)
        )

        # [B, 1, 1, T_max]
        attention_mask = attention_mask[:, None, None, :]

        return ForwardBatch(
            mode=ForwardMode.DECODE,
            requests=requests,
            input_ids=input_ids,
            positions=positions,
            attention_mask=attention_mask,
            kv_cache=PaddedDecodeKVCache(caches),
        )


    def _prepare_paged_decode_batch(
        self,
        requests: list[Request],
    ) -> ForwardBatch:

        if not requests:
            raise ValueError("Empty decode batch")

        caches = []
        input_ids = []
        past_lengths = []

        # 1. Collect and validate requests.
        for req in requests:

            cache = req.kv_cache

            if not isinstance(cache, PagedKVCache):
                raise ValueError(
                    "Paged attention requires PagedKVCache"
                )

            if not req.output_ids:
                raise ValueError(
                    "Request has not completed prefill"
                )

            caches.append(cache)

            past_lengths.append(
                cache.get_seq_length()
            )

            input_ids.append(
                [req.output_ids[-1]]
            )

        memory_pool = caches[0].memory_pool

        if any(
            cache.memory_pool is not memory_pool
            for cache in caches
        ):
            raise RuntimeError(
                "Requests must share the same memory pool"
            )

        # 2. Select the execution path before allocation.
        batch_size = len(requests)
        max_kv_len = max(past_lengths) + 1

        use_cuda_graph = (
            self.cuda_graph_manager is not None
            and self.cuda_graph_manager.can_run(
                batch_size,
                max_kv_len,
            )
        )

        if use_cuda_graph:

            if (
                self.cuda_graph_manager.memory_pool
                is not memory_pool
            ):
                raise RuntimeError(
                    "CUDA Graph KV pool mismatch"
                )

        # 3. Reserve one KV slot for each decode request.
        write_slots = []

        for cache in caches:

            slots = self._reserve_kv_slots(
                cache,
                1,
            )

            write_slots.append(slots[0])

        # 4. Collect historical and newly reserved slots.
        slot_lists = [
            cache.request_pool.get(cache.request_id)
            for cache in caches
        ]

        metadata = PagedAttentionMetadata.from_slot_lists(
            slot_lists,
            device=self.device,
        )

        # 5. Prepare model inputs.
        input_ids = torch.tensor(
            input_ids,
            dtype=torch.long,
            device=self.device,
        )

        positions = torch.tensor(
            past_lengths,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(-1)

        # 6. Prepare execution-specific inputs.
        context = None
        cuda_graph_inputs = None

        if use_cuda_graph:

            cuda_graph_inputs = DecodeGraphInputs(
                write_slots=torch.tensor(
                    write_slots,
                    dtype=torch.long,
                    device=self.device,
                ),
                metadata=metadata,
                max_kv_len=max_kv_len,
            )

        else:

            self.paged_backend.prepare(metadata)

            if self.enable_batched_kv_write:

                context = StaticPagedDecodeContext(
                    memory_pool=memory_pool,
                    backend=self.paged_backend,
                    write_slots=torch.tensor(
                        write_slots,
                        dtype=torch.long,
                        device=self.device,
                    ),
                )

            else:

                context = PagedDecodeContext(
                    caches=caches,
                    memory_pool=memory_pool,
                    backend=self.paged_backend,
                )

        # 7. Build forward batch.
        return ForwardBatch(
            mode=ForwardMode.DECODE,
            requests=requests,
            input_ids=input_ids,
            positions=positions,
            kv_cache=None,
            paged_context=context,
            cuda_graph_inputs=cuda_graph_inputs,
        )

    def _prepare_packed_prefill_batch(
        self,
        requests: list[Request],
        *,
        chunks: list[PrefillChunk] | None = None,
    ) -> ForwardBatch:

        if not requests:
            raise ValueError("Empty prefill batch")

        if chunks is not None:

            if len(chunks) != len(requests):
                raise ValueError(
                    "Chunk and request counts must match"
                )

            for req, chunk in zip(
                requests,
                chunks,
                strict=True,
            ):
                if chunk.request is not req:
                    raise ValueError(
                        "Chunk request mismatch"
                    )

            tasks = self._make_chunk_tasks(chunks)

        else:

            tasks = []

            for req in requests:

                cache = req.kv_cache

                if not isinstance(cache, PagedKVCache):
                    raise ValueError(
                        "Packed prefill requires PagedKVCache"
                    )

                task = ForwardTask(
                    request=req,
                    start=cache.get_seq_length(),
                    end=req.prompt_len,
                )

                tasks.append(task)

        return self._prepare_packed_batch(
            tasks,
            prefill_chunks=chunks,
        )
    
    def _reserve_kv_slots(
        self,
        cache: PagedKVCache,
        num_tokens: int,
    ) -> list[int]:

        if self.kv_cache_manager is not None:

            return self.kv_cache_manager.reserve(
                cache,
                num_tokens,
            )

        return cache.reserve_append(num_tokens)
    
    def _make_chunk_tasks(
        self,
        chunks: list[PrefillChunk],
    ) -> list[ForwardTask]:
        """
        Convert from prefill chunks to ForwardTasks. This is used by mixed batch.
        """
        tasks = []

        for chunk in chunks:

            req = chunk.request

            if chunk.start != req.prefill_cursor:
                raise ValueError(
                    "Chunk does not match prefill cursor"
                )

            task = ForwardTask(
                request=req,
                start=chunk.start,
                end=chunk.end,
            )

            if not task.is_prefill:
                raise ValueError("Expected a prefill task")

            tasks.append(task)

        return tasks
    

    def _prepare_packed_batch(
        self,
        tasks: list[ForwardTask],
        *,
        prefill_chunks: list[PrefillChunk] | None = None,
    ) -> ForwardBatch:

        if not tasks:
            raise ValueError("Empty packed batch")

        backend = self.packed_prefill_backend

        if backend is None:
            raise RuntimeError(
                "Packed prefill backend is not configured"
            )

        requests = [
            task.request
            for task in tasks
        ]

        # A request must appear at most once.
        if len({
            req.request_id
            for req in requests
        }) != len(requests):

            raise ValueError(
                "Duplicate requests in packed batch"
            )

        # 1. Determine batch mode.
        has_prefill = any(
            task.is_prefill
            for task in tasks
        )

        has_decode = any(
            task.is_decode
            for task in tasks
        )

        if not has_prefill:
            raise ValueError(
                "Pure decode should use the decode path"
            )

        mode = (
            ForwardMode.MIXED
            if has_decode
            else ForwardMode.PREFILL
        )

        # 2. Collect and validate KV caches.
        caches: list[PagedKVCache] = []

        for task in tasks:

            cache = task.request.kv_cache

            if not isinstance(cache, PagedKVCache):
                raise ValueError(
                    "Packed attention requires PagedKVCache"
                )

            if cache.get_seq_length() != task.start:
                raise ValueError(
                    "Task start does not match KV cache length"
                )

            caches.append(cache)

        memory_pool = caches[0].memory_pool

        if any(
            cache.memory_pool is not memory_pool
            for cache in caches
        ):
            raise RuntimeError(
                "Requests must share the same KV memory pool"
            )

        # 3. Pack input tokens and absolute positions.
        token_chunks = [
            task.input_ids
            for task in tasks
        ]

        query_lengths = [
            task.query_len
            for task in tasks
        ]

        if any(
            len(ids) != query_len
            for ids, query_len in zip(
                token_chunks,
                query_lengths,
                strict=True,
            )
        ):
            raise RuntimeError(
                "Token count does not match task range"
            )

        input_ids, positions = pack_prefill_inputs(
            token_chunks,
            device=self.device,
            start_positions=[
                task.start
                for task in tasks
            ],
        )

        # 4. Reserve physical slots for new tokens.
        for cache, query_len in zip(
            caches,
            query_lengths,
            strict=True,
        ):

            self._reserve_kv_slots(
                cache,
                query_len,
            )

        # 5. Collect full KV mappings.
        slot_lists = [
            cache.request_pool.get(
                cache.request_id
            )
            for cache in caches
        ]

        # 6. Prepare attention metadata.
        metadata = (
            PackedPrefillMetadata.from_slot_lists(
                slot_lists,
                device=self.device,
                query_lengths=query_lengths,
            )
        )

        backend.prepare(metadata)

        # 7. Build attention context.
        context = PackedPrefillContext(
            caches=caches,
            memory_pool=memory_pool,
            backend=backend,
            metadata=metadata,
        )

        # 8. Build forward batch.
        return ForwardBatch(
            mode=mode,
            requests=requests,
            input_ids=input_ids,
            positions=positions,
            attention_mask=None,
            kv_cache=None,
            paged_context=context,
            last_token_indices=metadata.last_token_indices,
            prefill_chunks=prefill_chunks,
            tasks=tasks,
        )
    
    def _prepare_mixed_batch(
        self,
        decode_requests: list[Request],
        prefill_chunks: list[PrefillChunk],
    ) -> ForwardBatch:

        if not decode_requests or not prefill_chunks:
            raise ValueError(
                "Mixed batch requires both prefill and decode"
            )

        decode_tasks = [
            ForwardTask.from_decode(req)
            for req in decode_requests
        ]

        prefill_tasks = self._make_chunk_tasks(
            prefill_chunks
        )

        tasks = decode_tasks + prefill_tasks

        return self._prepare_packed_batch(tasks)


    def _record_forward_stats(
        self,
        batch: ForwardBatch,
    ) -> None:

        self.forward_count += 1

        if batch.tasks is not None:

            decode_tasks = [
                task
                for task in batch.tasks
                if task.is_decode
            ]

            prefill_tasks = [
                task
                for task in batch.tasks
                if task.is_prefill
            ]

            if decode_tasks:

                self.decode_forward_count += 1

                self.decode_request_count += len(
                    decode_tasks
                )

            if prefill_tasks:

                self.prefill_forward_count += 1

                self.prefill_request_count += len(
                    prefill_tasks
                )

                self.prefill_token_count += sum(
                    task.query_len
                    for task in prefill_tasks
                )

            if decode_tasks and prefill_tasks:

                self.mixed_forward_count += 1

            return

        # Legacy execution paths.
        if batch.mode == ForwardMode.DECODE:

            self.decode_forward_count += 1

            self.decode_request_count += len(
                batch.requests
            )

        elif batch.mode == ForwardMode.PREFILL:

            self.prefill_forward_count += 1

            self.prefill_request_count += len(
                batch.requests
            )

            self.prefill_token_count += (
                batch.input_ids.numel()
            )