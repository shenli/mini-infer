from collections import defaultdict

import torch

from mini_infer.scheduler import Request
from mini_infer.forward_batch import (
    ForwardBatch,
    ForwardMode,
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


class ModelRunner:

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
    ):
        self.model = model
        self.device = device
        self.eos_token_ids = eos_token_ids
        self.enable_padded_decode = enable_padded_decode

        self.paged_backend = paged_backend
        self.packed_prefill_backend = packed_prefill_backend

        self.kv_cache_manager = kv_cache_manager

        # for benchmark
        self.forward_count = 0
        self.decode_forward_count = 0
        self.decode_request_count = 0
        self.prefill_forward_count = 0
        self.prefill_request_count = 0
        self.prefill_token_count = 0
        

        
    def reset_stats(self) -> None:
        self.forward_count = 0
        self.decode_forward_count = 0
        self.decode_request_count = 0
        self.prefill_forward_count = 0
        self.prefill_request_count = 0
        self.prefill_token_count = 0
    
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

    def _forward(self, batch: ForwardBatch) -> None:

        # statistics for benchmark
        self.forward_count += 1
        if batch.mode == ForwardMode.DECODE:
            self.decode_forward_count += 1
            self.decode_request_count += len(batch.requests)
        elif batch.mode == ForwardMode.PREFILL:
            self.prefill_forward_count += 1

            self.prefill_request_count += len(
                batch.requests
            )

            self.prefill_token_count += (
                batch.input_ids.numel()
            )
            
        logits = self.model(
            batch.input_ids,
            positions=batch.positions,
            mask=batch.attention_mask,
            kv_cache=batch.kv_cache,
            paged_context=batch.paged_context,
            last_token_only=True,
            last_token_indices=batch.last_token_indices,
        )[:, -1, :]

        # Each request has its own sampling parameters.
        tokens = [
            sample(
                logits[i:i + 1],
                req.sampling_params,
            )
            for i, req in enumerate(batch.requests)
        ]

        next_tokens = torch.cat(tokens).tolist()

        for req, token_id in zip(
            batch.requests, next_tokens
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

        caches = []
        input_ids = []
        past_lengths = []

        for req in requests:

            cache = req.kv_cache

            if not isinstance(cache, PagedKVCache):
                raise ValueError(
                    "Paged attention requires PagedKVCache"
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

        # Allocate slots for the incoming tokens.
        for cache in caches:
            # for decode, the len of input is 1
            self._reserve_kv_slots(
                cache,
                1,
            )

        # Include both historical and newly reserved slots.
        slot_lists = [
            cache.request_pool.get(cache.request_id)
            for cache in caches
        ]

        metadata = PagedAttentionMetadata.from_slot_lists(
            slot_lists,
            device=self.device,
        )

        self.paged_backend.prepare(metadata)

        context = PagedDecodeContext(
            caches=caches,
            memory_pool=memory_pool,
            backend=self.paged_backend,
        )

        return ForwardBatch(
            mode=ForwardMode.DECODE,
            requests=requests,
            input_ids=torch.tensor(
                input_ids,
                dtype=torch.long,
                device=self.device,
            ),
            positions=torch.tensor(
                past_lengths,
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(-1),
            kv_cache=None,
            paged_context=context,
        )

    def _prepare_packed_prefill_batch(
        self,
        requests: list[Request],
    ) -> ForwardBatch:

        if not requests:
            raise ValueError("Empty prefill batch")

        backend = self.packed_prefill_backend

        if backend is None:
            raise RuntimeError(
                "Packed prefill backend is not configured"
            )

        # 1. Collect KV caches.
        caches: list[PagedKVCache] = []

        for req in requests:

            cache = req.kv_cache

            if not isinstance(cache, PagedKVCache):
                raise ValueError(
                    "Packed prefill requires paged KV cache"
                )

            caches.append(cache)

        # All requests must share the same memory pool.
        memory_pool = caches[0].memory_pool

        if any(
            cache.memory_pool is not memory_pool
            for cache in caches
        ):
            raise RuntimeError(
                "Requests must share the same KV memory pool"
            )

        # 2. Find the cached prefix length
        #    of each request.
        prefix_lens = [
            cache.get_seq_length()
            for cache in caches
        ]

        token_chunks = []

        for req, prefix_len in zip(
            requests,
            prefix_lens,
        ):

            if not 0 <= prefix_len < len(req.prompt_ids):
                raise RuntimeError(
                    "Invalid cached prefix length"
                )

            # Only compute the unmatched tokens.
            token_chunks.append(
                req.prompt_ids[prefix_len:]
            )

        query_lengths = [
            len(ids)
            for ids in token_chunks
        ]

        # 3. Pack input IDs and absolute positions.
        input_ids, positions = pack_prefill_inputs(
            token_chunks,
            device=self.device,
            start_positions=prefix_lens,
        )

        # 4. Reserve slots only for new tokens.
        for cache, query_len in zip(
            caches,
            query_lengths,
        ):

            self._reserve_kv_slots(
                cache,
                query_len,
            )

        # 5. Collect complete KV mappings,
        #    including borrowed and newly reserved slots.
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

        # 7. Create attention context.
        context = PackedPrefillContext(
            caches=caches,
            memory_pool=memory_pool,
            backend=backend,
            metadata=metadata,
        )

        # 8. Return forward batch.
        return ForwardBatch(
            mode=ForwardMode.PREFILL,
            requests=requests,
            input_ids=input_ids,
            positions=positions,
            attention_mask=None,
            kv_cache=None,
            paged_context=context,
            last_token_indices=metadata.last_token_indices,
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