from collections.abc import Callable, Sequence
from itertools import count

import torch
from transformers import AutoTokenizer, GenerationConfig

from mini_infer.attention.flashinfer_backend import (
    FlashInferAttentionBackend,
    FlashInferPackedPrefillBackend,
)
from mini_infer.attention.packed_reference import ReferencePackedPrefillAttentionBackend
from mini_infer.attention.paged_reference import ReferencePagedAttentionBackend
from mini_infer.config import EngineConfig
from mini_infer.cuda_graph_runner import (
    CUDAGraphManager,
)
from mini_infer.forward_batch import ForwardMode
from mini_infer.kv_cache import (
    ContiguousKVCache,
    KVCache,
    PagedKVCache,
    PreallocatedKVCache,
)
from mini_infer.kv_cache.manager import (
    PagedKVCacheManager,
)
from mini_infer.model_runner import ModelRunner
from mini_infer.models.weights import load_model
from mini_infer.sampling import SamplingParams, sample
from mini_infer.scheduler import Request, RequestStatus, Scheduler
from mini_infer.scheduler.prefill import PrefillChunk


class Engine:
    """Own one loaded model and its pools across many requests.

    Static generation keeps its cache local. Continuous generation attaches
    caches at admission and detaches them only after scheduler removal.
    """

    def __init__(self, config: EngineConfig):
        self.config = config

        self._validate_cuda_graph_config()

        self.model = load_model(
            config.model_name,
            device=config.device,
            dtype=config.dtype,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name
        )

        generation_config = GenerationConfig.from_pretrained(
            config.model_name
        )

        eos = generation_config.eos_token_id

        if eos is None:
            self.eos_token_ids = set()
        elif isinstance(eos, int):
            self.eos_token_ids = {eos}
        else:
            self.eos_token_ids = set(eos)

        self.kv_cache_manager = None
        self.radix_cache = None
        self.cuda_graph_manager = None

        if (
            config.enable_kv_cache
            and config.kv_cache_type == "paged"
        ):
            self._init_kv_pool()

        # Initialize graph manager after model and KV pool.
        self._init_cuda_graph_manager()

        self._init_scheduler()

        if self.config.enable_mixed_batch:

            if (
                not self.config.enable_kv_cache
                or self.config.kv_cache_type != "paged"
            ):
                raise ValueError(
                    "Mixed batching requires paged KV cache"
                )

            if self.model_runner.packed_prefill_backend is None:
                raise ValueError(
                    "Mixed batching requires a packed prefill backend"
                )

        
        if config.enable_prefix_cache:
            if (
                not config.enable_kv_cache
                or config.kv_cache_type != "paged"
            ):
                raise ValueError(
                    "Prefix cache requires paged KV cache"
                )

            if config.prefill_backend not in (
                "packed_reference",
                "flashinfer",
            ):
                raise ValueError(
                    "Prefix cache requires packed prefill"
                )

        

    def _init_scheduler(self):
        max_cache_tokens = (
            self.config.kv_cache_capacity
            if (
                self.config.enable_kv_cache
                and self.config.kv_cache_type == "paged"
            )
            else None
        )

        if self.config.max_num_batched_tokens is not None:

            if (
                not self.config.enable_kv_cache
                or self.config.kv_cache_type != "paged"
            ):
                raise ValueError(
                    "Chunked prefill requires paged KV cache"
                )

            if self.config.prefill_backend not in (
                "packed_reference",
                "flashinfer",
            ):
                raise ValueError(
                    "Chunked prefill requires "
                    "a packed prefill backend"
                )

        self.scheduler = Scheduler(
            self.config.max_running_requests,
            max_cache_tokens,
            max_num_batched_tokens=(
                self.config.max_num_batched_tokens
            ),
        )

        paged_backend = None
        if self.config.attention_backend == "paged_reference":

            if (
                not self.config.enable_kv_cache
                or self.config.kv_cache_type != "paged"
            ):
                raise ValueError(
                    "Paged backend requires paged KV cache"
                )

            paged_backend = ReferencePagedAttentionBackend()

        elif self.config.attention_backend == "flashinfer":
            model_config = self.model.config
            param = next(self.model.parameters())

            paged_backend = FlashInferAttentionBackend(
                config=model_config,
                dtype=param.dtype,
                device=param.device,
            )
        
        packed_prefill_backend = None

        if self.config.prefill_backend == "packed_reference":

            if (
                not self.config.enable_kv_cache
                or self.config.kv_cache_type != "paged"
            ):
                raise ValueError(
                    "Packed prefill requires paged KV cache"
                )

            packed_prefill_backend = (
                ReferencePackedPrefillAttentionBackend()
            )
        elif self.config.prefill_backend == "flashinfer":
            packed_prefill_backend = (
                FlashInferPackedPrefillBackend(
                    config=self.model.config,
                    device=self.config.device,
                    dtype=self.config.dtype,
                )
            )

        self.model_runner = ModelRunner(
            self.model,
            self.config.device,
            self.eos_token_ids,
            enable_padded_decode=self.config.enable_padded_decode,
            paged_backend=paged_backend,
            packed_prefill_backend=packed_prefill_backend,
            kv_cache_manager=self.kv_cache_manager,
            cuda_graph_manager=self.cuda_graph_manager,
            enable_batched_kv_write=self.config.enable_batched_kv_write,
        )

        self.request_ids = count()
    
    def _init_kv_pool(self):

        config = self.model.config

        param = next(self.model.parameters())

        self.kv_cache_manager = PagedKVCacheManager(
            num_layers=config.num_hidden_layers,
            capacity=self.config.kv_cache_capacity,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=param.dtype,
            device=param.device,
            enable_prefix_cache=(
                self.config.enable_prefix_cache
            ),
        )

        # Temporary compatibility aliases.
        manager = self.kv_cache_manager

        self.allocator = manager.allocator
        self.request_pool = manager.request_pool
        self.memory_pool = manager.memory_pool
        self.radix_cache = manager.radix_cache
    

    def _init_cuda_graph_manager(self) -> None:
        self.cuda_graph_manager = None

        if not self.config.enable_cuda_graph:
            return

        if self.kv_cache_manager is None:
            raise RuntimeError(
                "CUDA Graph requires a KV cache manager"
            )

        # Respect both engine and model sequence limits.
        max_seq_len = min(
            self.config.max_seq_len,
            self.model.config.max_position_embeddings,
            self.config.kv_cache_capacity,
        )

        # Ignore graph batch sizes that the scheduler
        # can never produce.
        batch_sizes = tuple(
            size
            for size in self.config.cuda_graph_batch_sizes
            if size <= self.config.max_running_requests
        )

        self.cuda_graph_manager = CUDAGraphManager(
            model=self.model,
            memory_pool=self.kv_cache_manager.memory_pool,
            max_seq_len=max_seq_len,
            batch_sizes=batch_sizes,
        )


    def _create_kv_cache(
        self,
        batch_size: int,
        max_seq_length: int,
        request_id: int | None = None,
        prompt_ids: Sequence[int] = (),
    ) -> KVCache | None:

        if not self.config.enable_kv_cache:
            return None

        config = self.model.config

        if self.config.kv_cache_type == "contiguous":
            return ContiguousKVCache(
                num_layers=config.num_hidden_layers,
            )

        if self.config.kv_cache_type == "preallocated":
            param = next(self.model.parameters())

            return PreallocatedKVCache(
                num_layers=config.num_hidden_layers,
                batch_size=batch_size,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                max_seq_length=max_seq_length,
                dtype=param.dtype,
                device=param.device,
            )

        if self.config.kv_cache_type == "paged":

            if request_id is None:
                raise ValueError(
                    "PagedKVCache requires a request ID"
                )

            if batch_size != 1:
                raise ValueError(
                    "PagedKVCache requires batch_size=1"
                )

            assert self.kv_cache_manager is not None

            return self.kv_cache_manager.admit(
                request_id=request_id,
                prompt_ids=prompt_ids,
                reuse_prefix=self.config.enable_prefix_cache,
            )

        raise ValueError(
            f"Unknown KV cache type: "
            f"{self.config.kv_cache_type}"
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        params: SamplingParams,
    ) -> str:

        prompts = [prompt]
        return self.generate_batch(prompts, params)[0]


    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: list[str],
        params: SamplingParams,
        *,
        on_step: Callable[[int], None] | None = None,
    ) -> list[str]:
        """
        Generate a fixed batch with equal tokenized prompt lengths.
        """

        if (
            self.config.enable_kv_cache
            and self.config.kv_cache_type == "paged"
        ):
            raise ValueError(
                "Paged KV cache requires continuous batching. "
                "Use add_request() and step()."
            )
        
        batch_size = len(prompts)
        if batch_size == 0:
            return []
        
        encoded = self.tokenizer(
            prompts,
            padding=False,
        ).input_ids
        
        # For static batching, we only support equal-length prompts
        if len({len(ids) for ids in encoded}) != 1:
            raise ValueError(
                "Static batching requires equal-length prompts"
            )

        input_ids = torch.tensor(
            encoded,
            dtype=torch.long,
            device=self.config.device,
        )

        prompt_len = input_ids.size(-1)

        max_seq_len = min(
            self.config.max_seq_len,
            self.model.config.max_position_embeddings,
        )

        if prompt_len > max_seq_len:
            raise ValueError("Prompt exceeds max_seq_len")

        max_new_tokens = min(
            params.max_new_tokens,
            max_seq_len - prompt_len,
        )

        output_ids: list[list[int]] = [
            [] for _ in range(batch_size)
        ]

        finished = [False] * batch_size

        kv_cache = self._create_kv_cache(
            batch_size=batch_size,
            max_seq_length=prompt_len + max_new_tokens,
        )
        
        try:
            for _ in range(max_new_tokens):
                logits = self.model(
                    input_ids, last_token_only=True, kv_cache=kv_cache
                )[:, -1, :]
                next_tokens = sample(logits, params)

                generated_count = 0

                for i, token_id in enumerate(next_tokens.tolist()):
                    if finished[i]:
                        continue
                    output_ids[i].append(token_id)
                    generated_count += 1
                    if not params.ignore_eos and token_id in self.eos_token_ids:
                        finished[i] = True
                if kv_cache is not None:
                    input_ids = next_tokens.unsqueeze(-1)
                else:
                    input_ids = torch.cat(
                        [input_ids, next_tokens.unsqueeze(-1)],
                        dim=-1,
                    )
                # Notify the caller after each generation step.
                if on_step is not None:
                    on_step(generated_count)
                
                if all(finished):
                    break
        finally:
            if kv_cache is not None:
                kv_cache.release()
        
        return [
            self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids
        ]

    def add_request(
        self,
        prompt: str,
        params: SamplingParams,
    ) -> Request:
        """
        Enqueue a request. Zero-output requests finish without admission.
        """
        if not self.config.enable_kv_cache:
            raise ValueError(
                "Continuous batching requires KV cache"
            )

        prompt_ids = self.tokenizer(
            [prompt],
            padding=False,
        ).input_ids[0]

        max_seq_len = min(
            self.config.max_seq_len,
            self.model.config.max_position_embeddings,
        )

        if not prompt_ids:
            raise ValueError("Empty prompt")

        if len(prompt_ids) > max_seq_len:
            raise ValueError("Prompt exceeds max_seq_len")

        max_new_tokens = min(
            params.max_new_tokens,
            max_seq_len - len(prompt_ids),
        )

        req = Request(
            request_id=next(self.request_ids),
            prompt_ids=prompt_ids,
            sampling_params=params,
            max_new_tokens=max_new_tokens,
        )

        if max_new_tokens == 0:
            req.status = RequestStatus.FINISHED
        else:
            self.scheduler.add_request(req)

        return req

    @torch.inference_mode()
    def step(self) -> list[Request]:
        """Run one scheduler iteration and return only newly finished requests.

        A step can issue several forwards. A partial prompt consumes budget
        without emitting a token. The caller retains each Request for streaming.
        """

        batch = self.scheduler.schedule()

        chunked_prefill = (
            self.config.max_num_batched_tokens
            is not None
        )

        use_prefill_chunks = (
            chunked_prefill
            or self.config.enable_mixed_batch
        )

        # 1. Admit newly scheduled requests.
        #    Match, pin and attach cached prefixes.
        for req in batch.admitted_requests:

            req.kv_cache = self._create_kv_cache(
                batch_size=1,
                max_seq_length=req.required_cache_tokens,
                request_id=req.request_id,
                prompt_ids=req.prompt_ids,
            )

            if use_prefill_chunks:

                req.prefill_cursor = (
                    req.kv_cache.get_seq_length()
                )

        # 2. Plan prefill chunks.
        chunks = None

        if chunked_prefill:

            # M8: bounded prefill.
            chunks = self.scheduler.plan_prefill(
                batch
            )

        elif self.config.enable_mixed_batch:

            # M9: unbounded prefill.
            # Each request's remaining prompt is
            # represented as a single chunk.
            chunks = [
                PrefillChunk(
                    req,
                    req.prefill_cursor,
                    req.prompt_len,
                )
                for req in batch.prefill_requests
            ]

        # 3. Check memory capacity.
        #    All reused prefixes are already pinned.
        if self.kv_cache_manager is not None:

            if chunks is not None:

                prefill_tokens = sum(
                    chunk.num_tokens
                    for chunk in chunks
                )

            else:

                prefill_tokens = sum(
                    req.prompt_len
                    - req.kv_cache.get_seq_length()
                    for req in batch.prefill_requests
                )

            decode_tokens = len(
                batch.decode_requests
            )

            self.kv_cache_manager.ensure_capacity(
                prefill_tokens + decode_tokens
            )

        # 4. Execute scheduled requests.
        if chunks is not None:

            self._execute_scheduled_batch(
                decode_requests=batch.decode_requests,
                prefill_chunks=chunks,
            )

        else:

            # Legacy execution path.
            self.model_runner.run(
                batch.decode_requests,
                ForwardMode.DECODE,
            )

            self.model_runner.run(
                batch.prefill_requests,
                ForwardMode.PREFILL,
            )

        # 5. Remove completed requests.
        finished = self.scheduler.remove_finished()

        # 6. Release or cache request KV slots.
        for req in finished:

            self._finish_request(req)

        return finished
    
    def has_pending_requests(self) -> bool:
        return self.scheduler.has_pending_requests()

    def _finish_request(
        self,
        req: Request,
    ) -> None:

        cache = req.kv_cache

        if cache is None:
            return

        if isinstance(cache, PagedKVCache):

            self.kv_cache_manager.finish(
                cache,
                req.prompt_ids + req.output_ids,
            )

        else:
            cache.release()

        req.kv_cache = None
    
    def _execute_scheduled_batch(
        self,
        decode_requests: list[Request],
        prefill_chunks: list[PrefillChunk],
    ) -> None:

        if (
            self.config.enable_mixed_batch
            and decode_requests
            and prefill_chunks
        ):

            self.model_runner.run_mixed(
                decode_requests=decode_requests,
                prefill_chunks=prefill_chunks,
            )

            return

        # Existing separate execution.
        if decode_requests:

            self.model_runner.run(
                decode_requests,
                ForwardMode.DECODE,
            )

        if prefill_chunks:

            self.model_runner.run_prefill_chunks(
                prefill_chunks,
            )
    
    def _validate_cuda_graph_config(self) -> None:

        config = self.config

        if not config.enable_cuda_graph:
            return

        if torch.device(config.device).type != "cuda":
            raise ValueError(
                "CUDA Graph requires CUDA"
            )

        if not torch.cuda.is_available():
            raise ValueError(
                "CUDA is not available"
            )

        if (
            not config.enable_kv_cache
            or config.kv_cache_type != "paged"
        ):
            raise ValueError(
                "CUDA Graph requires paged KV cache"
            )

        if config.attention_backend != "flashinfer":
            raise ValueError(
                "CUDA Graph requires FlashInfer decode backend"
            )

        if config.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(
                "CUDA Graph requires FP16 or BF16"
            )

        if not config.cuda_graph_batch_sizes or any(
            size <= 0
            for size in config.cuda_graph_batch_sizes
        ):
            raise ValueError(
                "Invalid CUDA Graph batch sizes"
            )

        if not any(
            size <= config.max_running_requests
            for size in config.cuda_graph_batch_sizes
        ):
            raise ValueError(
                "No usable CUDA Graph batch sizes"
            )
