import torch
from transformers import AutoTokenizer, GenerationConfig
from collections.abc import Callable
from itertools import count


from mini_infer.sampling import sample, SamplingParams
from mini_infer.models.weights import load_model
from mini_infer.config import EngineConfig
from mini_infer.kv_cache import KVCache, ContiguousKVCache, KVCacheAllocator, PreallocatedKVCache, PagedKVCache, ReqToTokenPool, TokenToKVPool
from mini_infer.scheduler import Request, RequestStatus, Scheduler
from mini_infer.attention.paged_reference import ReferencePagedAttentionBackend
from mini_infer.attention.packed_reference import ReferencePackedPrefillAttentionBackend
from mini_infer.attention.flashinfer_backend import FlashInferAttentionBackend, FlashInferPackedPrefillBackend
from mini_infer.model_runner import ModelRunner
from mini_infer.forward_batch import ForwardMode

class Engine:
    def __init__(self, config: EngineConfig):
        self.config = config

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

        self._init_scheduler()
        if (
            config.enable_kv_cache
            and config.kv_cache_type == "paged"
        ):
            self._init_kv_pool()

    def _init_scheduler(self):
        max_cache_tokens = (
            self.config.kv_cache_capacity
            if (
                self.config.enable_kv_cache
                and self.config.kv_cache_type == "paged"
            )
            else None
        )
        self.scheduler = Scheduler(
            self.config.max_running_requests,
            max_cache_tokens,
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
        )

        self.request_ids = count()
    
    def _init_kv_pool(self):
        config = self.model.config
        param = next(self.model.parameters())

        capacity = self.config.kv_cache_capacity

        self.request_pool = ReqToTokenPool()

        self.allocator = KVCacheAllocator(capacity)

        self.memory_pool = TokenToKVPool(
            num_layers=config.num_hidden_layers,
            capacity=capacity,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=param.dtype,
            device=param.device,
        )

    def _create_kv_cache(
        self,
        batch_size: int,
        max_seq_length: int,
        request_id: int | None = None,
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

            return PagedKVCache(
                request_id=request_id,
                num_layers=config.num_hidden_layers,
                allocator=self.allocator,
                memory_pool=self.memory_pool,
                request_pool=self.request_pool,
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
        Generate text in batch. This is a more efficient way to generate text for multiple prompts at once.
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
                logits = self.model(input_ids, last_token_only=True, kv_cache=kv_cache)[:, -1, :]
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
        
        return [self.tokenizer.decode(output_ids[i], skip_special_tokens=True) for i in range(batch_size)]

    def add_request(
        self,
        prompt: str,
        params: SamplingParams,
    ) -> Request:
        """
        This is for continous batching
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

        batch = self.scheduler.schedule()

        # Allocate KV cache for newly admitted requests.
        for req in batch.prefill_requests:

            req.kv_cache = self._create_kv_cache(
                batch_size=1,
                max_seq_length=req.required_cache_tokens,
                request_id=req.request_id,
            )

        # Decode existing requests first.
        self.model_runner.run(
            batch.decode_requests,
            ForwardMode.DECODE,
        )

        # Prefill newly admitted requests.
        self.model_runner.run(
            batch.prefill_requests,
            ForwardMode.PREFILL,
        )

        # Remove completed requests.
        finished = self.scheduler.remove_finished()

        # Release KV cache references.
        for req in finished:
            req.kv_cache.release()
            req.kv_cache = None

        return finished
    
    def has_pending_requests(self) -> bool:
        return self.scheduler.has_pending_requests()