import torch
from transformers import AutoTokenizer, GenerationConfig
from collections.abc import Callable

from mini_infer.sampling import sample
from mini_infer.models.weights import load_model
from mini_infer.sampling import SamplingParams
from mini_infer.config import EngineConfig
from mini_infer.kv_cache import KVCache, ContiguousKVCache, PreallocatedKVCache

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

    def _create_kv_cache(
        self,
        batch_size: int,
        max_seq_length: int,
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
        
        return [self.tokenizer.decode(output_ids[i], skip_special_tokens=True) for i in range(batch_size)]