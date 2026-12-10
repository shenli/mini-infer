import torch
from transformers import AutoTokenizer, GenerationConfig

from mini_infer.sampling import sample
from mini_infer.models.weights import load_model
from mini_infer.sampling import SamplingParams
from mini_infer.config import EngineConfig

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

        output_ids: list[list[int]] = [
            [] for _ in range(batch_size)
        ]

        finished = [False] * batch_size
        
        for _ in range(params.max_new_tokens):
            if all(finished):
                break
            logits = self.model(input_ids, last_token_only=True)[:, -1, :]
            next_tokens = sample(logits, params)
            for i, token_id in enumerate(next_tokens.tolist()):
                if finished[i]:
                    continue
                output_ids[i].append(token_id)
                if not params.ignore_eos and token_id in self.eos_token_ids:
                    finished[i] = True
            input_ids = torch.cat(
                [input_ids, next_tokens.unsqueeze(-1)], 
                dim=-1,
            )
        return [self.tokenizer.decode(output_ids[i], skip_special_tokens=True) for i in range(batch_size)]