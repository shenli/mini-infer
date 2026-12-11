from collections import defaultdict

import torch

from mini_infer.scheduler import Request
from mini_infer.forward_batch import (
    ForwardBatch,
    ForwardMode,
)
from mini_infer.kv_cache.batched import BatchedKVCache
from mini_infer.sampling import sample


class ModelRunner:

    def __init__(self, model, device, eos_token_ids):
        self.model = model
        self.device = device
        self.eos_token_ids = eos_token_ids

    @torch.inference_mode()
    def run(
        self,
        requests: list[Request],
        mode: ForwardMode,
    ) -> None:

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

        logits = self.model(
            batch.input_ids,
            kv_cache=batch.kv_cache,
            last_token_only=True,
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