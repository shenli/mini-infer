from collections import defaultdict

import torch

from mini_infer.scheduler import Request
from mini_infer.forward_batch import (
    ForwardBatch,
    ForwardMode,
)
from mini_infer.kv_cache import BatchedKVCache, PaddedDecodeKVCache

from mini_infer.sampling import sample


class ModelRunner:

    def __init__(
        self, 
        model, 
        device, 
        eos_token_ids,
        *, 
        enable_padded_decode: bool = True
    ):
        self.model = model
        self.device = device
        self.eos_token_ids = eos_token_ids
        self.enable_padded_decode = enable_padded_decode

        # for benchmark
        self.forward_count = 0
        self.decode_forward_count = 0
        self.decode_request_count = 0


    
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
            and self.enable_padded_decode
        ):
            batch = self._prepare_decode_batch(requests)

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

        logits = self.model(
            batch.input_ids,
            positions=batch.positions,
            mask=batch.attention_mask,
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
    
    def reset_stats(self) -> None:
        self.forward_count = 0
        self.decode_forward_count = 0
        self.decode_request_count = 0