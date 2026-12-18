import time

import torch

from mini_infer.attention.context import (
    StaticPagedDecodeContext,
)
from mini_infer.attention.flashinfer_backend import (
    FlashInferAttentionBackend,
)
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.kv_cache.memory_pool import (
    TokenToKVPool,
)
from mini_infer.models.qwen3 import (
    Qwen3ForCausalLM,
)


class CUDAGraphRunner:
    """Capture one fixed-size decode forward against shared weights and pool.

    Copy dynamic values into persistent buffers before replay. Returned logits
    alias reusable storage. Clone them before replaying this bucket again.
    """

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        memory_pool: TokenToKVPool,
        batch_size: int,
        max_seq_len: int,
    ):

        param = next(model.parameters())

        self.model = model
        self.memory_pool = memory_pool

        self.device = param.device
        self.dtype = param.dtype

        self.batch_size = batch_size
        self.max_seq_len = max_seq_len

        if self.device.type != "cuda":
            raise ValueError("CUDA Graph requires CUDA")

        if model.training:
            raise ValueError("Expected model in eval mode")

        if batch_size <= 0 or max_seq_len <= 0:
            raise ValueError("Invalid graph capacity")

        if memory_pool.keys.device != self.device:
            raise ValueError("Model and KV pool device mismatch")

        if memory_pool.keys.dtype != self.dtype:
            raise ValueError("Model and KV pool dtype mismatch")

        # 1. Allocate persistent input buffers.
        self.static_input_ids = torch.zeros(
            batch_size,
            1,
            dtype=torch.long,
            device=self.device,
        )

        self.static_positions = torch.zeros_like(
            self.static_input_ids
        )

        self.static_write_slots = torch.zeros(
            batch_size,
            dtype=torch.long,
            device=self.device,
        )

        # 2. Each graph owns its attention backend.
        self.backend = FlashInferAttentionBackend(
            config=model.config,
            device=self.device,
            dtype=self.dtype,
            use_cuda_graph=True,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
        )

        # 3. Persistent attention context.
        self.context = StaticPagedDecodeContext(
            memory_pool=memory_pool,
            backend=self.backend,
            write_slots=self.static_write_slots,
        )

        self.graph: torch.cuda.CUDAGraph | None = None

        self.static_logits: torch.Tensor | None = None

    def _prepare(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_slots: torch.Tensor,
        metadata: PagedAttentionMetadata,
    ) -> None:

        pairs = [
            (self.static_input_ids, input_ids),
            (self.static_positions, positions),
            (self.static_write_slots, write_slots),
        ]

        for static, dynamic in pairs:

            if static.shape != dynamic.shape:
                raise ValueError("Graph input shape mismatch")

            if static.dtype != dynamic.dtype:
                raise ValueError("Graph input dtype mismatch")

            if static.device != dynamic.device:
                raise ValueError("Graph input device mismatch")

        # Prepare FlashInfer metadata outside the graph.
        self.backend.prepare(metadata)

        # Update static GPU buffers in place.
        for static, dynamic in pairs:

            static.copy_(dynamic)

    def _forward(self) -> torch.Tensor:

        return self.model(
            self.static_input_ids,
            positions=self.static_positions,
            paged_context=self.context,
            last_token_only=True,
        )

    @torch.inference_mode()
    def capture(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_slots: torch.Tensor,
        metadata: PagedAttentionMetadata,
    ) -> None:

        if self.graph is not None:
            raise RuntimeError("Graph already captured")

        with torch.cuda.device(self.device):

            self._prepare(
                input_ids,
                positions,
                write_slots,
                metadata,
            )

            # Warmup on a side stream.
            stream = torch.cuda.Stream(
                device=self.device
            )

            current = torch.cuda.current_stream(
                self.device
            )

            stream.wait_stream(current)

            with torch.cuda.stream(stream):

                for _ in range(3):
                    self._forward()

            current.wait_stream(stream)

            # Capture the complete model forward.
            graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(graph):

                self.static_logits = self._forward()

            self.graph = graph

    @torch.inference_mode()
    def replay(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_slots: torch.Tensor,
        metadata: PagedAttentionMetadata,
    ) -> torch.Tensor:

        if self.graph is None:
            raise RuntimeError("Graph has not been captured")

        with torch.cuda.device(self.device):

            # Update inputs and plan attention.
            self._prepare(
                input_ids,
                positions,
                write_slots,
                metadata,
            )

            self.graph.replay()

        assert self.static_logits is not None

        return self.static_logits


class CUDAGraphManager:
    """
    Manages CUDA Graph runners for supported
    decode batch sizes.

    All runners share the same model weights
    and global KV memory pool, but each runner
    owns its static buffers, attention backend,
    and captured CUDA Graph.

    Graphs are captured lazily on first use.
    Unsupported batch sizes fall back to eager
    execution at the model runner level.
    """

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        memory_pool: TokenToKVPool,
        max_seq_len: int,
        batch_sizes: tuple[int, ...] = (
            1, 2, 4, 8, 16, 32
        ),
    ):
        if max_seq_len <= 0:
            raise ValueError("Invalid sequence length")

        if not batch_sizes or any(
            size <= 0 for size in batch_sizes
        ):
            raise ValueError("Invalid graph batch sizes")

        self.model = model
        self.memory_pool = memory_pool
        self.max_seq_len = max_seq_len

        self.batch_sizes = tuple(
            sorted(set(batch_sizes))
        )

        self.runners: dict[int, CUDAGraphRunner] = {}
        
        self.capture_setup_ms: dict[int, float] = {}

    def can_run(
        self,
        batch_size: int,
        max_kv_len: int,
    ) -> bool:

        return (
            batch_size in self.batch_sizes
            and 0 < max_kv_len <= self.max_seq_len
        )

    @torch.inference_mode()
    def run(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_slots: torch.Tensor,
        metadata: PagedAttentionMetadata,
        max_kv_len: int,
    ) -> torch.Tensor:

        if (
            input_ids.ndim != 2
            or input_ids.size(1) != 1
        ):
            raise ValueError("Expected decode input")

        batch_size = input_ids.size(0)

        if not self.can_run(
            batch_size,
            max_kv_len,
        ):
            raise ValueError(
                "Unsupported CUDA Graph workload"
            )

        runner = self.runners.get(batch_size)

        if runner is None:

            device = self.memory_pool.keys.device

            torch.cuda.synchronize(device)

            start = time.perf_counter()

            runner = CUDAGraphRunner(
                model=self.model,
                memory_pool=self.memory_pool,
                batch_size=batch_size,
                max_seq_len=self.max_seq_len,
            )

            runner.capture(
                input_ids,
                positions,
                write_slots,
                metadata,
            )

            torch.cuda.synchronize(device)

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            self.capture_setup_ms[batch_size] = elapsed_ms

            print(
                f"CUDA Graph setup: "
                f"batch_size={batch_size}, "
                f"elapsed={elapsed_ms:.2f} ms"
            )

            self.runners[batch_size] = runner

        return runner.replay(
            input_ids,
            positions,
            write_slots,
            metadata,
        )

    @property
    def captured_batch_sizes(self) -> tuple[int, ...]:

        return tuple(sorted(self.runners))
