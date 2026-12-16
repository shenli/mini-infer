import pytest
import torch

from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
)

from mini_infer.forward_batch import (
    pack_prefill_inputs,
)

from mini_infer.models.qwen3 import (
    Qwen3ForCausalLM,
)

from mini_infer.kv_cache.manager import (
    PagedKVCacheManager,
)

def test_packed_prefill_metadata():

    slot_lists = [
        [4, 8, 1],
        [6, 2, 9, 0, 7],
        [3, 5],
    ]

    metadata = PackedPrefillMetadata.from_slot_lists(
        slot_lists,
        device="cpu",
    )

    assert metadata.batch_size == 3
    assert metadata.num_tokens == 10

    assert metadata.query_offsets == (0, 3, 8, 10)

    assert metadata.qo_indptr.tolist() == [
        0, 3, 8, 10
    ]

    assert metadata.last_token_indices.tolist() == [
        2, 7, 9
    ]

    assert metadata.kv_metadata.kv_indices.tolist() == [
        4, 8, 1,
        6, 2, 9, 0, 7,
        3, 5,
    ]

    assert metadata.kv_metadata.kv_indptr.tolist() == [
        0, 3, 8, 10
    ]

    assert metadata.qo_indptr.dtype == torch.int32

    assert (
        metadata.last_token_indices.dtype
        == torch.long
    )


@pytest.mark.parametrize(
    "slot_lists",
    [
        [],
        [[]],
        [[1, 2], []],
    ],
)
def test_invalid_packed_prefill_metadata(slot_lists):

    with pytest.raises(ValueError):
        PackedPrefillMetadata.from_slot_lists(
            slot_lists,
            device="cpu",
        )

def test_pack_prefill_inputs():

    prompts = [
        [11, 12, 13],
        [21, 22, 23, 24, 25],
        [31, 32],
    ]

    input_ids, positions = pack_prefill_inputs(
        prompts,
        device="cpu",
    )

    assert input_ids.shape == (1, 10)

    assert input_ids.tolist() == [[
        11, 12, 13,
        21, 22, 23, 24, 25,
        31, 32,
    ]]

    assert positions.tolist() == [[
        0, 1, 2,
        0, 1, 2, 3, 4,
        0, 1,
    ]]

from test_kv_cache import tiny_config


@torch.inference_mode()
def test_packed_last_token_logits():

    torch.manual_seed(42)

    config = tiny_config()

    model = Qwen3ForCausalLM(config).eval()

    input_ids = torch.tensor([[
        11, 12, 13,
        21, 22, 23, 24, 25,
        31, 32,
    ]])

    indices = torch.tensor([2, 7, 9])

    # Calculate all logits.
    full_logits = model(input_ids)

    # Select corresponding reference logits.
    expected = (
        full_logits[0]
        .index_select(0, indices)
        .unsqueeze(1)
    )

    # Optimized: select hidden states before LM head.
    actual = model(
        input_ids,
        last_token_indices=indices,
    )

    assert actual.shape == (
        3, 1, config.vocab_size
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

from mini_infer.attention.packed_reference import (
    ReferencePackedPrefillAttentionBackend,
)
from mini_infer.forward_batch import ForwardMode
from mini_infer.kv_cache import (
    KVCacheAllocator,
    PagedKVCache,
    ReqToTokenPool,
    TokenToKVPool,
)
from mini_infer.model_runner import ModelRunner
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Request, RequestStatus


@torch.inference_mode()
def test_packed_prefill_matches_full_forward():

    torch.manual_seed(42)

    config = tiny_config()

    model = Qwen3ForCausalLM(config).eval()

    allocator = KVCacheAllocator(32)
    request_pool = ReqToTokenPool()

    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=32,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    prompts = [
        [1, 2, 3],
        [4, 5, 6, 7, 8],
        [9, 10],
    ]

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    requests = []
    expected_logits = []

    for i, ids in enumerate(prompts):

        expected = model(
            torch.tensor([ids]),
            last_token_only=True,
        )

        expected_logits.append(expected)

        cache = PagedKVCache(
            request_id=i,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        req = Request(
            request_id=i,
            prompt_ids=ids,
            sampling_params=params,
            max_new_tokens=3,
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

        requests.append(req)

    expected = torch.cat(
        expected_logits,
        dim=0,
    )

    runner = ModelRunner(
        model,
        "cpu",
        set(),
        enable_padded_decode=True,
        packed_prefill_backend=(
            ReferencePackedPrefillAttentionBackend()
        ),
    )

    actual_logits = []

    def hook(module, args, output):
        actual_logits.append(output.clone())

    handle = model.register_forward_hook(hook)

    try:
        runner.run(
            requests,
            ForwardMode.PREFILL,
        )
    finally:
        handle.remove()

    # Exactly one model forward for the whole batch.
    assert len(actual_logits) == 1

    torch.testing.assert_close(
        actual_logits[0],
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    for i, req in enumerate(requests):

        assert req.output_ids == [
            expected[i, -1].argmax().item()
        ]

        for layer_id in range(config.num_hidden_layers):

            assert req.kv_cache.get_seq_length(
                layer_id
            ) == len(prompts[i])

    # 3 + 5 + 2 = 10 allocated slots.
    assert allocator.available_size == 22

    # Reference: recompute the complete sequence
    # without using KV cache.
    expected = []

    for req in requests:

        input_ids = torch.tensor(
            [req.prompt_ids + req.output_ids],
            device=runner.device,
            dtype=torch.long,
        )

        logits = model(
            input_ids,
            last_token_only=True,
        )

        expected.append(logits)

    expected = torch.cat(expected, dim=0)

    # Capture actual decode logits.
    actual = []

    hook = model.register_forward_hook(
        lambda module, args, output: actual.append(output)
    )

    try:
        runner.run(requests, ForwardMode.DECODE)
    finally:
        hook.remove()

    # All variable-length requests should be decoded
    # in one model forward.
    assert len(actual) == 1

    torch.testing.assert_close(
        actual[0],
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    # Verify KV cache lengths.
    for req in requests:
        for layer_id in range(config.num_hidden_layers):

            assert req.kv_cache.get_seq_length(
                layer_id
            ) == req.prompt_len + 1

    for req in requests:
        req.kv_cache.release()

    assert allocator.available_size == 32
    assert request_pool.mapping == {}


def test_partial_prefill_metadata():

    metadata = PackedPrefillMetadata.from_slot_lists(
        [
            [0, 1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10, 11],
            [12, 13, 14, 15],
        ],
        device="cpu",
        query_lengths=[2, 3, 4],
    )

    assert metadata.query_offsets == (0, 2, 5, 9)

    assert metadata.qo_indptr.tolist() == [
        0, 2, 5, 9
    ]

    assert metadata.kv_metadata.kv_indptr.tolist() == [
        0, 6, 12, 16
    ]

    assert metadata.last_token_indices.tolist() == [
        1, 4, 8
    ]

def test_pack_partial_prefill_inputs():

    input_ids, positions = pack_prefill_inputs(
        token_chunks=[
            [10, 11],
            [20, 21, 22],
            [30, 31, 32, 33],
        ],
        start_positions=[4, 3, 0],
        device="cpu",
    )

    assert input_ids.tolist() == [[
        10, 11,
        20, 21, 22,
        30, 31, 32, 33,
    ]]

    assert positions.tolist() == [[
        4, 5,
        3, 4, 5,
        0, 1, 2, 3,
    ]]

@torch.inference_mode()
def test_partial_packed_prefill_matches_full_forward():

    torch.manual_seed(42)

    config = tiny_config()
    model = Qwen3ForCausalLM(config).eval()

    capacity = 64

    manager = PagedKVCacheManager(
        num_layers=config.num_hidden_layers,
        capacity=capacity,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device="cpu",
        enable_prefix_cache=True,
    )

    sequences = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11],
        [12, 13, 14],
        [15, 16, 17],
    ]

    seed_lengths = [4, 2, 0, 3]

    expected_prefix_lens = [4, 2, 0, 2]

    # 1. Reference: independent full forward.
    expected = torch.cat(
        [
            model(
                torch.tensor([ids]),
                last_token_only=True,
            )
            for ids in sequences
        ],
        dim=0,
    )

    # 2. Populate Radix Cache.
    for i, (ids, seed_len) in enumerate(
        zip(sequences, seed_lengths)
    ):

        if seed_len == 0:
            continue

        prefix_ids = ids[:seed_len]

        cache = manager.admit(
            request_id=i,
        )

        manager.reserve(
            cache,
            seed_len,
        )

        model(
            torch.tensor([prefix_ids]),
            kv_cache=cache,
        )

        manager.finish(
            cache,
            prefix_ids,
        )

    assert manager.cached_size == 9
    assert manager.available_size == capacity - 9
    assert manager.request_pool.mapping == {}

    # 3. Admit requests and reuse cached prefixes.
    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    requests = []

    for i, ids in enumerate(sequences):

        request_id = i + 100

        cache = manager.admit(
            request_id=request_id,
            prompt_ids=ids,
            reuse_prefix=True,
        )

        assert (
            cache.borrowed_prefix_len
            == expected_prefix_lens[i]
        )

        req = Request(
            request_id=request_id,
            prompt_ids=ids,
            sampling_params=params,
            max_new_tokens=3,
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

        requests.append(req)

    # Borrowing should not allocate new slots.
    assert manager.available_size == capacity - 9

    # 4. Execute partial packed prefill.
    runner = ModelRunner(
        model,
        "cpu",
        set(),
        packed_prefill_backend=(
            ReferencePackedPrefillAttentionBackend()
        ),
    )

    actual_logits = []

    def hook(module, args, output):
        actual_logits.append(output.clone())

    handle = model.register_forward_hook(hook)

    try:
        runner.run(
            requests,
            ForwardMode.PREFILL,
        )
    finally:
        handle.remove()

    # 5. All requests must be executed
    #    in one model forward.
    assert len(actual_logits) == 1

    torch.testing.assert_close(
        actual_logits[0],
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    # 6. Verify sampled tokens.
    expected_tokens = (
        expected[:, -1, :]
        .argmax(dim=-1)
        .tolist()
    )

    assert [
        req.output_ids[-1]
        for req in requests
    ] == expected_tokens

    # 7. Verify full cache lengths.
    for layer_id in range(config.num_hidden_layers):

        assert [
            req.kv_cache.get_seq_length(layer_id)
            for req in requests
        ] == [6, 5, 3, 3]

    # 8. Only unmatched tokens consume new slots.
    assert manager.available_size == capacity - 18

    # 9. Finish all requests.
    for req in requests:

        manager.finish(
            req.kv_cache,
            req.prompt_ids,
        )

        req.kv_cache = None

    assert manager.request_pool.mapping == {}

    # The duplicated last token of Request D
    # should have been released.
    assert manager.cached_size == 17

    assert manager.available_size == capacity - 17

    assert manager.evictable_size == 17

    # 10. Verify complete memory recovery.
    manager.ensure_capacity(capacity)

    assert manager.available_size == capacity
    assert manager.cached_size == 0