"""Chapter 07. Hold inputs fixed and vary only the forward boundaries."""

import argparse

import torch

from examples.trace_request import tiny_engine
from mini_infer.kv_cache import ContiguousKVCache

TOLERANCE = dict(rtol=1e-4, atol=1e-5)


def check_partition(model, ids, reference, widths, *, reset=False):
    assert min(widths) > 0 and sum(widths) == ids.shape[1]
    layers = model.config.num_hidden_layers
    cache = ContiguousKVCache(layers)
    parts = []
    left = 0
    for width in widths:
        right = left + width
        # Negative control only. With None the model reads the length from the cache.
        positions = torch.arange(width).unsqueeze(0) if reset else None
        parts.append(model(ids[:, left:right], positions=positions, kv_cache=cache))
        assert all(cache.get_seq_length(i) == right for i in range(layers))
        left = right

    logits = torch.cat(parts, dim=1)
    errors = (logits - reference).abs().amax(dim=-1)[0]
    print(
        widths,
        "restart" if reset else "absolute",
        "max |Δ| by row",
        " ".join(f"{e:.2g}" for e in errors),
    )
    if reset:
        # The prefix must still be right. The first new row must expose the fault.
        k = widths[0]
        torch.testing.assert_close(logits[:, :k], reference[:, :k], **TOLERANCE)
        assert not torch.allclose(logits[:, k], reference[:, k], **TOLERANCE)
    else:
        torch.testing.assert_close(logits, reference, **TOLERANCE)
    cache.release()


@torch.inference_mode()
def main(split):
    model = tiny_engine().model
    ids = torch.tensor([[5, 8, 3, 17, 21, 42]])
    full = model(ids)
    # The first five IDs are the consumed history of the three-output puzzle.
    # Holding 42 back lets us test what changes if the user asks for more.
    cache = ContiguousKVCache(2)
    model(ids[:, :3], kv_cache=cache)
    before = [x.clone() for x in cache.keys + cache.values]
    model(ids[:, 3:5], kv_cache=cache)
    state = cache.keys + cache.values
    for old, now in zip(before, state, strict=True):
        assert torch.equal(old, now[:, :, :3])
    # Unchanged storage alone cannot prove that reuse is correct. Recompute
    # the longer sequence from scratch, then change only its second token.
    fresh = ContiguousKVCache(2)
    model(ids[:, :5], kv_cache=fresh)
    for old, new in zip(before, fresh.keys + fresh.values, strict=True):
        torch.testing.assert_close(new[:, :, :3], old, **TOLERANCE)
    edited = ContiguousKVCache(2)
    revised = ids[:, :5].clone()
    revised[0, 1] = 13
    model(revised, kv_cache=edited)
    for a, b in zip(
        fresh.keys + fresh.values, edited.keys + edited.values, strict=True
    ):
        torch.testing.assert_close(a[:, :, 0], b[:, :, 0], **TOLERANCE)
    for layer in (0, 1):
        # Token 3 stays at position 2. Its first-layer input is unchanged,
        # but its second-layer input has already attended to the edited row.
        a, b = fresh.keys[layer][:, :, 2], edited.keys[layer][:, :, 2]
        same = torch.allclose(a, b, **TOLERANCE)
        print("After editing 8 to 13, same key for 3 at layer", layer, same)
        assert same == (layer == 0)
    edited.release()
    fresh.release()
    print(
        "K at layer 0",
        tuple(cache.keys[0].shape),
        "KV bytes",
        sum(x.numel() * x.element_size() for x in state),
    )
    cache.release()
    for widths in ([6], [4, 1, 1], [2, 2, 2], [3, 2, 1]):
        check_partition(model, ids, full, widths)
    check_partition(model, ids, full, [3, 2, 1], reset=True)
    if split:
        check_partition(model, ids, full, split)
    # Give visible keys equal scores. Masking alone now determines the answer.
    values = torch.arange(1, 6, dtype=torch.float32)
    for diagonal, expected in [(3, [2.5, 3.0]), (0, [1.0, 1.5])]:
        mask = torch.ones(2, 5, dtype=torch.bool).tril(diagonal=diagonal)
        scores = torch.zeros(2, 5).masked_fill(~mask, -torch.inf)
        actual = scores.softmax(dim=-1) @ values
        torch.testing.assert_close(actual, torch.tensor(expected))
        print("diagonal", diagonal, "means", actual.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", type=int, nargs="+", help="Positive widths totaling six"
    )
    main(parser.parse_args().split)
