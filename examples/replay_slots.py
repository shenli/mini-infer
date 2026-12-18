"""Chapter 20. A two-row scatter with the same destinations as figure F20.3.

Default CPU mode illustrates storage aliasing. --cuda records real GPU work.
The sum is an observable marker, not a Transformer projection.
"""

import argparse

import torch


@torch.inference_mode()
def main(cuda, stale):
    if cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Omit --cuda for the CPU storage exercise.")
    device = torch.device("cuda" if cuda else "cpu")
    first = ([21, 52], [3, 7], [4, 18])
    second = ([11, 31], [9, 5], [24, 40])

    def inputs(row):
        ids, positions, slots = (torch.tensor(x, device=device) for x in row)
        return ids[:, None], positions[:, None], slots

    ids, positions, slots = inputs(first)
    pool = torch.full((48,), -1, dtype=torch.long, device=device)

    def forward():
        markers = (ids + positions).flatten()
        pool.index_copy_(0, slots, markers)
        return markers

    if cuda:
        current = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(3):
                forward()
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = forward()
        run = graph.replay
    else:
        output = torch.empty_like(slots)

        def run():
            output.copy_(forward())

    buffers = (ids, positions, slots, pool, output)
    addresses = [x.data_ptr() for x in buffers]
    print("CUDA capture" if cuda else "CPU storage only")
    pool.fill_(-1)
    run()
    saved = output.clone()
    alias = output
    assert saved.tolist() == [24, 59]
    print("A/B", saved.tolist(), "at", slots.tolist())
    incoming = inputs(second)
    for target, source in zip(buffers[:3], incoming, strict=True):
        if stale and target is slots:
            continue
        target.copy_(source)
    run()
    cells = pool[[4, 18, 24, 40]].tolist()
    assert cells == ([20, 36, -1, -1] if stale else [24, 59, 20, 36])
    assert alias.tolist() == [20, 36] and saved.tolist() == [24, 59]
    assert addresses == [x.data_ptr() for x in buffers]
    print("C/D", output.tolist(), "at", slots.tolist())
    print("pool[4,18,24,40]", cells, "stable addresses", len(addresses))
    if stale:
        print("Detected stale write destinations. Neither new slot was written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="Capture an actual CUDA graph"
    )
    parser.add_argument(
        "--stale", action="store_true", help="Deliberately omit the slot copy"
    )
    args = parser.parse_args()
    main(args.cuda, args.stale)
