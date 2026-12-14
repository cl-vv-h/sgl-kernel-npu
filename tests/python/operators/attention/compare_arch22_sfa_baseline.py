"""Compare two separately installed arch22 SFA wheels on identical inputs.

Run once with the baseline wheel and ``--save``, then with the candidate wheel
and ``--compare``. Each process loads only one operator implementation.
"""

import argparse
import math

import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention import sparse_flash_attention
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware


def run_case(page, q_len, capacity, batch):
    generator = torch.Generator(device="cpu").manual_seed(
        page * 100000 + q_len * 1000 + capacity
    )
    blocks = (capacity + page * 2 + page - 1) // page
    length = blocks * page
    query = (
        torch.randn((batch, q_len, 8, 512), generator=generator)
        .to(torch.bfloat16)
        .npu()
    )
    key = (
        torch.randn((blocks, page, 1, 512), generator=generator)
        .to(torch.bfloat16)
        .npu()
    )
    indices = torch.full((batch, q_len, 1, capacity), -1, dtype=torch.int32)
    for b in range(batch):
        for q in range(q_len):
            # Long runs span page boundaries; the reversed pair and duplicate
            # test fallback while trailing -1 tests padding and odd tails.
            start = (page - 3 + b * 11 + q) % page
            count = min(capacity - (b + q) % 4, length - start)
            indices[b, q, 0, :count] = torch.arange(start, start + count)
            if count >= 24:
                indices[b, q, 0, 20:22] = indices[b, q, 0, 20:22].flip(0)
                indices[b, q, 0, 23] = indices[b, q, 0, 22]
    block_table = (
        torch.stack([torch.randperm(blocks, generator=generator) for _ in range(batch)])
        .to(torch.int32)
        .npu()
    )
    lengths = torch.full((batch,), length, dtype=torch.int32).npu()
    inputs = {
        "query": query,
        "key": key,
        "value": key,
        "query_rope": torch.zeros(
            (batch, q_len, 8, 64), dtype=torch.bfloat16, device="npu"
        ),
        "key_rope": torch.zeros(
            (blocks, page, 1, 64), dtype=torch.bfloat16, device="npu"
        ),
        "sparse_indices": indices.npu(),
        "scale_value": 1 / math.sqrt(512),
        "block_table": block_table,
        "actual_seq_lengths_query": torch.full(
            (batch,), q_len, dtype=torch.int32
        ).npu(),
        "actual_seq_lengths_kv": lengths,
        "layout_query": "BSND",
        "layout_kv": "PA_BSND",
        "sparse_mode": 3,
        "attention_mode": 2,
        "impl": "ascendc",
    }
    eager = sparse_flash_attention(**inputs)[0].cpu()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = sparse_flash_attention(**inputs)[0]
    replay = output.cpu().clone()
    inputs["sparse_indices"].copy_(inputs["sparse_indices"].flip(0))
    graph.replay()
    changed = output.cpu().clone()
    return eager, replay, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", help="write original SFA outputs to this file")
    group.add_argument("--compare", help="compare against original SFA outputs")
    args = parser.parse_args()
    if get_hardware().generation != Generation.ARCH22:
        raise RuntimeError("This test requires arch22 (A3/A2)")
    shapes = [(16, 1, 64, 2), (64, 6, 257, 2), (128, 5, 2051, 4)]
    outputs = {str(shape): run_case(*shape) for shape in shapes}
    if args.save:
        torch.save(outputs, args.save)
        print(f"Saved baseline: {args.save}")
        return
    baseline = torch.load(args.compare, map_location="cpu", weights_only=True)
    for shape, tensors in outputs.items():
        for mode, actual, expected in zip(
            ("eager", "graph", "changed-batch"), tensors, baseline[shape], strict=True
        ):
            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                delta = (actual.float() - expected.float()).abs()
                raise AssertionError(
                    f"{shape} {mode}: non-bitwise result, max abs error={delta.max().item()}"
                )
            print(f"PASS {shape} {mode}: bitwise identical")


if __name__ == "__main__":
    main()
