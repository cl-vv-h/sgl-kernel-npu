"""Exercise the real arch22 Top-K run detector on the host without an NPU."""

import random
import shutil
import subprocess
from pathlib import Path

import pytest


def test_arch22_run_detector(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required")
    root = Path(__file__).resolve().parents[3]
    path = (
        root
        / "csrc/attention/sparse_flash_attention/op_kernel/arch22/sparse_flash_attention_service_cube_mla.h"
    )
    source = path.read_text()
    start = source.index(
        "template <typename SFAT>\n__aicore__ inline uint32_t SFAMatmulService<SFAT>::ContiguousTopKRows("
    )
    end = source.index("\ntemplate <typename SFAT>", start + 1)
    detector = source[start:end]
    harness = (
        r"""
#include <cstdint>
#include <iostream>
#include <vector>
#define __aicore__
struct RunInfo { uint64_t threshold; uint64_t topKBaseOffset; };
struct ConstInfo { uint32_t sparseBlockSize; uint32_t sparseBlockCount; };
struct GlobalTensor { std::vector<int32_t> data; int32_t GetValue(uint64_t i) const { return data.at(i); } };
template <bool Paged> struct Params { static constexpr bool pageAttention = Paged; };
template <typename SFAT> struct SFAMatmulService {
    static constexpr bool PAGE_ATTENTION = SFAT::pageAttention;
    ConstInfo constInfo;
    GlobalTensor topKGm;
    uint32_t kvCacheBlockSize;
    uint32_t ContiguousTopKRows(const RunInfo&, uint32_t, uint64_t, uint32_t, int64_t, uint32_t);
};
"""
        + detector
        + r"""
int main() {
    int paged; uint32_t page, block, index, offset, copy, capacity, n; uint64_t threshold; int64_t first;
    while (std::cin >> paged >> page >> block >> index >> offset >> copy >> first >> capacity >> threshold >> n) {
        std::vector<int32_t> values(n); for (auto &v : values) std::cin >> v;
        RunInfo info{threshold, 0};
        if (paged) {
            SFAMatmulService<Params<true>> s{{block, n}, {values}, page};
            std::cout << s.ContiguousTopKRows(info, index, offset, copy, first, capacity) << '\n';
        } else {
            SFAMatmulService<Params<false>> s{{block, n}, {values}, page};
            std::cout << s.ContiguousTopKRows(info, index, offset, copy, first, capacity) << '\n';
        }
    }
}
"""
    )
    cpp = tmp_path / "arch22_detector.cpp"
    exe = tmp_path / "arch22_detector"
    cpp.write_text(harness)
    subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(exe)], check=True)

    rng = random.Random(34822)
    cases = []
    for _ in range(1000):
        page = rng.choice((16, 64, 128, 256))
        values = [rng.randrange(0, page * 3)]
        for _ in range(rng.randrange(1, 50)):
            values.append(
                values[-1] + 1
                if rng.random() < 0.7
                else rng.choice((-1, rng.randrange(page * 3)))
            )
        index = rng.randrange(len(values))
        first = values[index]
        capacity = rng.randrange(1, 33)
        threshold = rng.randrange(0, page * 3 + 1)
        paged = rng.randrange(2)
        block = rng.choice((1, 1, 1, 2))
        offset = rng.choice((0, 0, 1))
        copy = rng.choice((1, 1, 2))
        expected = 1
        if (
            paged
            and block == 1
            and offset == 0
            and copy == 1
            and 0 <= first < threshold
        ):
            while (
                expected < capacity
                and index + expected < len(values)
                and first // page == (first + expected) // page
                and values[index + expected] == first + expected
                and values[index + expected] < threshold
            ):
                expected += 1
        cases.append(
            (
                paged,
                page,
                block,
                index,
                offset,
                copy,
                first,
                capacity,
                threshold,
                values,
                expected,
            )
        )
    data = "".join(
        " ".join(map(str, (*case[:9], len(case[9]), *case[9]))) + "\n" for case in cases
    )
    result = subprocess.run(
        [str(exe)], input=data, text=True, capture_output=True, check=True
    )
    assert list(map(int, result.stdout.split())) == [case[-1] for case in cases]
