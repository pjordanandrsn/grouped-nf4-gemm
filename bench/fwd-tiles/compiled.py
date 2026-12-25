# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Which instruction the fused forward multiplies with at each tile height, and whether its registers fit: compiled, no GPU, no timing.

    compiled.py > receipts/compiled.json          Linux, triton 3.4.0 (the box's)

One instruction at every height of a card means that the products are summed the same way, so the height should not change a bit there."""
import json
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "kernel"), str(ROOT / "bench/sass_count")]
POINTERS = {"a_ptr": "bf16", "b_ptr": "u8", "amax_ptr": "fp32", "out_ptr": "bf16", "lut_ptr": "fp32"}
SHAPES = {"gate_up": (1536, 2048), "down": (2048, 768)}                             # N, K at Qwen3-30B-A3B


def main():
    import sass_count as S

    from nf4_grouped import _gemm_nf4_grouped as fn
    out = []
    for arch in (120, 90):
        for shape, (N, K) in SHAPES.items():
            for height in (32, 64, 128):
                const = {"BLOCK_M": height, "BLOCK_N": 128, "BLOCK_K": 64, "GROUPS": 1, "VARIANT": 1}           # the shipped config: 4 warps, 3 stages
                sig = {n: "constexpr" if n in const else f"*{POINTERS.get(n, 'i32')}" if n.endswith("_ptr") else "i32" for n in fn.arg_names}
                values = {"K": K, "N": N, "stride_be": N * K // 2, "stride_bn": K // 2, "stride_ae": N * (K // 64), "stride_an": K // 64}
                with tempfile.TemporaryDirectory() as tmp:
                    rec = S.compile_and_count(fn, sig, const, values, arch=arch, num_warps=4, num_stages=3, weights_per_iteration=128 * 64, out_dir=tmp, tag="k")
                    raw = (pathlib.Path(tmp) / f"k.sm{arch}.sass").read_text()
                rows = S.parse_sass(raw)
                out.append({"arch": rec["arch"], "triton": rec["triton"], "projection": shape, "height": height,
                            "multiply": sorted(op for op in S.inner_loop(rows)["opcodes"] if S.classify(op) == "mma"),
                            "registers": max(map(int, re.findall(r"\bR(\d+)\b", raw))), "spills": sum(bool(re.match(r"(STL|LDL)\b", r[1])) for r in rows)})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
