# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CPU rehearsal of trs_box.py's model stage, clock and reducer: lane BKA's tiny random Qwen3-MoE through experts4bit-qlora's own loader and
``enable_fast_train``, with grouped-nf4-gemm's real LoRA delta. The one stand-in is the frozen projection, which needs a GPU. It counts the tile heights
that the kernels' own rules pick. Needs experts4bit-qlora, transformers and bitsandbytes. Never a reading: every file it writes says ``smoke``.

    PYTHONPATH=<e4b>:<gnf4>/kernel python trs_rehearse.py DIR card_clock_timed.py [ds_alpaca.json]
"""
import json
import os
import shutil
import sys
import time

import trs_box as T
import bka_rehearse as B                                                    # trs_box puts lane BKA's kit on the path


DECODED, decode = {}, B.FrozenStandIn.weight
PADDED = 5000                                                               # a call's experts times its tallest group: above it, the loop


def once(packed, absmax, e):
    """The frozen weights never change, so each expert is decoded once: the rehearsal would take hours otherwise."""
    key = packed.data_ptr(), e
    if key not in DECODED:
        DECODED[key] = decode(packed, absmax, e)
    return DECODED[key]


class CountingStandIn(B.FrozenStandIn):
    """Lane BKA's stand-in, and one count a call at the height the shipped rule takes for these groups under the switch as it is."""

    @staticmethod
    def forward(ctx, a, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
        import nf4_grouped as ng
        ng.PREFILL_BM_STATS[ng._prefill_block_m_cost(sizes)] += 1
        return B.FrozenStandIn.forward(ctx, a, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel)

    @staticmethod
    def backward(ctx, g):
        import nf4_grouped as ng
        ng.DGRAD_BM_STATS[ng._dgrad_config(ctx.args[0])[0]] += 1
        return B.FrozenStandIn.backward(ctx, g)


def frozen(a, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
    """The real function's signature: ``apply`` of torch 2.8 takes no keyword."""
    return CountingStandIn.apply(a, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel)


def main(d, rule, data=None):
    import nf4_qlora
    nf4_qlora.gemm_4bit_grouped_train = frozen
    B.FrozenStandIn.weight = staticmethod(once)
    os.environ.update(E4B_FUSED_ROPE="0", E4B_FUSED_RMSNORM="0", E4B_TRAIN_FUSE_QKV="0", E4B_CHUNKED_LM_LOSS="0", NF4_QLORA_PAD_BUCKETS_MIN_ROWS="1")
    ck = os.path.join(d, "ckpt")
    os.makedirs(ck, exist_ok=True)
    B.tiny_checkpoint(ck)
    if data is None:
        data = os.path.join(d, "ds_alpaca.json")
        with open(data, "w") as f:
            json.dump({"train": [{"instruction": f"Say {i} in words.", "input": "" if i % 3 else "in French", "output": "The quick brown fox. " * (i % 7 + 1)}
                                 for i in range(400)]}, f)
    os.makedirs(os.path.join(d, "gate"), exist_ok=True)
    with open(os.path.join(d, "gate", "gate.json"), "w") as f:
        json.dump({"lengths": {"4096": [{"height": h, "ms": ms} for h, ms in ((64, 0.85), (128, 1.0))]}}, f)
    took = {}
    for ad in T.DTYPES:                                                     # so few bytes that some delta calls take the per-expert loop, whatever the dtype
        os.environ["NF4_QLORA_PAD_BYTES_LIMIT"] = str(PADDED * 3 * B.HID * T.DTYPE[ad].itemsize)
        t = time.time()
        DECODED.clear()                                                     # another load may reuse the first one's addresses
        T.main(["model", "--out", d, "--model", ck, "--data", data, "--adapters", ad, "--smoke"])
        took[ad] = time.time() - t
        with open(os.path.join(d, f"gpuclk-{ad}.txt"), "w") as f:           # a made-up card at 2,850 MHz
            f.writelines(f"{s} 2850, 14001, 60, 0x4 | |\n" for s in range(int(t), int(time.time()) + 2))
        T.main(["clock", "--out", d, "--rule", rule])
        if ad == "bf16":
            assert T.main(["early", "--out", d]) == 41                      # a smoke file is no reading
    T.main(["reduce", "--out", d])
    with open(os.path.join(d, "verdict.json")) as f:
        assert set(json.load(f)["bars"].values()) == {"UNTESTED"}           # a smoke file is no reading

    # what only a card or the full model fills in: the peaks, and the clock (these steps are too short for it). Then the reducer has to take the files whole
    T.LAYERS, seen = 2, {}
    for ad in T.DTYPES:
        with open(os.path.join(d, f"model-{ad}.json")) as f:
            m = json.load(f)
        assert m["smoke"] is True and m["layers"] == 2 and all(p["peak"] == 0 for p in m["runs"]) and len(m["optimizer_ms"]) == T.OPT_STEPS - 1
        m["smoke"] = False
        assert m["adapter_dtypes"] == [str(T.DTYPE[ad])] and m["smallest_lora_B"] > 0
        for p in m["runs"] + m["checks"]:
            p["peak"] = 1
        for n in T.LENGTHS:
            bad = T.defects([p for p in m["runs"] if p["tokens"] == n], ad, n, 2)
            assert not bad, (ad, n, bad)
        assert T.same_answer(m) == "HELD"                                   # the stand-in's output has no tiles, so the arms must agree
        seen[ad] = {n: {k: v for k, v in x.items() if k in ("heights", "price", "loop_share")} for n, x in T.report(m).items()}
        assert 0 < seen[ad]["4096"]["loop_share"] < 1 and m["loop"]["body"]
        with open(os.path.join(d, f"model-{ad}.json"), "w") as f:
            json.dump(m, f)
    with open(os.path.join(d, "clock.json"), "w") as f:
        json.dump({f"{ad}/{arm}": {"verdict": "PASS"} for ad in T.DTYPES for arm in T.ARMS}, f)
    T.main(["reduce", "--out", d])
    with open(os.path.join(d, "verdict.json")) as f:                        # whatever the times say here, every reading has to be there
        v = json.load(f)
    assert all(set(one["times"]) == set(T.BARS) for one in v["dtypes"].values())
    assert not v["why"] and v["bars"]["X"] == v["bars"]["M"] == "HELD"
    shutil.rmtree(ck)
    print("TRS_REHEARSED", json.dumps({"seconds": {k: round(x) for k, x in took.items()}, "seen": seen, "bars": v["bars"]}))


if __name__ == "__main__":
    main(*sys.argv[1:])
