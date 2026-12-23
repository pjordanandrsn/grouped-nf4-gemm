# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CPU rehearsal of exact_box.py's model stage and its rule: bka_rehearse.py's tiny random Qwen3-MoE, through experts4bit-qlora's own loader and
``enable_fast_train``, with grouped-nf4-gemm's real LoRA delta and that file's stand-in for the frozen projection. Twice: as it is, and with
an error planted in the buckets. Needs experts4bit-qlora, transformers and bitsandbytes. Never a reading: its files say ``smoke``.

    PYTHONPATH=<e4b>:<gnf4>/kernel python exact_rehearse.py DIR
"""
import json
import os
import sys

import bka_rehearse as R
import exact_box as X


def main(d):
    import nf4_qlora as Q

    def frozen(a, packed, absmax, sizes, ids, weights_fn=None, dgrad_kernel=True):          # torch 2.8's apply() takes no keywords
        return R.FrozenStandIn.apply(a, packed, absmax, sizes, ids, weights_fn, dgrad_kernel)
    Q.gemm_4bit_grouped_train = frozen
    os.environ.update(E4B_FUSED_ROPE="0", E4B_FUSED_RMSNORM="0", E4B_TRAIN_FUSE_QKV="0", E4B_CHUNKED_LM_LOSS="0",
                      NF4_QLORA_PAD_BUCKETS_MIN_ROWS="1", NF4_QLORA_PAD_BYTES_LIMIT=str(500 * (R.HID + 2 * R.INTER) * 4))
    ck = os.path.join(d, "ckpt")
    os.makedirs(ck, exist_ok=True)
    R.tiny_checkpoint(ck)
    data = os.path.join(d, "data.json")
    with open(data, "w") as f:
        json.dump([{"text": "The quick brown fox jumps over the lazy dog. " * 6}] * 4, f)
    real, layers = Q._lora_delta_grouped_bucketed, X.LAYERS
    for plant in (0.0, 0.05):
        Q._lora_delta_grouped_bucketed = (lambda *a, _p=plant, **k: real(*a, **k) * (1 + _p)) if plant else real
        for ad in ("bf16", "fp32"):
            X.main(["model", "--out", d, "--model", ck, "--data", data, "--adapters", ad, "--smoke"])
        assert X.main(["reduce", "--out", d]) == 41                          # smoke files, and two layers
        X.LAYERS = 2
        for ad in ("bf16", "fp32"):
            with open(os.path.join(d, f"exact-{ad}.json")) as f:
                doc = json.load(f)
            assert X.defects(doc, ad) == ["a smoke file"], X.defects(doc, ad)
            got = X.read(doc["presentations"], doc["tensors"])
            print("EXACT_REHEARSED", "planted" if plant else "as it is", ad, json.dumps({k: v for k, v in got.items() if k != "rows"}))
            assert got["held"] == (not plant)
            for p in doc["presentations"]:                                    # every refused call of the forward, with its layer and all its rows
                assert len(p["refused"]) * 2 == p["replaced"] and (p["refused"] or p["arm"] == "buckets")
                assert all(layer in (0, 1) and sum(s) == 64 * 4 for layer, _, s in p["refused"])
        X.LAYERS = layers
    Q._lora_delta_grouped_bucketed = real


if __name__ == "__main__":
    main(sys.argv[1])
