# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CPU rehearsal of oln_box.py's trial and its three step stages: bka_rehearse.py's tiny random Qwen3-MoE through experts4bit-qlora's own loader, offload, fused
path and layer-major step, with grouped-nf4-gemm's real LoRA delta. The one stand-in is the frozen projection, which needs a GPU. Twice: as it
is, and with an error planted in the new body. The deterministic mode and the loss in chunks are experts4bit-qlora's own. Needs experts4bit-qlora's checkout, transformers and bitsandbytes. Never a reading.

    PYTHONPATH=<e4b>:<gnf4>/kernel python oln_rehearse.py DIR <e4b>
"""
import json
import os
import sys

import oln_box as X
import bka_rehearse as R  # noqa: E402  (oln_box put its folder on the path)


def main(d, e4b):
    import nf4_qlora as Q

    def frozen(a, packed, absmax, sizes, ids, weights_fn=None, dgrad_kernel=True):          # torch 2.8's apply() takes no keywords
        return R.FrozenStandIn.apply(a, packed, absmax, sizes, ids, weights_fn, dgrad_kernel)
    Q.gemm_4bit_grouped_train = frozen
    os.environ.update(E4B_FUSED_ROPE="0", E4B_FUSED_RMSNORM="0", E4B_TRAIN_FUSE_QKV="0", E4B_CHUNKED_LM_LOSS="1", NF4_QLORA_PAD_BYTES_LIMIT="1",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    sys.path.insert(0, os.path.join(e4b, "bench", "ofp"))
    import ofp_common as C
    from experts4bit_qlora.engines.fast import enable_fast_train
    load = C.load_offloaded

    def load_fused(model_dir, smoke):                                                      # the smoke load leaves the fused path out
        got = load(model_dir, smoke)
        assert enable_fast_train(got[2], dgrad=True) == len(got[3])
        return got
    C.load_offloaded = load_fused
    ck = os.path.join(d, "ckpt")
    os.makedirs(ck, exist_ok=True)
    R.tiny_checkpoint(ck)
    data = os.path.join(d, "data.json")
    with open(data, "w") as f:
        json.dump([{"instruction": "Say it.", "output": "The quick brown fox jumps over the lazy dog. " * 6}] * 8, f)
    new = Q._lora_delta_grouped_loop
    for plant in (False, True):
        X.put.new = (lambda *a: new(*a) * 1.001) if plant else new
        X.put("new")
        args = ["--out", d, "--model", ck, "--data", data, "--e4b", e4b, "--smoke"]
        tokens = [t // 32 for t in X.TOKENS][:1 if plant else 2]                                   # a changed bit ends the stage at its length
        assert X.main(["trial", *args, "--model", os.path.join(d, "own")]) == 0                    # it says nothing of the planted error
        del os.environ["E4B_TRAIN_DETERMINISTIC"], os.environ["E4B_TRAIN_DET_GATHER"]
        for stage in ("tiny", "strict"):
            assert X.main([stage, *args, *(["--model", os.path.join(d, "own")] if stage == "tiny" else [])]) == (40 if plant else 0)
            del os.environ["E4B_TRAIN_DETERMINISTIC"], os.environ["E4B_TRAIN_DET_GATHER"]          # on a card each stage is a process
            with open(os.path.join(d, stage + ".json")) as f:
                doc = json.load(f)
            strict = X.read_strict(doc, tokens)
            print("OLN_REHEARSED", stage, "planted" if plant else "as it is", json.dumps(strict)[:600])
            assert strict["GRADS"] == ("FALSIFIED" if plant else "HELD") and not any(s["not_repeated"] for s in strict["strict"].values())
            assert len(doc["steps"]) == (4 if plant else 6) and all(r["chunked_losses"] for r in doc["steps"])
        X.put("new")
        assert X.main(["step", *args]) == 0
        with open(os.path.join(d, "steps.json")) as f:
            doc = json.load(f)
        for r in doc["steps"] + doc["warm"]:                                  # a CPU keeps no peak, and the lengths are a 32nd: dressed, so that the reducer's own checks run
            r["tokens"], r["peak_requested"] = r["tokens"] * 32, 1
        got = X.read_steps(doc)
        print("OLN_REHEARSED", "planted" if plant else "as it is", json.dumps(got))
        assert "steps_defect" not in got and got["LOOP"] == "HELD"
        assert all(s["gradients"] == ("other bits" if plant else "the same bits") for s in got["steps"].values())
    X.put.new = new
    X.put("new")


if __name__ == "__main__":
    main(*sys.argv[1:3])
