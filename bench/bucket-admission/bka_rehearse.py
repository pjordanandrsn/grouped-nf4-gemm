# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CPU rehearsal of bka_box.py's model stage and reducer: a tiny random Qwen3-MoE through experts4bit-qlora's own loader and
``enable_fast_train``, with grouped-nf4-gemm's real LoRA delta. The one stand-in is the frozen projection, which needs a GPU.
Needs experts4bit-qlora, transformers and bitsandbytes. Never a reading: every file it writes says ``smoke``.

    PYTHONPATH=<e4b>:<gnf4>/kernel python bka_rehearse.py DIR
"""
import json
import os
import sys

import torch

E, HID, INTER = 16, 128, 128


def tiny_checkpoint(d):
    import tokenizers
    import transformers as tr
    from safetensors.torch import save_file
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate([chr(c) for c in range(32, 127)] + ["\n"])}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>").save_pretrained(d)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=HID, intermediate_size=256, moe_intermediate_size=INTER, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=E, num_experts_per_tok=4, vocab_size=len(vocab), decoder_sparse_step=1,
        mlp_only_layers=[], max_position_embeddings=4096, tie_word_embeddings=False))
    new = {}
    for k, v in model.state_dict().items():
        stem, _, leaf = k.rpartition(".")
        if leaf == "gate_up_proj":
            for e in range(E):
                new[f"{stem}.{e}.gate_proj.weight"], new[f"{stem}.{e}.up_proj.weight"] = v[e].chunk(2, dim=0)
        elif leaf == "down_proj" and v.dim() == 3:
            new.update({f"{stem}.{e}.down_proj.weight": v[e] for e in range(E)})
        else:
            new[k] = v
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


class FrozenStandIn(torch.autograd.Function):
    """The frozen grouped projection in plain torch: bitsandbytes' NF4 code, two indices a byte, one absmax per 64 weights."""

    @staticmethod
    def weight(packed, absmax, e):
        import bitsandbytes.functional as F
        code = F.get_4bit_type("nf4", device="cpu").float()
        flat = packed[e].reshape(-1)
        q = torch.stack([flat >> 4, flat & 15], dim=1).reshape(-1).long()
        return (code[q] * absmax[e].reshape(-1).float().repeat_interleave(64)).view(packed.shape[1], -1)

    @staticmethod
    def forward(ctx, a, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
        ctx.args = (sizes, expert_ids, weights_fn or (lambda: (packed, absmax)))
        W = [FrozenStandIn.weight(packed, absmax, e) for e in expert_ids]
        return torch.cat([x.float() @ w.T for x, w in zip(a.split(sizes), W)]).to(a.dtype)

    @staticmethod
    def backward(ctx, g):
        sizes, expert_ids, weights = ctx.args
        packed, absmax = weights()
        return (torch.cat([x.float() @ FrozenStandIn.weight(packed, absmax, e) for x, e in zip(g.split(sizes), expert_ids)]).to(g.dtype),
                *([None] * 6))


def main(d):
    import bka_box
    import nf4_qlora
    nf4_qlora.gemm_4bit_grouped_train = FrozenStandIn.apply
    os.environ.update(E4B_FUSED_ROPE="0", E4B_FUSED_RMSNORM="0", E4B_TRAIN_FUSE_QKV="0", E4B_CHUNKED_LM_LOSS="0",
                      NF4_QLORA_PAD_BUCKETS_MIN_ROWS="1", NF4_QLORA_PAD_BYTES_LIMIT=str(500 * (HID + 2 * INTER) * 4))
    ck = os.path.join(d, "ckpt")
    os.makedirs(ck, exist_ok=True)
    tiny_checkpoint(ck)
    with open(os.path.join(d, "data.json"), "w") as f:
        json.dump([{"text": "The quick brown fox jumps over the lazy dog. " * 6}] * 4, f)
    for ad in ("bf16", "fp32"):
        bka_box.main(["model", "--out", d, "--model", ck, "--data", os.path.join(d, "data.json"), "--adapters", ad, "--smoke"])
    bka_box.main(["reduce", "--out", d])
    # the smoke files are void as readings, but what the stage writes must pass the reducer's own checks of a whole cell
    for ad in ("bf16", "fp32"):
        with open(os.path.join(d, f"model-{ad}.json")) as f:
            pres = json.load(f)["presentations"]
        for s in bka_box.SHAPES:
            c = bka_box.read_cell([p for p in pres if p["shape"] == s])
            print("BKA_REHEARSED", ad, s, c["defects"], c.get("cos_defects"), "admitted", c.get("admitted"), "cos_min", c.get("cos_min"))
            assert not c["defects"] and not c["cos_defects"]


if __name__ == "__main__":
    main(sys.argv[1])
