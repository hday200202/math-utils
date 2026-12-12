"""
Reference for the qwen4_moe architecture (Qwen4-35B-A3B), via transformers
itself (its Qwen4 code is on the main branch: pip install
git+https://github.com/huggingface/transformers).

Qwen4 is Qwen3.5's hybrid of Gated DeltaNet and gated attention with
Qwen3-Next's bank of experts, plus three pieces neither has, each the kind of
thing that produces confident nonsense rather than an error when misread:

  * the residual is four streams wide. "Gated residuals" normalise each
    stream on its own, gate every value through a low-rank bottleneck, take
    the mean as the block's input, and inject the block's output back into
    each stream by its own weight. There is no other norm in the model - no
    input, post-attention or final norm - and a last gated residual collapses
    the streams before lm_head.

  * one layer adds a per-layer embedding: each position's 2- and 3-grams of
    token ids, reset at every end-of-sequence, hashed into prime-sized tables
    whose rows are gated into every stream and run through a dilated causal
    convolution. The hash multipliers and table sizes are derived, not
    stored, so a wrong derivation reads the wrong rows of a table that is
    otherwise exactly right.

  * attention past a token budget sees only the groups of keys a small
    indexer scores highest. The budget here is tiny, so the test sequence
    goes well past it and the selection - pooled keys, their rotation to the
    group's first position, the ReLU scores, the tail - is all exercised.

The tiny model is saved in the REAL checkpoint's layout: experts stacked as
gate_up_proj [E, 2M, H], the n-gram table split into shard_{k} pieces, the
text tower under model.language_model., and a multimodal config.json with
the text settings in text_config. So the C++ loader opens it exactly as it
would the 113GB original.

    py tools/qwen4_oracle.py --out models/tiny-qwen4 --dump out/qwen4-oracle \\
        --tokenizer <a Qwen3.5/Qwen4 tokenizer.json>
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM


SHARDS = 4          # split_ngram_parts: how many pieces the n-gram table is saved in
TOKENS = "5,17,42,7,300,12,99,250,2,61,8,77,123,400,33,5,17,42,90,11"


def tiny_config():
    """
    Small enough to run instantly, and still exercising every axis: both
    layer kinds, grouped heads, a partial rotary factor, more experts than
    run, four streams, a per-layer embedding on a linear-attention layer (as in the real model), and an
    indexer budget the test sequence outgrows.
    """
    return Qwen4MoeTextConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"],
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],              # decoder layer 1, counting from zero
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=101,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=SHARDS,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        output_gate_type="sigmoid",
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        hidden_act="silu",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )


class Recorder:
    """Keeps tensors under the names the C++ trace emits."""

    def __init__(self, dump_dir):
        self.dir = dump_dir
        self.entries = []
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)

    def add(self, name, tensor):
        if not self.dir or tensor is None:
            return
        a = np.ascontiguousarray(tensor.detach().to(torch.float32).numpy())
        a.tofile(os.path.join(self.dir, name + ".bin"))
        self.entries.append({"name": name, "shape": list(a.shape)})

    def finish(self):
        if not self.dir:
            return
        with open(os.path.join(self.dir, "manifest.json"), "w") as f:
            json.dump(self.entries, f, indent=2)


def attach(model, rec, hc):
    handles = []
    lm = model.model

    def first(output):
        return output[0] if isinstance(output, tuple) else output

    def hook(name, transform=None):
        def fn(_module, _inputs, output):
            out = first(output)
            rec.add(name, transform(out) if transform else out)
        return fn

    # the C++ residual starts as hc copies of the embedding
    handles.append(lm.embed_tokens.register_forward_hook(
        hook("embed", lambda t: t.repeat(1, 1, hc))))

    for i, layer in enumerate(lm.layers):
        tag = "l" + str(i) + "."
        if layer.ple is not None:
            handles.append(layer.ple.register_forward_hook(hook(tag + "ple")))
        # a gated residual returns (block input, streams, inject): the block input
        handles.append(layer.attn_hyper_connection.register_forward_hook(hook(tag + "ln1")))
        handles.append(layer.mlp_hyper_connection.register_forward_hook(hook(tag + "ln2")))
        mixer = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
        handles.append(mixer.register_forward_hook(hook(tag + "attnout")))
        handles.append(layer.mlp.register_forward_hook(hook(tag + "mlpout")))
        handles.append(layer.register_forward_hook(hook(tag + "res2")))

    handles.append(lm.hyper_connection_mixer.register_forward_hook(hook("norm")))
    return handles


def checkpoint_state(model, cfg):
    """
    The hub's layout: the text tower under model.language_model., experts
    left stacked, the n-gram table cut into SHARDS row-ranges. Floats go to
    bfloat16 as the real checkpoint has them; the integer buffers stay as
    they are.
    """
    state = {}
    for key, value in model.state_dict().items():
        name = "model.language_model." + key[len("model."):] if key.startswith("model.") else key
        if name.endswith("ngram_embedding.weight"):
            base = name[: -len("weight")]
            for k, piece in enumerate(torch.chunk(value, SHARDS, dim=0)):
                state[base + "shard_" + str(k) + ".weight"] = piece
        else:
            state[name] = value
    return {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
            for k, v in state.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/tiny-qwen4")
    ap.add_argument("--dump", default="out/qwen4-oracle")
    ap.add_argument("--tokenizer", default="models/qwen3-0.6b/tokenizer.json")
    ap.add_argument("--tokens", default=TOKENS)
    args = ap.parse_args()

    torch.manual_seed(1234)

    cfg = tiny_config()
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM(cfg).eval()

    """
    A fresh init leaves norms at zero (so (1 + w) is exactly one), the router
    at zero (every expert equally likely), and gate projections that may be
    zero too - each of which would hide a mistake completely. Give every
    all-zero parameter something with structure, and the Gated DeltaNet decay
    and the n-gram table a realistic spread.
    """
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point() and torch.count_nonzero(p) == 0:
                p.normal_(0.0, 0.2)
        for layer in model.model.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                la.A_log.copy_(torch.log(torch.empty_like(la.A_log).uniform_(0.5, 8.0)))
                la.dt_bias.copy_(torch.empty_like(la.dt_bias).uniform_(-1.0, 1.0))
            layer.mlp.gate.weight.normal_(0.0, 0.5)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding.weight.normal_(0.0, 0.5)

        # logits of order one, so the comparison at the end discriminates
        model.lm_head.weight.normal_(0.0, 0.5)

    """
    The C++ side loads the bfloat16 copy; run the reference on the same
    rounded values so the comparison measures the implementation rather than
    the rounding.
    """
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(p.to(torch.bfloat16).to(p.dtype))

    os.makedirs(args.out, exist_ok=True)
    save_file(checkpoint_state(model, cfg), os.path.join(args.out, "model.safetensors"))

    text = json.loads(cfg.to_json_string())
    text["model_type"] = "qwen4_moe_text"
    text["layer_types"] = ["linear_attention", "linear_attention", "full_attention", "full_attention"]
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text,
        "tie_word_embeddings": False,
    }
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    if os.path.exists(args.tokenizer):
        shutil.copyfile(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    else:
        print("  no tokenizer at " + args.tokenizer + " - copy one in by hand")

    ids = [int(t) for t in args.tokens.split(",")]

    rec = Recorder(args.dump)
    handles = attach(model, rec, cfg.hc_count)
    with torch.no_grad():
        out = model(torch.tensor([ids]), use_cache=False)
    for h in handles:
        h.remove()

    logits = out.logits[0, -1].to(torch.float32).numpy()
    rec.add("logits", torch.tensor(logits))
    rec.finish()

    print("wrote " + args.out)
    print("  layers      " + str(cfg.layer_types))
    print("  ids         " + str(ids))
    print("  argmax      " + str(int(logits.argmax())))
    print("  logits[:6]  " + np.array2string(logits[:6], precision=5))
    if args.dump:
        print("  dumped " + str(len(rec.entries)) + " tensors to " + args.dump)


if __name__ == "__main__":
    main()
