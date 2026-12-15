"""
Reference for images through a Qwen vision-language model, via transformers.

Qwen4-35B-A3B carries the same vision tower as Qwen3.5 (Qwen3-VL's, with no
deepstack) and the same interleaved M-RoPE in its language model, and
transformers' Qwen3.5 code is what is installed - so the reference is a TINY
randomly initialised Qwen3_5ForConditionalGeneration. It checks:

  * the image processor: what pixel_values a known image becomes, and the
    smart_resize sizes for a spread of shapes
  * the vision tower alone, fed the processor's own pixel_values
  * the whole model on a prompt holding TWO images, with text before,
    between and after, and one decode step past it. The second image and the
    decode step are what catch a wrong M-RoPE shift: the positions after an
    image are not the slots, and only the cache remembers by how much.

    py tools/qwen35_vl_oracle.py --out models/tiny-qwen35-vl --dump out/qwen35-vl-oracle \\
        --tokenizer models/tiny-qwen4/tokenizer.json

The tokenizer is only there because the C++ loader wants one; the test feeds
token ids directly.
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen3_5Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
    smart_resize,
)

IMAGE, VIDEO, START, END = 500, 501, 502, 503
PATCH, MERGE, TEMPORAL = 8, 2, 2
MIN_PIXELS, MAX_PIXELS = 1024, 64 * 64 * 16
MEAN, STD = [0.48, 0.45, 0.40], [0.27, 0.26, 0.28]


def tiny_config():
    """
    Every axis the C++ reads: a rotary width where all three M-RoPE axes get
    frequencies (eight, dealt t h w t h w t h), grouped heads, both layer
    kinds, and a vision tower with more than one head, a non-square position
    table resample, and an output width equal to the text model's.
    """
    text = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention",
                     "linear_attention", "full_attention"],
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attention_bias=False,
        attn_output_gate=True,
        hidden_act="silu",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
    )
    vision = Qwen3_5VisionConfig(
        depth=2,
        hidden_size=64,
        num_heads=4,
        intermediate_size=96,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        temporal_patch_size=TEMPORAL,
        out_hidden_size=64,
        num_position_embeddings=36,
        in_channels=3,
        hidden_act="gelu_pytorch_tanh",
    )
    return Qwen3_5Config(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=START,
        vision_end_token_id=END,
        tie_word_embeddings=False,
    )


class Recorder:
    def __init__(self, dump_dir):
        self.dir = dump_dir
        self.entries = []
        os.makedirs(dump_dir, exist_ok=True)

    def add(self, name, array, dtype=np.float32):
        a = np.ascontiguousarray(np.asarray(array, dtype=dtype))
        a.tofile(os.path.join(self.dir, name + ".bin"))
        self.entries.append({"name": name, "shape": list(a.shape), "dtype": np.dtype(dtype).name})

    def finish(self, extra):
        with open(os.path.join(self.dir, "manifest.json"), "w") as f:
            json.dump({"tensors": self.entries, **extra}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/tiny-qwen35-vl")
    ap.add_argument("--dump", default="out/qwen35-vl-oracle")
    ap.add_argument("--tokenizer", default="models/tiny-qwen4/tokenizer.json")
    args = ap.parse_args()

    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)

    cfg = tiny_config()
    model = Qwen3_5ForConditionalGeneration(cfg).eval()

    with torch.no_grad():
        for layer in model.model.language_model.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                la.A_log.copy_(torch.log(torch.empty_like(la.A_log).uniform_(0.5, 8.0)))
                la.dt_bias.copy_(torch.empty_like(la.dt_bias).uniform_(-1.0, 1.0))
        # LayerNorms start as exactly 1 and 0, which would hide a swapped
        # weight and bias; and the position table should not be tiny
        for name, p in model.model.visual.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif "norm" in name and name.endswith("bias"):
                p.copy_(0.2 * torch.randn_like(p))
            elif name == "pos_embed.weight":
                p.copy_(torch.randn_like(p))
        # what is saved is bfloat16, so run the reference on exactly those values
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))

    os.makedirs(args.out, exist_ok=True)
    state = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(args.out, "model.safetensors"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(json.loads(cfg.to_json_string()), f, indent=2)
    with open(os.path.join(args.out, "preprocessor_config.json"), "w") as f:
        json.dump({"size": {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
                   "patch_size": PATCH, "temporal_patch_size": TEMPORAL, "merge_size": MERGE,
                   "image_mean": MEAN, "image_std": STD}, f, indent=2)
    if os.path.exists(args.tokenizer):
        shutil.copy(args.tokenizer, os.path.join(args.out, "tokenizer.json"))

    rec = Recorder(args.dump)

    # two images whose sides are already multiples of 16, so the processor
    # does not resize them and its pixels are exactly comparable
    images = [rng.integers(0, 256, size=(48, 80, 3), dtype=np.uint8),
              rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)]
    processor = Qwen2VLImageProcessorPil(
        patch_size=PATCH, temporal_patch_size=TEMPORAL, merge_size=MERGE,
        size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
        image_mean=MEAN, image_std=STD)
    pixels, grids = [], []
    for i, img in enumerate(images):
        out = processor(images=[img], return_tensors="pt")
        pixels.append(out["pixel_values"].to(torch.float32))
        grids.append(out["image_grid_thw"])
        rec.add("image" + str(i), img, np.uint8)
        rec.add("pixels" + str(i), out["pixel_values"].numpy())
    pixel_values = torch.cat(pixels)
    grid_thw = torch.cat(grids)

    with torch.no_grad():
        vis = model.model.visual(pixel_values, grid_thw=grid_thw).pooler_output
    rec.add("vision", vis.numpy())

    counts = [int(g.prod()) // (MERGE * MERGE) for g in grid_thw]
    prompt = ([5, 17, 42, START] + [IMAGE] * counts[0] + [END, 7, 300, START]
              + [IMAGE] * counts[1] + [END, 12, 99, 250])
    extra = 61
    ids = prompt + [extra]
    mm = [1 if t == IMAGE else 0 for t in ids]

    with torch.no_grad():
        positions, _ = model.model.get_rope_index(
            torch.tensor([ids]), mm_token_type_ids=torch.tensor([mm]), image_grid_thw=grid_thw)
        out = model(input_ids=torch.tensor([ids]), pixel_values=pixel_values,
                    image_grid_thw=grid_thw, mm_token_type_ids=torch.tensor([mm]), use_cache=False)
    rec.add("positions", positions[:, 0, :].numpy().T, np.int32)    # [tokens, 3]
    rec.add("logits_prompt", out.logits[0, -2].numpy())
    rec.add("logits_decode", out.logits[0, -1].numpy())

    # the same prompt with no images at all must be untouched by M-RoPE
    with torch.no_grad():
        plain = model(input_ids=torch.tensor([[5, 17, 42, 7, 300, 12]]), use_cache=False)
    rec.add("logits_text", plain.logits[0, -1].numpy())

    resize_cases = []
    for h, w in [(48, 80), (32, 32), (1, 1), (15, 17), (1000, 750), (4000, 3000), (720, 1280),
                 (100, 19000), (23, 23), (16, 48), (8, 8), (50, 50), (1080, 1920)]:
        for lo, hi in [(MIN_PIXELS, MAX_PIXELS), (65536, 16777216), (3136, 1003520)]:
            try:
                rh, rw = smart_resize(h, w, factor=PATCH * MERGE, min_pixels=lo, max_pixels=hi)
            except ValueError:
                rh, rw = 0, 0
            resize_cases.append([h, w, lo, hi, rh, rw])

    rec.finish({"prompt": prompt, "extra": extra, "grids": grid_thw.tolist(),
                "factor": PATCH * MERGE, "resize": resize_cases})

    print("wrote " + args.out)
    print("  grids       " + str(grid_thw.tolist()) + " -> tokens " + str(counts))
    print("  prompt      " + str(len(prompt)) + " tokens")
    print("  argmax      " + str(int(out.logits[0, -2].argmax())) + ", " + str(int(out.logits[0, -1].argmax())))
    print("  dumped " + str(len(rec.entries)) + " tensors to " + args.dump)


if __name__ == "__main__":
    main()
