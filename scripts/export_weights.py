#!/usr/bin/env python3
"""Export the stock DeepFilterNet3 checkpoint as a flat FP32 weight file for undeafen3.

Requires the upstream DeepFilterNet Python package (``pip install deepfilternet``,
tested with 0.5.x), plus torch and numpy. On first use, upstream may download the
pretrained DeepFilterNet3 checkpoint to its own cache; nothing is downloaded or
bundled by this repository.

The exported values are the same trained weights. The only transformations are:

* folding each eval-mode BatchNorm into the preceding convolution
  (W' = W * s, b' = beta - mean * s, s = gamma / sqrt(var + eps)), an exact
  algebraic rewrite up to FP32 rounding;
* repacking tensor layouts for channels-last inference (documented per tensor
  below).

No values are dropped, pruned, or quantized.

File format (little endian):

    magic b"DFN3RT01" | u32 tensor_count
    tensor_count x { u16 name_len | name (UTF-8) | u32 numel | f32[numel] }

Usage:

    python scripts/export_weights.py OUT.bin [--model-dir DIR]

OUT.bin is typically weights/undeafen3_fp32.bin (about 8.5 MB), which the build
and wrapper look for by default. Do not commit exported weights to git.

Example tensor layouts:

* ``enc.erb_conv1.pw``: [64 out][64 in] pointwise weights with BatchNorm folded;
  ``enc.erb_conv1.b``: [64] folded bias.
* ``enc.erb_conv0.w``: [64][1][3][3] depthwise-spatial kernel with BatchNorm folded.
* ``erb_widths``: 32 ERB band widths as floats.
"""

import argparse
import os
import struct
import sys
import types

import numpy as np
import torch


def _shim_torchaudio():
    """Provide torchaudio.backend.common, which DeepFilterNet 0.5.x imports and torchaudio 2.x removed."""
    try:
        import torchaudio.backend.common  # noqa: F401
    except Exception:
        import torchaudio

        backend = types.ModuleType("torchaudio.backend")
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = getattr(torchaudio, "AudioMetaData", None)
        backend.common = common
        sys.modules["torchaudio.backend"] = backend
        sys.modules["torchaudio.backend.common"] = common


def load_stock_model(model_dir=None):
    """Load the upstream DeepFilterNet3 model and its DF state via ``df.enhance.init_df``.

    Returns (model, df_state). Handles both the 3-tuple returned by DeepFilterNet
    0.5.x and the 4-tuple returned by newer upstream revisions.
    """
    _shim_torchaudio()
    from df.enhance import init_df

    kwargs = {"log_level": "ERROR", "log_file": None}
    if model_dir is not None:
        kwargs["model_base_dir"] = model_dir
    try:
        result = init_df(**kwargs)
    except TypeError:
        # Older releases may not accept log_file=None.
        kwargs.pop("log_file", None)
        result = init_df(**kwargs)
    return result[0], result[1]


def bn_fold(bn):
    """Return (scale, bias) of an eval BatchNorm as float64 numpy arrays."""
    scale = bn.weight.detach().double() / (bn.running_var.double() + bn.eps).sqrt()
    bias = bn.bias.detach().double() - bn.running_mean.double() * scale
    return scale.numpy(), bias.numpy()


def export_model(model, df_state, out_path):
    """Write the exported weights to ``out_path``. Returns (tensor_count, float_count)."""
    model.eval()
    tensors = []

    def add(name, arr):
        tensors.append((name, np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)))

    def weight(mod):
        return mod.weight.detach().double().cpu().numpy()

    def sep(prefix, seq):
        """Conv2dNormAct: [pad] conv [1x1] BN act -> dw/pw + folded bias."""
        convs = [x for x in seq if x.__class__.__name__ in ("Conv2d", "ConvTranspose2d")]
        bn = [x for x in seq if x.__class__.__name__ == "BatchNorm2d"][0]
        s, b = bn_fold(bn)
        if len(convs) == 2:  # grouped/depthwise conv, then 1x1 pointwise
            add(prefix + ".dw", weight(convs[0]))
            pw = weight(convs[1])[:, :, 0, 0] * s[:, None]  # [out][in]
            add(prefix + ".pw", pw)
        else:  # single conv: fold BN into it directly
            k = weight(convs[0])
            add(prefix + ".w", k * s.reshape(-1, *([1] * (k.ndim - 1))))
        add(prefix + ".b", b)

    def gru(prefix, g):
        add(prefix + ".lin_in", weight(g.linear_in[0]))
        for layer in range(g.gru.num_layers):
            for key in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                add(f"{prefix}.l{layer}.{key}", getattr(g.gru, f"{key}_l{layer}").detach().cpu())
        if not isinstance(g.linear_out, torch.nn.Identity):
            add(prefix + ".lin_out", weight(g.linear_out[0]))

    enc, erb_dec, df_dec = model.enc, model.erb_dec, model.df_dec

    sep("enc.erb_conv0", enc.erb_conv0)  # w [64][1][3][3]
    for name in ("erb_conv1", "erb_conv2", "erb_conv3", "df_conv1"):
        sep("enc." + name, getattr(enc, name))  # dw [64][1][1][3], pw [64][64]
    sep("enc.df_conv0", enc.df_conv0)  # dw [64][1][3][3] (2 groups), pw [64][64]
    add("enc.df_fc_emb", weight(enc.df_fc_emb[0]))  # [32][96][16]

    gru("enc.emb_gru", enc.emb_gru)  # lin_in [16][32][16], lin_out [16][16][32]
    gru("erb.emb_gru", erb_dec.emb_gru)  # 2 layers
    for name in ("conv3p", "conv2p", "conv1p", "conv0p"):
        sep("erb." + name, getattr(erb_dec, name))  # w [64][1][1][1] per-channel scale
    sep("erb.convt3", erb_dec.convt3)  # dw [64][1][1][3], pw
    sep("erb.convt2", erb_dec.convt2)  # dw = ConvT weight [64][1][1][3], pw
    sep("erb.convt1", erb_dec.convt1)
    sep("erb.conv0_out", erb_dec.conv0_out)  # w [1][64][1][3]
    gru("df.df_gru", df_dec.df_gru)  # lin_in [8][64][32], 2 layers, no lin_out
    add("df.df_skip", weight(df_dec.df_skip))  # [16][32][16]
    sep("df.df_convp", df_dec.df_convp)  # dw [10][32][5][1] (2 groups), pw [10][10]
    add("df.df_out", weight(df_dec.df_out[0]))  # [16][16][60]
    add("erb_widths", np.asarray(df_state.erb_widths(), dtype=np.float32))

    with open(out_path, "wb") as fh:
        fh.write(b"DFN3RT01")
        fh.write(struct.pack("<I", len(tensors)))
        for name, arr in tensors:
            encoded = name.encode()
            fh.write(struct.pack("<H", len(encoded)) + encoded + struct.pack("<I", arr.size))
            fh.write(arr.astype("<f4").tobytes())
    float_count = sum(arr.size for name, arr in tensors if name != "erb_widths")
    return len(tensors), float_count


def main():
    parser = argparse.ArgumentParser(description="Export stock DeepFilterNet3 weights for undeafen3.")
    parser.add_argument("out", help="output weight file, e.g. weights/undeafen3_fp32.bin")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="optional upstream model directory (default: let DeepFilterNet load its pretrained DeepFilterNet3)",
    )
    args = parser.parse_args()
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    model, df_state = load_stock_model(args.model_dir)
    count, floats = export_model(model, df_state, args.out)
    print(f"wrote {args.out}: {count} tensors, {floats} floats")


if __name__ == "__main__":
    main()
