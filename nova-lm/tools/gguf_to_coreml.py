#!/usr/bin/env python3
"""Convert a GPT-2 GGUF model (with optional nova.ent / nova.seg heads) to a
CoreML Multi-Function ANE mlpackage + compiled mlmodelc + auxiliary binary.

Usage:
    python gguf_to_coreml.py \
        --gguf /path/to/gpt2.gguf \
        --out-dir /path/to/model_dir
"""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Minimal GGUF v2/v3 reader (F32, F16, Q8_0)
# ---------------------------------------------------------------------------

GGUF_TYPE_FMT = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8


def _dequant_q8_0(raw: bytes, n_elems: int) -> np.ndarray:
    """Dequantize GGML Q8_0 blocks (32 elems/block: fp16 scale + 32 int8)."""
    n_blocks = n_elems // 32
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    return (blocks["d"].astype(np.float32)[:, None] * blocks["qs"].astype(np.float32)).reshape(-1)


class GGUFFile:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {magic!r}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {version}")

            def read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def read_val(vtype: int) -> Any:
                if vtype == 8:
                    return read_str()
                if vtype == 9:
                    elem_type, count = struct.unpack("<IQ", f.read(12))
                    if elem_type == 8:
                        return [read_str() for _ in range(count)]
                    fmt = GGUF_TYPE_FMT[elem_type]
                    sz = struct.calcsize(fmt)
                    data = f.read(sz * count)
                    return list(struct.unpack("<" + fmt[1:] * count, data))
                fmt = GGUF_TYPE_FMT[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

            for _ in range(n_kv):
                k = read_str()
                vt = struct.unpack("<I", f.read(4))[0]
                self.kv[k] = read_val(vt)

            for _ in range(n_tensors):
                name = read_str()
                ndim = struct.unpack("<I", f.read(4))[0]
                # GGUF stores dims innermost-first; reverse for C-order numpy shape.
                dims = tuple(reversed(struct.unpack(f"<{ndim}Q", f.read(8 * ndim))))
                ttype, offset = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (dims, ttype, offset)

            align = int(self.kv.get("general.alignment", 32))
            pos = f.tell()
            self.data_offset = (pos + align - 1) // align * align

    def load_tensor(self, name: str) -> np.ndarray:
        dims, ttype, offset = self.tensors[name]
        n_elems = int(np.prod(dims))
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + offset)
            if ttype == GGML_TYPE_F32:
                arr = np.frombuffer(f.read(n_elems * 4), dtype=np.float32).copy()
            elif ttype == GGML_TYPE_F16:
                arr = np.frombuffer(f.read(n_elems * 2), dtype=np.float16).astype(np.float32)
            elif ttype == GGML_TYPE_Q8_0:
                if n_elems % 32 != 0:
                    raise ValueError(f"Q8_0 tensor {name} has {n_elems} elems (not divisible by 32)")
                raw = f.read((n_elems // 32) * 34)
                arr = _dequant_q8_0(raw, n_elems)
            else:
                raise ValueError(f"Unsupported GGML tensor type {ttype} for {name}")
        return arr.reshape(dims)


# ---------------------------------------------------------------------------
# PyTorch GPT-2 ANE Model (4D [1, C, 1, S] Conv2d layout)
# ---------------------------------------------------------------------------

def _ln_4d(
    x: torch.Tensor,
    d: int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """LayerNorm over channel dim C for [1, C, 1, S] tensor."""
    x_perm = x.permute(0, 2, 3, 1)  # [1, 1, S, C]
    y = F.layer_norm(x_perm, (d,), weight, bias, eps=eps)
    return y.permute(0, 3, 1, 2)


class GPT2AneBlock(nn.Module):
    def __init__(self, d: int, nh: int, ffn: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d = d
        self.nh = nh
        self.hd = d // nh
        self.scale = 1.0 / math.sqrt(self.hd)
        self.eps = eps

        self.attn_norm_weight = nn.Parameter(torch.ones(d))
        self.attn_norm_bias = nn.Parameter(torch.zeros(d))
        self.attn_qkv = nn.Conv2d(d, 3 * d, kernel_size=1)
        self.attn_output = nn.Conv2d(d, d, kernel_size=1)

        self.ffn_norm_weight = nn.Parameter(torch.ones(d))
        self.ffn_norm_bias = nn.Parameter(torch.zeros(d))
        self.ffn_up = nn.Conv2d(d, ffn, kernel_size=1)
        self.ffn_down = nn.Conv2d(ffn, d, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,          # [1, D, 1, n]
        k_past: torch.Tensor,     # [1, NH, kv_len, HD]
        v_past: torch.Tensor,     # [1, NH, kv_len, HD]
        attn_mask: torch.Tensor,  # [1, 1, n, kv_len + n]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = _ln_4d(x, self.d, self.attn_norm_weight, self.attn_norm_bias, self.eps)
        qkv = self.attn_qkv(h)  # [1, 3*D, 1, n]
        q, k, v = qkv.split(self.d, dim=1)

        q_h = q.view(1, self.nh, self.hd, -1).permute(0, 1, 3, 2)  # [1, NH, n, HD]
        k_h = k.view(1, self.nh, self.hd, -1).permute(0, 1, 3, 2)  # [1, NH, n, HD]
        v_h = v.view(1, self.nh, self.hd, -1).permute(0, 1, 3, 2)  # [1, NH, n, HD]

        k_all = torch.cat([k_past, k_h], dim=2)  # [1, NH, kv_len + n, HD]
        v_all = torch.cat([v_past, v_h], dim=2)  # [1, NH, kv_len + n, HD]

        scores = torch.matmul(q_h, k_all.transpose(-1, -2)) * self.scale
        scores = scores + attn_mask
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v_all)  # [1, NH, n, HD]

        attn_4d = attn.permute(0, 1, 3, 2).contiguous().view(1, self.d, 1, -1)
        x = x + self.attn_output(attn_4d)

        h = _ln_4d(x, self.d, self.ffn_norm_weight, self.ffn_norm_bias, self.eps)
        h = self.ffn_up(h)
        h = F.gelu(h, approximate="tanh")
        h = self.ffn_down(h)
        x = x + h
        return x, k_h.squeeze(0), v_h.squeeze(0)


class GPT2AneModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        npos: int,
        d: int,
        nh: int,
        nl: int,
        ffn: int,
        e_layer: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d = d
        self.nl = nl
        self.e_layer = e_layer
        self.eps = eps

        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(npos, d)
        self.blocks = nn.ModuleList([GPT2AneBlock(d, nh, ffn, eps) for _ in range(nl)])
        self.output_norm_weight = nn.Parameter(torch.ones(d))
        self.output_norm_bias = nn.Parameter(torch.zeros(d))
        self.lm_head = nn.Conv2d(d, vocab_size, kernel_size=1, bias=False)

    def forward(
        self,
        tok: torch.Tensor,        # [1, n] int32
        pos: torch.Tensor,        # [1, n] int32
        k_cache: torch.Tensor,    # [L, NH, kv_len, HD] float16
        v_cache: torch.Tensor,    # [L, NH, kv_len, HD] float16
        attn_mask: torch.Tensor,  # [1, 1, n, kv_len + n] float16
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (self.wte(tok) + self.wpe(pos)).transpose(1, 2).unsqueeze(2)  # [1, D, 1, n]
        ent_x = x
        k_new_list: list[torch.Tensor] = []
        v_new_list: list[torch.Tensor] = []

        for l, blk in enumerate(self.blocks):
            x, k_l, v_l = blk(x, k_cache[l : l + 1], v_cache[l : l + 1], attn_mask)
            k_new_list.append(k_l)
            v_new_list.append(v_l)
            if self.e_layer > 0 and l + 1 == self.e_layer:
                # Match tree_lm.h: ggml_norm(ctx, x, 1e-5f) with no affine weight/bias.
                ent_x = F.layer_norm(x.squeeze(2).transpose(1, 2), (self.d,), eps=self.eps)

        if self.e_layer == 0:
            ent_x = torch.zeros_like(x.squeeze(2).transpose(1, 2))

        h_final_4d = _ln_4d(x, self.d, self.output_norm_weight, self.output_norm_bias, self.eps)
        h_final = h_final_4d.squeeze(2).transpose(1, 2)  # [1, n, D]

        logits = self.lm_head(h_final_4d).squeeze(2).transpose(1, 2)  # [1, n, V]
        # Explicit max-shifted LSE to prevent FP16 overflow on ANE when lse > 11.09.
        mx = torch.amax(logits, dim=-1, keepdim=True)
        lse = mx.squeeze(-1) + torch.log(torch.sum(torch.exp(logits - mx), dim=-1))

        k_new = torch.stack(k_new_list, dim=0)  # [L, NH, n, HD]
        v_new = torch.stack(v_new_list, dim=0)  # [L, NH, n, HD]
        return h_final, ent_x, lse, k_new, v_new


def load_pytorch_from_gguf(g: GGUFFile) -> tuple[GPT2AneModel, dict[str, int]]:
    nl = int(g.kv["gpt2.block_count"])
    d = int(g.kv["gpt2.embedding_length"])
    nh = int(g.kv["gpt2.attention.head_count"])
    ffn = int(g.kv.get("gpt2.feed_forward_length", 4 * d))
    eps = float(g.kv.get("gpt2.attention.layer_norm_epsilon", 1e-5))

    wte = g.load_tensor("token_embd.weight")  # [V, D]
    wpe = g.load_tensor("position_embd.weight")  # [npos, D]
    v_size, npos = wte.shape[0], wpe.shape[0]

    has_ent = "ent.fc1.w" in g.tensors
    has_seg = "seg.fc1.w" in g.tensors
    e_layer = int(g.kv.get("nova.ent.layer", 0)) if has_ent else (
        int(g.kv.get("nova.seg.layer", 0)) if has_seg else 0
    )

    model = GPT2AneModel(v_size, npos, d, nh, nl, ffn, e_layer, eps=eps)
    with torch.no_grad():
        model.wte.weight.copy_(torch.from_numpy(wte))
        model.wpe.weight.copy_(torch.from_numpy(wpe))
        out_w = g.load_tensor("output.weight") if "output.weight" in g.tensors else wte
        model.lm_head.weight.copy_(torch.from_numpy(out_w).view(v_size, d, 1, 1))
        model.output_norm_weight.copy_(torch.from_numpy(g.load_tensor("output_norm.weight")))
        model.output_norm_bias.copy_(torch.from_numpy(g.load_tensor("output_norm.bias")))

        for l in range(nl):
            blk = model.blocks[l]
            blk.attn_norm_weight.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.attn_norm.weight")))
            blk.attn_norm_bias.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.attn_norm.bias")))
            blk.attn_qkv.weight.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.attn_qkv.weight")).view(3 * d, d, 1, 1))
            blk.attn_qkv.bias.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.attn_qkv.bias")))
            blk.attn_output.weight.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.attn_output.weight")).view(d, d, 1, 1))
            blk.attn_output.bias.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.attn_output.bias")))
            blk.ffn_norm_weight.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.ffn_norm.weight")))
            blk.ffn_norm_bias.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.ffn_norm.bias")))
            blk.ffn_up.weight.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.ffn_up.weight")).view(ffn, d, 1, 1))
            blk.ffn_up.bias.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.ffn_up.bias")))
            blk.ffn_down.weight.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.ffn_down.weight")).view(d, ffn, 1, 1))
            blk.ffn_down.bias.copy_(torch.from_numpy(g.load_tensor(f"blk.{l}.ffn_down.bias")))

    model.eval()
    meta = {
        "L": nl,
        "D": d,
        "NH": nh,
        "V": v_size,
        "npos": npos,
        "e_layer": e_layer,
    }
    return model, meta


# ---------------------------------------------------------------------------
# Auxiliary binary writer (gpt2_ane_aux.bin)
# ---------------------------------------------------------------------------

def write_aux_bin(g: GGUFFile, meta: dict[str, int], out_path: Path) -> None:
    tokens: list[str] = g.kv["tokenizer.ggml.tokens"]
    v_size = meta["V"]
    if len(tokens) < v_size:
        raise ValueError(f"Vocab length {len(tokens)} < V {v_size}")
    tokens = tokens[:v_size]

    has_ent = int("ent.fc1.w" in g.tensors and "ent.fc2.w" in g.tensors)
    has_seg = int("seg.fc1.w" in g.tensors and "seg.fc2.w" in g.tensors)
    ent_h = int(g.kv.get("nova.ent.hidden", 0)) if has_ent else 0
    ent_nout = int(g.tensors["ent.fc2.w"][0][0]) if has_ent else 0
    seg_h = int(g.kv.get("nova.seg.hidden", 0)) if has_seg else 0
    seg_nout = int(g.tensors["seg.fc2.w"][0][0]) if has_seg else 0

    wte_f16 = np.ascontiguousarray(g.load_tensor("token_embd.weight"), dtype=np.float16)

    with open(out_path, "wb") as f:
        header = struct.pack(
            "<4s13I",
            b"NVAN",
            1,  # version
            meta["L"],
            meta["D"],
            meta["NH"],
            meta["V"],
            meta["npos"],
            meta["e_layer"],
            ent_h,
            ent_nout,
            seg_h,
            seg_nout,
            has_ent,
            has_seg,
        )
        f.write(header)

        for tok in tokens:
            tb = tok.encode("utf-8")
            f.write(struct.pack("<H", len(tb)))
            f.write(tb)

        f.write(wte_f16.tobytes())

        if has_ent:
            for name in ("ent.fc1.w", "ent.fc1.bias", "ent.fc2.w", "ent.fc2.bias"):
                f.write(np.ascontiguousarray(g.load_tensor(name), dtype=np.float32).tobytes())

        if has_seg:
            for name in ("seg.fc1.w", "seg.fc1.bias", "seg.fc2.w", "seg.fc2.bias"):
                f.write(np.ascontiguousarray(g.load_tensor(name), dtype=np.float32).tobytes())


# ---------------------------------------------------------------------------
# CoreML conversion & multi-function packing
# ---------------------------------------------------------------------------

BUCKETS = [
    ("b0_n1_kv256", 1, 256),
    ("b1_n24_kv256", 24, 256),
    ("b2_n32_kv1024", 32, 1024),
    ("b3_n64_kv256", 64, 256),
    ("b4_n32_kv512", 32, 512),
]


def convert_bucket(
    model: GPT2AneModel,
    meta: dict[str, int],
    n: int,
    kv_len: int,
    quant_cfg: cto.OptimizationConfig,
    dst_pkg: Path,
) -> None:
    l_cnt, nh, hd = meta["L"], meta["NH"], meta["D"] // meta["NH"]
    tok = torch.zeros((1, n), dtype=torch.int32)
    pos = torch.zeros((1, n), dtype=torch.int32)
    k_cache = torch.zeros((l_cnt, nh, kv_len, hd), dtype=torch.float32)
    v_cache = torch.zeros((l_cnt, nh, kv_len, hd), dtype=torch.float32)
    attn_mask = torch.zeros((1, 1, n, kv_len + n), dtype=torch.float32)

    with torch.no_grad():
        traced = torch.jit.trace(model, (tok, pos, k_cache, v_cache, attn_mask))

    inputs = [
        ct.TensorType(name="tok", shape=(1, n), dtype=np.int32),
        ct.TensorType(name="pos", shape=(1, n), dtype=np.int32),
        ct.TensorType(name="k_cache", shape=(l_cnt, nh, kv_len, hd), dtype=np.float16),
        ct.TensorType(name="v_cache", shape=(l_cnt, nh, kv_len, hd), dtype=np.float16),
        ct.TensorType(name="attn_mask", shape=(1, 1, n, kv_len + n), dtype=np.float16),
    ]
    outputs = [
        ct.TensorType(name="h_final", dtype=np.float16),
        ct.TensorType(name="ent_x", dtype=np.float16),
        ct.TensorType(name="lse", dtype=np.float16),
        ct.TensorType(name="k_new", dtype=np.float16),
        ct.TensorType(name="v_new", dtype=np.float16),
    ]

    mlmodel = ct.convert(
        traced,
        inputs=inputs,
        outputs=outputs,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
    )
    mlmodel_q = cto.linear_quantize_weights(mlmodel, config=quant_cfg)
    mlmodel_q.save(str(dst_pkg))


def build_multifunction(
    model: GPT2AneModel,
    meta: dict[str, int],
    mlpackage_path: Path,
) -> None:
    quant_cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            weight_threshold=512,
        )
    )

    if mlpackage_path.exists():
        shutil.rmtree(mlpackage_path)

    with tempfile.TemporaryDirectory(prefix="gpt2_ane_buckets_") as tmpdir:
        tmp = Path(tmpdir)
        desc = ct.utils.MultiFunctionDescriptor()
        for fn_name, n, kv_len in BUCKETS:
            pkg = tmp / f"{fn_name}.mlpackage"
            print(f"[convert] {fn_name} (n={n}, kv_len={kv_len})...")
            convert_bucket(model, meta, n, kv_len, quant_cfg, pkg)
            desc.add_function(str(pkg), src_function_name="main", target_function_name=fn_name)
        desc.default_function_name = BUCKETS[0][0]
        print(f"[pack] saving multifunction mlpackage to {mlpackage_path}...")
        ct.utils.save_multifunction(desc, str(mlpackage_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GPT-2 GGUF to CoreML Multi-Function ANE.")
    parser.add_argument("--gguf", type=Path, required=True, help="Input gpt2.gguf path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to gguf parent)")
    parser.add_argument("--no-compile", action="store_true", help="Skip xcrun coremlcompiler compile")
    args = parser.parse_args()

    out_dir = args.out_dir or args.gguf.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    mlpackage_path = out_dir / "gpt2_ane.mlpackage"
    mlmodelc_path = out_dir / "gpt2_ane.mlmodelc"
    aux_path = out_dir / "gpt2_ane_aux.bin"

    print(f"[load] reading {args.gguf}...")
    g = GGUFFile(args.gguf)
    model, meta = load_pytorch_from_gguf(g)
    print(f"[load] L={meta['L']} D={meta['D']} NH={meta['NH']} V={meta['V']} npos={meta['npos']} e_layer={meta['e_layer']}")

    print(f"[aux] writing {aux_path}...")
    write_aux_bin(g, meta, aux_path)

    build_multifunction(model, meta, mlpackage_path)

    if not args.no_compile:
        if mlmodelc_path.exists():
            shutil.rmtree(mlmodelc_path)
        print(f"[compile] running xcrun coremlcompiler compile -> {mlmodelc_path}...")
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(mlpackage_path), str(out_dir)],
            check=True,
        )
    print("[done]")


if __name__ == "__main__":
    main()
