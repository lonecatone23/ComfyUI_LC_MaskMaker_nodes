"""LC Kandinsky Upscale: Kandinsky ImageSR 2.0 (one-step flow super-resolution) in one node.

- 1x (same size, cleans blur and JPEG), 2x and 4x, creativity 0..8 (Kandinsky Lab's calibrated timesteps).
- int8 (4 GB) or w4a8 (2.3 GB) transformer, loaded through ComfyUI's own quantized ops; the FLUX.1 VAE.
  Both download on first use with the LC toast, or are found wherever they already are.
- detect_faces / protect_mask: faces get their own creativity (a second pass only on the tiles that touch them,
  blended in with a feathered mask).

Model code and tiling adapted from Kandinsky Lab's kandinsky-image-sr (MIT License, Copyright (c) 2026 kandinskylab,
https://github.com/kandinskylab/kandinsky-image-sr). Weights: Kandinsky-ImageSR-2.0 (MIT, Kandinsky Lab), single-file
int8 / w4a8 conversions from NidAll/Kandinsky-ImageSR-2.0-ComfyUI (MIT). FLUX.1 VAE: Apache-2.0, Black Forest Labs.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils
import folder_paths

from .lc_first_download import download, hf_url

MODEL_REPO = "NidAll/Kandinsky-ImageSR-2.0-ComfyUI"
MODELS = {  # choice: (file, size)
    "int8 (4 GB)": ("kandinsky-imagesr-2.0-int8-convrot.safetensors", "4.0 GB"),
    "w4a8 (2.3 GB, low VRAM)": ("kandinsky-imagesr-2.0-w4a8.safetensors", "2.3 GB"),
}
VAE_REPO, VAE_PATH, VAE_FILE = "Comfy-Org/Lumina_Image_2.0_Repackaged", "split_files/vae/ae.safetensors", "ae.safetensors"
VAE_ALIASES = ("ae.safetensors", "flux1_vae_bf16.safetensors", "flux_vae.safetensors", "flux1-vae.safetensors")
UPSCALE = ["1x (clean up)", "2x", "4x"]
# Kandinsky Lab's calibrated creativity levels 0..8 per factor (pipeline.py, 26-timestep release).
CREATIVITY = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_CONFIG = {"in_visual_dim": 16, "out_visual_dim": 16, "patch_size": [1, 2, 2], "model_dim": 2560, "ff_dim": 10240,
                  "num_visual_blocks": 50, "axes_dims": [32, 48, 48], "baked_latent_size": 128,
                  "baked_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17,
                                      0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38]}
TILE = 1024  # the baked model is trained and calibrated on 1024 px tiles (128 x 128 latents)
OVERLAP = 0.25
VAE_SCALE = 0.3611  # FLUX.1 VAE scaling factor; the model was trained on latent * scale, without the shift
VAE_CHUNK = 1
FACE_FEATHER = 0.012  # feather of the face hand-over, as a share of the output's long side
_CACHE = {"model": (None, None), "vae": (None, None)}


# ---------------------------------------------------------------- model
def _rotary(x, rope):
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).to(torch.float32)
    return (rope * x_).sum(dim=-1).reshape(*x.shape).to(torch.bfloat16).type_as(x)


def _modulated_norm(x, shift, scale):
    return (F.layer_norm(x.float(), x.shape[-1:]) * (scale.float() + 1.0) + shift.float()).type_as(x)


class _Attention(nn.Module):
    def __init__(self, dim, head_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.heads = dim // head_dim
        self.to_qkv = operations.Linear(dim, 3 * dim, bias=True, dtype=dtype, device=device)
        self.query_norm = operations.RMSNorm(head_dim, dtype=dtype, device=device)
        self.key_norm = operations.RMSNorm(head_dim, dtype=dtype, device=device)
        self.out_layer = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, x, rope):
        from comfy.ldm.modules.attention import optimized_attention

        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        shape = (*x.shape[:-1], self.heads, -1)
        q, k, v = q.reshape(shape), k.reshape(shape), v.reshape(shape)
        q = _rotary(self.query_norm(q.float()).type_as(q), rope)
        k = _rotary(self.key_norm(k.float()).type_as(k), rope)
        out = optimized_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.heads, skip_reshape=True)
        return self.out_layer(out)


class _FeedForward(nn.Module):
    def __init__(self, dim, ff_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.in_layer = operations.Linear(dim, ff_dim, bias=False, dtype=dtype, device=device)
        self.out_layer = operations.Linear(ff_dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return self.out_layer(F.gelu(self.in_layer(x)))


class _Block(nn.Module):
    def __init__(self, dim, ff_dim, head_dim, n_t, dtype=None, device=None, operations=None):
        super().__init__()
        self.self_attention = _Attention(dim, head_dim, dtype=dtype, device=device, operations=operations)
        self.feed_forward = _FeedForward(dim, ff_dim, dtype=dtype, device=device, operations=operations)
        # zero-text conditioning baked per timestep: attention shift/scale/gate, feed-forward shift/scale/gate
        self.register_buffer("modulation_table", torch.zeros(n_t, 6, dim, dtype=torch.float32))
        self.register_buffer("xattn_bias_table", torch.zeros(n_t, dim, dtype=torch.float32))

    def forward(self, x, rope, ti):
        mod = self.modulation_table[ti].to(x.device)  # (6, dim)
        shift, scale, gate = mod[0], mod[1], mod[2]
        x = (x.float() + gate * self.self_attention(_modulated_norm(x, shift, scale), rope).float()).type_as(x)
        x = (x.float() + self.xattn_bias_table[ti].to(x.device)).type_as(x)  # zero-text cross-attention = a constant
        shift, scale, gate = mod[3], mod[4], mod[5]
        return (x.float() + gate * self.feed_forward(_modulated_norm(x, shift, scale)).float()).type_as(x)


class _Embed(nn.Module):
    def __init__(self, in_dim, dim, patch, dtype=None, device=None, operations=None):
        super().__init__()
        self.patch = patch
        self.in_layer = operations.Linear(math.prod(patch) * in_dim, dim, dtype=dtype, device=device)

    def forward(self, x):  # x: (b, d, h, w, c)
        b, d, h, w, c = x.shape
        pt, ph, pw = self.patch
        x = x.view(b, d // pt, pt, h // ph, ph, w // pw, pw, c).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
        return self.in_layer(x)


class _Out(nn.Module):
    def __init__(self, dim, out_dim, patch, n_t, dtype=None, device=None, operations=None):
        super().__init__()
        self.patch = patch
        self.register_buffer("modulation_table", torch.zeros(n_t, 2, dim, dtype=torch.float32))
        self.out_layer = operations.Linear(dim, math.prod(patch) * out_dim, dtype=dtype, device=device)

    def forward(self, x, ti):
        mod = self.modulation_table[ti].to(x.device)
        x = self.out_layer(_modulated_norm(x, mod[0], mod[1]))
        b, d, h, w, _ = x.shape
        pt, ph, pw = self.patch
        x = x.view(b, d, h, w, -1, pt, ph, pw).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.flatten(1, 2).flatten(2, 3).flatten(3, 4)


class KandinskySR(nn.Module):
    """Kandinsky 5 visual DiT with zero-text conditioning baked into per-timestep tables. Norms and modulation in FP32,
    RoPE rounds through bfloat16, linears in the compute dtype (as the reference)."""

    def __init__(self, config, dtype=None, device=None, operations=None):
        super().__init__()
        self.timesteps = [float(t) for t in config["baked_timesteps"]]
        self.patch = tuple(config["patch_size"])
        self.axes_dims = tuple(config["axes_dims"])
        n_t, dim = len(self.timesteps), config["model_dim"]
        kw = {"dtype": dtype, "device": device, "operations": operations}
        self.visual_embeddings = _Embed(config["in_visual_dim"], dim, self.patch, **kw)
        self.visual_transformer_blocks = nn.ModuleList(
            [_Block(dim, config["ff_dim"], sum(self.axes_dims), n_t, **kw) for _ in range(config["num_visual_blocks"])])
        self.out_layer = _Out(dim, config["out_visual_dim"], self.patch, n_t, **kw)
        self.compute_dtype = dtype

    def index(self, t):
        for i, v in enumerate(self.timesteps):
            if abs(v - t) <= 1e-6:
                return i
        raise ValueError(f"[LC Kandinsky Upscale] timestep {t} is not in this model file (has {self.timesteps}). "
                         "Older 19-timestep files have no 1x; the files this node downloads have all 26.")

    def rope(self, d, h, w, device):
        parts = []
        for size, axes_dim in zip((d, h, w), self.axes_dims):
            half = axes_dim // 2
            freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
            parts.append(torch.outer(torch.arange(size, dtype=torch.float32), freqs).to(device))
        args = torch.cat([parts[0].view(1, d, 1, 1, -1).expand(1, d, h, w, -1),
                          parts[1].view(1, 1, h, 1, -1).expand(1, d, h, w, -1),
                          parts[2].view(1, 1, 1, w, -1).expand(1, d, h, w, -1)], dim=-1)
        rope = torch.stack([args.cos(), -args.sin(), args.sin(), args.cos()], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4).flatten(1, 3)

    def forward(self, latent, t):
        """Velocity for scaled FLUX latents (B, 16, H, W) at a baked timestep t."""
        ti = self.index(t)
        x = self.visual_embeddings(latent.permute(0, 2, 3, 1).unsqueeze(1).to(self.compute_dtype))
        shape = x.shape[:-1]
        rope = self.rope(shape[1], shape[2], shape[3], x.device)
        x = x.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            x = block(x, rope, ti)
        x = self.out_layer(x.reshape(*shape, -1), ti)
        return x.squeeze(1).permute(0, 3, 1, 2).float()


# ---------------------------------------------------------------- files
def _find(kind, names):
    want = {n.lower() for n in names}
    for name in folder_paths.get_filename_list(kind):
        if os.path.basename(name.replace("\\", "/")).lower() in want:
            return folder_paths.get_full_path(kind, name)
    return None


def _model_path(choice):
    filename, size = MODELS[choice]
    path = _find("diffusion_models", [filename])
    if path:
        return path
    dest = os.path.join(folder_paths.get_folder_paths("diffusion_models")[0], filename)
    if not os.path.isfile(dest):
        download(hf_url(MODEL_REPO, filename), dest, f"Kandinsky ImageSR 2.0 {choice.split(' ')[0]}", size)
    return dest


def _vae_path():
    path = _find("vae", VAE_ALIASES)
    if path:
        return path
    dest = os.path.join(folder_paths.get_folder_paths("vae")[0], VAE_FILE)
    if not os.path.isfile(dest):
        download(hf_url(VAE_REPO, VAE_PATH), dest, "FLUX.1 VAE", "335 MB")
    return dest


def load_model(path, device=None, offload=None):
    """ModelPatcher around KandinskySR. Quantized layers (comfy_quant keys) go through ComfyUI's mixed precision ops."""
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    config = dict(DEFAULT_CONFIG)
    for key in ("kandinsky_imagesr2_config", "kandinsky_image_sr_config"):
        if metadata and key in metadata:
            config.update(json.loads(metadata[key]))
            break
    if "visual_transformer_blocks.0.self_attention.to_qkv.weight" not in sd:
        raise RuntimeError(f"[LC Kandinsky Upscale] {os.path.basename(path)} is not a single-file Kandinsky ImageSR 2.0 "
                           f"checkpoint in the NidAll layout (fused to_qkv). Use the int8 / w4a8 files this node downloads.")
    load_device = device or mm.get_torch_device()
    offload_device = offload or mm.unet_offload_device()
    # bf16 like the reference; cards without it run fp32 (fp16 can overflow in this DiT)
    compute = torch.bfloat16 if mm.should_use_bf16(load_device) else torch.float32
    weight_dtype = sd["visual_embeddings.in_layer.weight"].dtype
    if any(k.endswith(".comfy_quant") for k in sd):
        ops = comfy.ops.mixed_precision_ops({}, compute, disabled=comfy.ops.get_disabled_quant_formats(load_device))
    else:
        ops = comfy.ops.pick_operations(weight_dtype, compute, load_device)
    model = KandinskySR(config, dtype=weight_dtype, device=offload_device, operations=ops)
    model.compute_dtype = compute
    model.manual_cast_dtype = compute if weight_dtype != compute or any(k.endswith(".comfy_quant") for k in sd) else None
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"[LC Kandinsky Upscale] {os.path.basename(path)}: missing {missing[:4]}, unexpected {unexpected[:4]}")
    model.eval()
    return comfy.model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device)


def _model(path):
    key, m = _CACHE["model"]
    if key != path:
        if m is not None:
            _CACHE["model"] = (None, None)
            del m
            mm.unload_all_models()
            mm.soft_empty_cache()
        print(f"[LC Kandinsky Upscale] loading {os.path.basename(path)}")
        m = load_model(path)
        _CACHE["model"] = (path, m)
    return m


def _vae(path):
    key, v = _CACHE["vae"]
    if key != path:
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        v = comfy.sd.VAE(sd=sd, metadata=metadata)
        v.throw_exception_if_invalid()
        _CACHE["vae"] = (path, v)
    return v


# ---------------------------------------------------------------- tiling
def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile, stride))
    if pos[-1] + tile < length:
        pos.append(length - tile)
    return pos


def window(size, top, bottom, left, right):
    """Hanning blend window that stays flat toward the picture's own borders."""
    ramp = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(size) / size)
    wy, wx = ramp.clone(), ramp.clone()
    if top:
        wy[:size // 2] = 1.0
    if bottom:
        wy[size // 2:] = 1.0
    if left:
        wx[:size // 2] = 1.0
    if right:
        wx[size // 2:] = 1.0
    return wy[:, None] * wx[None, :]


@torch.no_grad()
def upscale_one(patcher, vae, pixels, factor, t, keep=None, progress=None):
    """One picture (H, W, 3) 0..1 -> (H*f, W*f, 3). keep(row_cells) -> which tiles to run (None = all); tiles that are
    skipped get weight 0 and come back as NaN-free zeros with weight 0 (see the caller's blend)."""
    lq = pixels.movedim(-1, 0)[None, :3].float()
    h, w = lq.shape[-2:]
    lq_tile = TILE // factor
    stride = max(1, int(lq_tile * (1.0 - OVERLAP)))
    lq = F.pad(lq, (0, max(0, lq_tile - w), 0, max(0, lq_tile - h)), mode="replicate")
    tops = tile_positions(lq.shape[-2], lq_tile, stride)
    lefts = tile_positions(lq.shape[-1], lq_tile, stride)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]
    if keep is not None:
        cells = [rc for rc in cells if keep(tops[rc[0]] * factor, lefts[rc[1]] * factor, TILE)]
    out = torch.zeros(3, lq.shape[-2] * factor, lq.shape[-1] * factor)
    weight = torch.zeros(1, *out.shape[1:])
    if not cells:
        return out[:, :h * factor, :w * factor].movedim(0, -1), weight[:, :h * factor, :w * factor]
    mm.load_models_gpu([patcher], memory_required=256 * 1024 * 1024 + (TILE // 16) ** 2 * 80 * 1024)
    net = patcher.model
    for i in range(0, len(cells), VAE_CHUNK):
        mm.throw_exception_if_processing_interrupted()
        chunk = cells[i:i + VAE_CHUNK]
        tiles = []
        for r, c in chunk:
            tile = lq[:, :, tops[r]:tops[r] + lq_tile, lefts[c]:lefts[c] + lq_tile]
            if factor != 1:
                tile = F.interpolate(tile, size=(TILE, TILE), mode="bicubic", align_corners=False)
            tiles.append(tile)
        latents = vae.encode(torch.cat(tiles).clamp(0.0, 1.0).movedim(1, -1)).float() * VAE_SCALE
        fixed = []
        for lat in latents.split(1):
            mm.load_models_gpu([patcher], memory_required=256 * 1024 * 1024 + (TILE // 16) ** 2 * 80 * 1024)
            with torch.no_grad():
                lat = lat.to(patcher.load_device)
                fixed.append((lat - t * net(lat, t)).cpu())
        dec = vae.decode(torch.cat(fixed) / VAE_SCALE).float().cpu().clamp(0.0, 1.0)
        for (r, c), px in zip(chunk, dec.movedim(-1, 1)):
            wnd = window(TILE, r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1)
            y, x = tops[r] * factor, lefts[c] * factor
            out[:, y:y + TILE, x:x + TILE] += px * wnd
            weight[:, y:y + TILE, x:x + TILE] += wnd
        if progress is not None:
            progress.update(len(chunk))
    return out[:, :h * factor, :w * factor].movedim(0, -1), weight[:, :h * factor, :w * factor]


def _feather(mask, radius):
    """Separable gaussian on (H, W)."""
    if radius < 0.5:
        return mask
    r = max(1, int(radius * 3))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2 * radius * radius))
    k = (k / k.sum())
    m = mask[None, None]
    m = F.conv2d(F.pad(m, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    m = F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return m[0, 0]


def _wavelet_low(img, levels=5):
    """(3, H, W) -> low-frequency part (a trous wavelet, dilated 3x3 blur per level)."""
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
    k = k.view(1, 1, 3, 3).repeat(3, 1, 1, 1).to(img.device, img.dtype)
    low = img[None]
    for i in range(levels):
        d = 2 ** i
        low = F.conv2d(F.pad(low, (d, d, d, d), mode="replicate"), k, dilation=d, groups=3)
    return low[0]


def _color_lock(out, src, strength):
    """Pull the broad color and light of out (H, W, 3) back to src (bicubic of the input); fine detail stays."""
    if strength <= 0:
        return out
    dev = mm.get_torch_device()
    o = out.movedim(-1, 0).to(dev)
    ref = F.interpolate(src.movedim(-1, 0)[None].float().to(dev), size=o.shape[-2:], mode="bicubic", align_corners=False)[0]
    fixed = o - _wavelet_low(o) + _wavelet_low(ref)
    res = o + (fixed - o) * strength
    return res.clamp(0.0, 1.0).movedim(0, -1).cpu()


class LCKandinskyUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "One picture or a batch of pictures (each runs on its own). For stills, not video frames."}),
            "upscale": (UPSCALE, {"default": "2x",
                        "tooltip": "1x keeps the size and cleans blur and JPEG damage (good before editing). 2x / 4x upscale."}),
            "creativity": ("INT", {"default": 4, "min": 0, "max": 8,
                           "tooltip": "How much new detail the model draws. 0 stays closest to the picture (old photos, 4x of real faces). "
                                      "4 = real skin and wrinkles. 8 = strongest: fixes heavy blur at 1x, overcooks at 2x / 4x."}),
            "model": (list(MODELS), {"default": "int8 (4 GB)",
                      "tooltip": "int8: the most faithful. w4a8: same look in tests, 2 GB less VRAM (a touch softer at 4x, creativity 0). "
                                 "⚠️ Downloads on first use, with the FLUX.1 VAE (335 MB) if you don't have ae.safetensors and none is wired."}),
        }, "optional": {
            "protect_mask": ("MASK", {"tooltip": "Optional. Inside the mask the picture uses face_creativity instead. A wired mask "
                                                 "wins over detect_faces."}),
            "detect_faces": ("BOOLEAN", {"default": True,
                             "tooltip": "Finds faces (the models LC Relay VSR uses) and gives them face_creativity. Off: faces "
                                        "get the same creativity as everything else, and at 4+ pores turn into dark specks."}),
            "face_creativity": ("INT", {"default": 2, "min": 0, "max": 8,
                                "tooltip": "Creativity inside the faces / protect_mask. Lower keeps a real face's identity; "
                                           "higher rebuilds garbled small faces."}),
            "color_lock": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.25,
                           "tooltip": "Holds the picture's own color and light. 0 = the model's look (darker, richer: good on "
                                      "dark or black and white pictures). 1 = the source's color. 0.5 fits most pictures. "
                                      "Detail is the same at every setting."}),
            "vae": ("VAE", {"tooltip": "Optional. Wire the FLUX.1 VAE you already loaded (ae.safetensors) and the node uses it "
                                       "instead of loading its own. Any other VAE (your model's, or one Anything Everywhere wires in) is ignored and the node loads its own."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "protected")
    OUTPUT_TOOLTIPS = ("The upscaled pictures.", "The face / protect mask at the new size (empty when none).")
    FUNCTION = "run"
    CATEGORY = "LC MaskMaker/upscale"
    DESCRIPTION = ("Kandinsky ImageSR 2.0: one-step super-resolution for stills. 1x cleans up, 2x / 4x upscale, with real "
                   "skin and hair detail. Models download on first use (MIT).")

    @torch.no_grad()
    def run(self, image, upscale, creativity, model, protect_mask=None, detect_faces=False, face_creativity=2, color_lock=0.5,
            vae=None):
        factor = int(upscale[0])
        t = CREATIVITY[factor][int(creativity)]
        t_face = CREATIVITY[factor][int(face_creativity)]
        patcher = _model(_model_path(model))
        if vae is not None and (getattr(vae, "latent_channels", 16) != 16 or getattr(vae, "latent_dim", 2) != 2):
            # not the FLUX.1 VAE (16 channels is not enough: the Qwen-Image / Wan VAE of Krea 2 also has 16, but makes
            # video-shaped latents). Anything Everywhere wires the model's VAE into this socket on its own, so this is
            # not an error: use our own.
            print("[LC Kandinsky Upscale] the wired VAE is not the FLUX.1 VAE: using ae.safetensors instead")
            vae = None
        if vae is None:
            vae = _vae(_vae_path())
        B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        oh, ow = H * factor, W * factor
        masks = None
        if protect_mask is not None:
            masks = protect_mask.reshape(-1, *protect_mask.shape[-2:]).float().cpu()
        elif detect_faces:
            from .lc_relay_vsr import _face_masks
            masks = _face_masks(image, 1)
        lq_tile = TILE // factor
        stride = max(1, int(lq_tile * (1.0 - OVERLAP)))
        n_tiles = len(tile_positions(max(H, lq_tile), lq_tile, stride)) * len(tile_positions(max(W, lq_tile), lq_tile, stride))
        two = masks is not None and t_face != t
        progress = comfy.utils.ProgressBar(B * n_tiles * (2 if two else 1))
        out = torch.empty((B, oh, ow, 3), dtype=torch.float32)
        prot = torch.zeros((B if masks is not None else 1, oh, ow), dtype=torch.float32)
        for i in range(B):
            px, wt = upscale_one(patcher, vae, image[i], factor, t, progress=progress)
            base = px / wt.movedim(0, -1).clamp_min(1e-6)
            if masks is not None:
                m = masks[min(i, masks.shape[0] - 1)]
                m = F.interpolate(m[None, None], size=(oh, ow), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
                prot[i] = m
                if two and float(m.max()) > 0.01:
                    ys, xs = torch.nonzero(m > 0.01, as_tuple=True)
                    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())

                    def touches(ty, tx, size):
                        return ty <= y1 and ty + size > y0 and tx <= x1 and tx + size > x0

                    fpx, fwt = upscale_one(patcher, vae, image[i], factor, t_face, keep=touches, progress=progress)
                    face = fpx / fwt.movedim(0, -1).clamp_min(1e-6)
                    blend = _feather(m, FACE_FEATHER * max(oh, ow)) * (fwt[0] > 1e-3).float()
                    base = base * (1 - blend[..., None]) + face * blend[..., None]
            out[i] = _color_lock(base.clamp(0.0, 1.0), image[i], float(color_lock))
        return (out, prot)


NODE_CLASS_MAPPINGS = {"LCKandinskyUpscale": LCKandinskyUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"LCKandinskyUpscale": "LC Kandinsky Upscale"}
