"""
LC Damage Mask
--------------
Finds the damage on an old photo scan: thin scratches and cracks, dust specks and white flakes, and torn / missing
corners. Marks are things that stick out from what a slightly wider brush would paint there (morphological top-hat /
black-hat), and only where the photo is otherwise smooth, so eyelashes, hair and text edges are left alone.
With the optional `restored` input it also marks the small spots the edit model changed (scratches it painted over),
which catches damage the first pass misses.
"""

import cv2
import numpy as np
import torch

MARKS = ["light and dark", "light only", "dark only"]


def _gray_u8(img):
    """img (H,W,3) float 0-1 -> uint8 gray."""
    a = (img[..., :3].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def _grain(gray):
    """Robust noise level of the scan (median absolute difference to a 3x3 median)."""
    d = np.abs(gray.astype(np.int16) - cv2.medianBlur(gray, 3).astype(np.int16))
    return float(np.median(d)) * 1.4826


def _threshold(strength, grain):
    """strength 0-1 -> how far (0-255) a pixel must stick out to count. Never below 2.5x the grain."""
    base = 70.0 - 50.0 * float(strength)          # 0.0 -> 70, 0.5 -> 45, 1.0 -> 20
    return max(base, 2.5 * grain, 4.0)


def _odd(n):
    n = max(3, int(n))
    return n if n % 2 else n + 1


def find_marks(gray, strength, marks, max_width, min_line, max_speck, torn_edges):
    """gray uint8 (H,W). Returns (mask uint8 0/1, counts dict)."""
    h, w = gray.shape
    scale = min(1.0, 2048.0 / max(h, w))
    g = gray if scale >= 1.0 else cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    k = _odd(max_width * scale * 2 + 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    thr = _threshold(strength, _grain(g))

    # where is the picture smooth? (gradient of the scan with the marks brushed out)
    brushed = cv2.morphologyEx(cv2.morphologyEx(g, cv2.MORPH_OPEN, se), cv2.MORPH_CLOSE, se)
    bl = cv2.GaussianBlur(brushed, (0, 0), 1.5).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(bl, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(bl, cv2.CV_32F, 0, 1, ksize=3))
    smooth = cv2.dilate(grad, np.ones((5, 5), np.uint8)) < thr * 3.0

    # how busy is the picture around each pixel? (local spread of the scan with thin marks medianed out)
    # a mark has to stick out further than the texture it sits on (plaid, hair, wrinkles, teeth)
    med = cv2.medianBlur(g, min(k, 31) if min(k, 31) % 2 else min(k, 31) - 1).astype(np.float32)
    win = (max(9, k * 3) | 1,) * 2
    mu = cv2.blur(med, win)
    busy = np.sqrt(np.maximum(cv2.blur(med * med, win) - mu * mu, 0.0))
    local = np.maximum(thr, busy * 2.2)

    hit = np.zeros(g.shape, np.uint8)
    if marks in ("light and dark", "light only"):
        hit |= (cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se).astype(np.float32) > local).astype(np.uint8)
    if marks in ("light and dark", "dark only"):
        hit |= (cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se).astype(np.float32) > local * 1.2).astype(np.uint8)
    hit &= smooth.astype(np.uint8)

    n, lab, st, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
    min_line_s = max(4.0, min_line * scale)
    max_speck_s = max(1.0, max_speck * scale * scale)
    paper = float(np.percentile(g, 92))
    means = np.bincount(lab.ravel(), weights=g.ravel().astype(np.float64), minlength=n) / np.maximum(1, st[:, 4])
    keep = np.zeros(n, np.uint8)
    specks = lines = 0
    gh, gw = g.shape
    ring_px = max(3, k // 2)
    ring_se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))

    def plain_around(i):
        """Dust and scratches sit on plain picture; catchlights and jewelry sit next to strong shading."""
        x, y, bw, bh = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        x0, y0 = max(0, x - ring_px - 1), max(0, y - ring_px - 1)
        x1, y1 = min(gw, x + bw + ring_px + 1), min(gh, y + bh + ring_px + 1)
        comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_se) > 0) & (comp == 0) & (hit[y0:y1, x0:x1] == 0)
        vals = g[y0:y1, x0:x1][ring]
        if vals.size < 8:
            return True
        lo, hi = np.percentile(vals, (10, 90))
        return (hi - lo) < max(thr * 0.9, 12.0)

    for i in range(1, n):
        bw, bh, area = int(st[i, 2]), int(st[i, 3]), int(st[i, 4])
        long_side = max(bw, bh)
        fill = area / float(max(1, bw * bh))
        if long_side >= min_line_s and (fill < 0.35 or min(bw, bh) <= k) \
                and (long_side >= 3 * min_line_s or plain_around(i)):
            keep[i] = 1
            lines += 1
        elif ((area <= max_speck_s and (fill >= 0.3 or long_side <= 6)) or (area <= max_speck_s * 6 and fill >= 0.45 and means[i] >= paper and marks != "dark only")) \
                and plain_around(i):
            keep[i] = 1
            specks += 1
    mask = keep[lab]

    torn = 0
    if torn_edges:
        # bare paper: the brightest, flattest tone in the scan (old paper is cream, not pure white)
        flat = cv2.blur(np.abs(g.astype(np.float32) - cv2.blur(g.astype(np.float32), (7, 7))), (7, 7)) < 3.0
        white = ((g >= min(238.0, float(np.percentile(g, 99.0)) - 6.0)) & flat).astype(np.uint8)
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        gh, gw = g.shape
        for i in range(1, n2):
            x, y, bw, bh, area = (int(v) for v in st2[i])
            if (x == 0 or y == 0 or x + bw >= gw or y + bh >= gh) and area >= max(16, int(0.0005 * gh * gw)):
                mask[lab2 == i] = 1
                torn += 1
    if scale < 1.0:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask, {"specks": specks, "lines": lines, "torn": torn}


def find_repairs(gray, fixed, strength):
    """Small spots where the fine detail of the scan and the restored picture disagree (what the model painted over).
    Broad changes (contrast, color, fading) are ignored."""
    o, r = gray.astype(np.float32), fixed.astype(np.float32)
    o = (o - o.mean()) * (r.std() / max(o.std(), 1e-6)) + r.mean()
    s = max(2.0, max(gray.shape) / 400.0) * 4.0
    fo = cv2.GaussianBlur(o, (0, 0), 0.8) - cv2.GaussianBlur(o, (0, 0), s)
    fr = cv2.GaussianBlur(r, (0, 0), 0.8) - cv2.GaussianBlur(r, (0, 0), s)
    d = np.abs(fo - fr)
    thr = max(_threshold(strength, float(np.median(d)) * 1.4826), 3.0 * float(np.median(d)) * 1.4826)
    hit = cv2.morphologyEx((d > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
    keep = (st[:, 4] >= max(4, max(gray.shape) // 600)).astype(np.uint8)
    keep[0] = 0
    return keep[lab], int(keep.sum())


class LCDamageMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The scan of the old photo."}),
                "strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "How faint a mark still counts. Raise it for faint scratches, lower it if "
                                                  "skin texture or film grain gets marked."}),
                "marks": (MARKS, {"default": "light and dark",
                                  "tooltip": "Scratches on a print are usually light; on a negative they print dark."}),
                "max_width": ("INT", {"default": 6, "min": 1, "max": 64,
                                      "tooltip": "Widest scratch to find, in pixels of the scan. Anything wider is left "
                                                 "alone (it is probably part of the picture)."}),
                "min_line_length": ("INT", {"default": 40, "min": 4, "max": 2048,
                                            "tooltip": "A thin mark at least this long counts as a scratch."}),
                "max_speck_area": ("INT", {"default": 60, "min": 1, "max": 10000,
                                           "tooltip": "A blob up to this many pixels counts as dust."}),
                "torn_edges": ("BOOLEAN", {"default": True,
                                           "tooltip": "Also mark bare white paper touching the border (torn or missing "
                                                      "corners)."}),
                "grow": ("INT", {"default": 2, "min": 0, "max": 64, "tooltip": "Widen every mark by this many pixels."}),
            },
            "optional": {
                "restored": ("IMAGE", {"tooltip": "Optional: the edit model's result. Adds the small spots it painted "
                                                  "over to the mask."}),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("mask", "cleaned", "preview", "info")
    FUNCTION = "run"
    CATEGORY = "LC MaskMaker/mask"
    DESCRIPTION = ("Finds scratches, cracks, dust and torn corners on an old photo scan. Use the mask to keep damaged spots "
                   "out of LC Keep Original Light. cleaned = the scan with every mark filled in from around it: feed that to the edit "
                   "model, or it may keep dark scratches as part of the picture. The preview paints the marks red.")

    def run(self, image, strength, marks, max_width, min_line_length, max_speck_area, torn_edges, grow, restored=None):
        masks, cleaned, previews, infos = [], [], [], []
        for i in range(image.shape[0]):
            g = _gray_u8(image[i])
            mask, c = find_marks(g, strength, marks, max_width, min_line_length, max_speck_area, torn_edges)
            extra = 0
            if restored is not None:
                r = restored[min(i, restored.shape[0] - 1)]
                rg = _gray_u8(r)
                if rg.shape != g.shape:
                    rg = cv2.resize(rg, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
                rep, extra = find_repairs(g, rg, strength)
                mask = np.maximum(mask, rep)
            if grow > 0:
                mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
            pct = 100.0 * float(mask.mean())
            infos.append(f"{c['lines']} scratches, {c['specks']} specks, {c['torn']} torn edges"
                         + (f", {extra} repaired spots" if restored is not None else "") + f": {pct:.2f}% of the photo")
            m = torch.from_numpy(mask.astype(np.float32))
            masks.append(m)
            base = image[i][..., :3].cpu().float()
            rgb = (base.numpy() * 255.0).round().astype(np.uint8)
            fill = cv2.inpaint(rgb, mask.astype(np.uint8), 5, cv2.INPAINT_TELEA) if mask.any() else rgb
            cleaned.append(torch.from_numpy(fill.astype(np.float32) / 255.0))
            red = torch.tensor([1.0, 0.0, 0.0])
            previews.append(base * (1 - m[..., None]) + red * m[..., None])
        info = "\n".join(infos)
        print(f"[LC Damage Mask] {info}")
        return (torch.stack(masks), torch.stack(cleaned), torch.stack(previews), info)


NODE_CLASS_MAPPINGS = {"LCDamageMask": LCDamageMask}
NODE_DISPLAY_NAME_MAPPINGS = {"LCDamageMask": "LC Damage Mask 🩹"}
