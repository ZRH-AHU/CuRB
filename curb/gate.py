"""Validity gate (Sec. 3.1, App. B).

The gate measures frozen DINOv2 ViT-B/14 feature correspondence and boundary displacement in pixels
within a band around ground-truth boundaries. It also gives the consistency map M of Eq. 5 and the
image-level features used by k-center sampling."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import to_tensor
from .model import boundary_band


class Features:
    """Frozen feature extractor. "toy" is a CPU stand-in used only by the smoke test."""

    def __init__(self, name, size, device):
        self.size, self.device = tuple(size), device
        if name == "toy":
            self.net, self.patch = None, 14
            self.w = torch.randn(16, 3, 3, 3, generator=torch.Generator().manual_seed(0)).to(device)
        else:
            self.net = torch.hub.load("facebookresearch/dinov2", name).to(device).eval()
            self.patch = self.net.patch_size
        if self.size[0] % self.patch or self.size[1] % self.patch:
            raise ValueError("gate.size must be a multiple of the patch size")

    def tensor(self, img):
        return to_tensor(img.resize(self.size, Image.BILINEAR)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def __call__(self, x):
        """x is a PIL image or a normalised tensor (1, 3, H, W).
        Returns patch features (D, h, w) and one image-level feature (D,)."""
        if not torch.is_tensor(x):
            x = self.tensor(x)
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        if self.net is None:
            f = F.avg_pool2d(F.conv2d(x, self.w, padding=1), self.patch)[0]
            return f, f.mean((1, 2))
        out = self.net.forward_features(x)
        return out["x_norm_patchtokens"][0].T.reshape(-1, h, w), out["x_norm_clstoken"][0]


def match(fc, fd, radius, center=False, cell=(1.0, 1.0), valid=None):
    """Local correspondence p -> q_p. Each clean patch is matched to the most similar degraded patch
    inside a (2r+1) x (2r+1) window. Patches outside the image are never matched.

    Returns the matching score at q_p, the plain cosine similarity at q_p, and |q_p - p| in pixels.
    cell is the (width, height) of one patch in pixels. valid marks the degraded patches that can be matched."""
    h, w = fc.shape[1:]
    if valid is None:
        valid = torch.ones(h, w, dtype=torch.bool, device=fc.device)
    plain_c, plain_d = F.normalize(fc, dim=0), F.normalize(fd, dim=0)
    if center:  # remove the image-wide feature mean, so a uniform appearance change is not counted as drift
        fc = fc - fc.mean((1, 2), keepdim=True)
        fd = fd - (fd * valid).sum((1, 2), keepdim=True) / valid.sum().clamp(min=1)
    fc, fd = F.normalize(fc, dim=0), F.normalize(fd, dim=0)
    r = radius
    pad = lambda t: F.pad(t, (r, r, r, r))
    fd, plain_d, inside = pad(fd), pad(plain_d), pad(valid[None].float())[0] > 0
    score = torch.full((h, w), -float("inf"), device=fc.device)
    cos, disp = torch.zeros_like(score), torch.zeros_like(score)
    offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    for dy, dx in sorted(offsets, key=lambda o: o[0] ** 2 + o[1] ** 2):  # nearest first, so ties keep q_p = p
        ys, xs = slice(r + dy, r + dy + h), slice(r + dx, r + dx + w)
        s = (fc * fd[:, ys, xs]).sum(0).masked_fill(~inside[ys, xs], -float("inf"))
        better = s > score
        score = torch.where(better, s, score)
        cos = torch.where(better, (plain_c * plain_d[:, ys, xs]).sum(0), cos)
        disp = torch.where(better, torch.full_like(disp, math.hypot(dx * cell[0], dy * cell[1])), disp)
    return score, cos, disp


def patch_masks(label, feat, band, ignore, binary):
    """Patch-level masks at the gate resolution: the boundary band, plus object and background for saliency."""
    y = torch.from_numpy(np.asarray(label.resize(feat.size, Image.NEAREST), np.int64))[None].to(feat.device)
    masks = {"band": F.max_pool2d(boundary_band(y, band, ignore)[None], feat.patch)[0, 0] > 0}
    if binary:
        fg = F.avg_pool2d((y == 1).float()[None], feat.patch)[0, 0]
        masks["fg"] = fg > 0.5 if (fg > 0.5).any() else fg > 0  # a small object is still checked
        masks["bg"] = fg < 0.5
    return masks


def gate_stats(fc, fd, masks, c, cell, valid=None):
    """Gate statistics of a candidate and its consistency map M in [0, 1].
    CHECK: the two statistics below follow the description in App. B. Compare the acceptance rates with Tab. S1.

    corr  feature-correspondence error in the boundary band (1 - matching score)
    disp  boundary displacement in source pixels (cell = source pixels per patch along x and y)
    For saliency, corr_fg and corr_bg check that the object is neither deleted nor invented.
    M is the plain cosine similarity at the matched location, mapped linearly to [0, 1] (Eq. 5)."""
    score, cos, disp = match(fc, fd, c.radius, c.center, cell, valid)
    mean = lambda v, m: float(v[m].mean()) if m.any() else 0.0
    stats = {"corr": mean(1 - score, masks["band"]), "disp": mean(disp, masks["band"])}
    for k in ("fg", "bg"):
        if k in masks:
            stats["corr_" + k] = mean(1 - score, masks[k])
    return stats, (cos.clamp(-1, 1) + 1) / 2


def is_valid(stats, thresholds):
    return all(stats[k] <= thresholds[k] for k in stats)


def calibrate(feat, source, c, ignore, binary, seed=0):
    """Thresholds are the 99th percentile of each statistic on clean source pairs under geometric
    re-augmentation, after compensating for the known transform."""
    rng = np.random.default_rng([seed, 4])  # its own stream, unrelated to the A|B split
    rows = []
    for k in rng.permutation(len(source.ids))[: c.n_calib]:
        i = source.ids[k]
        img = source.image(i)
        x = feat.tensor(img)
        s, tx, ty = rng.uniform(0.9, 1.1), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)
        theta = torch.tensor([[s, 0, tx], [0, s, ty]], dtype=torch.float32, device=x.device)
        inverse = torch.tensor([[1 / s, 0, -tx / s], [0, 1 / s, -ty / s]], dtype=torch.float32, device=x.device)

        def warp(t, th, padding):
            grid = F.affine_grid(th[None], list(t.shape), align_corners=False)
            return F.grid_sample(t, grid, padding_mode=padding, align_corners=False)

        fc, _ = feat(x)
        fa, _ = feat(warp(x, theta, "border"))
        fb = warp(fa[None], inverse, "zeros")[0]  # features of the re-augmented image, mapped back
        inside = warp(torch.ones_like(fa[:1])[None], inverse, "zeros")[0, 0] > 0.99
        masks = {n: m & inside for n, m in patch_masks(source.label(i), feat, c.band, ignore, binary).items()}
        cell = (img.size[0] / fc.shape[-1], img.size[1] / fc.shape[-2])
        rows.append(gate_stats(fc, fb, masks, c, cell, inside)[0])
    return {n: float(np.percentile([r[n] for r in rows], c.percentile)) for n in rows[0]}
