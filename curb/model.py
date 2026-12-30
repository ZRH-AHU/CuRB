"""Predictor, losses and optimisation. CuRB changes neither the architecture nor the host recipe."""
import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tiny(nn.Sequential):
    """Small convolutional predictor for the smoke test."""

    def __init__(self, n_out):
        super().__init__(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                         nn.Conv2d(32, n_out, 1))


class Predictor(nn.Module):
    """Wraps any dense predictor. Normalised images in, logits at the input resolution out."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        if hasattr(out, "logits"):
            out = out.logits
        elif isinstance(out, dict):
            out = out["out"]
        elif isinstance(out, (list, tuple)):
            out = out[0]
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(cfg):
    """model.name is "segformer", "tiny", or "package.module:function" for any other host predictor.
    model.init is the source checkpoint theta_0."""
    m = cfg.model
    n_out = 1 if cfg.task == "binary" else cfg.num_classes
    if m.name == "segformer":
        from transformers import SegformerForSemanticSegmentation
        net = SegformerForSemanticSegmentation.from_pretrained(m.pretrained, num_labels=n_out,
                                                               ignore_mismatched_sizes=True)
    elif m.name == "tiny":
        net = Tiny(n_out)
    else:
        module, fn = m.name.split(":")
        net = getattr(importlib.import_module(module), fn)(**m.get("kwargs", {}))
    model = Predictor(net)
    if m.get("init"):
        state = torch.load(m.init, map_location="cpu")
        state = state.get("state_dict", state.get("model", state))
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        (model if any(k.startswith("net.") for k in state) else model.net).load_state_dict(state)
    return model


def pixel_loss(logits, y, ignore):
    """Per-pixel segmentation loss and the valid-pixel mask. One output channel means a binary task."""
    valid = y != ignore
    if logits.shape[1] == 1:
        loss = F.binary_cross_entropy_with_logits(logits[:, 0], (y == 1).float(), reduction="none") * valid
    else:
        loss = F.cross_entropy(logits, y, ignore_index=ignore, reduction="none")
    return loss, valid


def seg_loss(logits, y, ignore):
    """L_seg, normalised over the valid pixels."""
    loss, valid = pixel_loss(logits, y, ignore)
    return loss.sum() / valid.sum().clamp(min=1)


def image_loss(logits, y, ignore):
    """Mean loss of each image over its valid pixels."""
    loss, valid = pixel_loss(logits, y, ignore)
    return loss.flatten(1).sum(1) / valid.flatten(1).sum(1).clamp(min=1)


def log_probs(logits):
    """Log class-probability maps."""
    if logits.shape[1] == 1:
        return torch.cat([F.logsigmoid(-logits), F.logsigmoid(logits)], 1)
    return F.log_softmax(logits, 1)


def boundary_band(y, radius, ignore):
    """B_y(p): 1 within `radius` pixels of a boundary between two valid classes. y is (B, H, W)."""
    valid = (y != ignore).unsqueeze(1)
    v = y.float().unsqueeze(1)
    inf = torch.full_like(v, float("inf"))
    high = F.max_pool2d(torch.where(valid, v, -inf), 3, 1, 1)   # largest valid class in the 3 x 3 window
    low = -F.max_pool2d(torch.where(valid, -v, -inf), 3, 1, 1)  # smallest valid class in the window
    edge = (valid & (high > low)).float()
    if radius > 0:
        edge = F.max_pool2d(edge, 2 * radius + 1, 1, radius)
    return edge.squeeze(1)


def build_optimizer(model, c, lr_scale=1.0):
    """Host optimizer. optim.lr_mult maps a fragment of a parameter name to a learning-rate multiplier.
    optim.no_decay_1d removes weight decay from biases and normalisation weights."""
    mult, groups = c.get("lr_mult") or {}, {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            lr = c.lr * lr_scale * next((v for k, v in mult.items() if k in name), 1.0)
            decay = 0.0 if c.get("no_decay_1d") and p.ndim <= 1 else c.weight_decay
            groups.setdefault((lr, decay), []).append(p)
    groups = [{"params": p, "lr": lr, "weight_decay": decay} for (lr, decay), p in groups.items()]
    if c.name == "sgd":
        return torch.optim.SGD(groups, lr=c.lr * lr_scale, momentum=0.9)
    return torch.optim.AdamW(groups, lr=c.lr * lr_scale)


def poly_schedule(opt, steps, c):
    """Polynomial decay with linear warm-up, set for the given training length."""
    def factor(t):
        warm = min(1.0, (t + 1) / c.warmup) if c.warmup else 1.0
        return warm * (1 - t / steps) ** c.power
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)
