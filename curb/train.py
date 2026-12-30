"""Final training with the objective of Eq. 5, and evaluation."""
import heapq
import os

import numpy as np
import torch
import torch.nn.functional as F

from .data import Batches, EvalSet, Plan, Pool, Source, loader
from .model import boundary_band, build_model, build_optimizer, log_probs, poly_schedule, seg_loss
from .utils import set_seed


def objective(model, clean, slot, y, m, c, ignore):
    """Eq. 5: L_seg(f(x), y) + lambda_s L_seg(f(x~), y) + lambda_c sum_p w(p) KL(f(x)_p || f(x~)_p),
    with w(p) = M(p) (1 + lambda_b B_y(p)). Every term is normalised over the valid pixels."""
    n = len(y)
    logits = model(torch.cat([clean, slot]))
    loss = seg_loss(logits[:n], y, ignore) + c.lambda_s * seg_loss(logits[n:], y, ignore)
    if c.lambda_c > 0:
        log_pc, log_ps = log_probs(logits[:n]), log_probs(logits[n:])
        if c.get("kl_stop_grad", True):  # CHECK: the clean prediction is the fixed target of the consistency term
            log_pc = log_pc.detach()
        kl = (log_pc.exp() * (log_pc - log_ps)).sum(1)
        valid = (y != ignore).float()
        w = m * (1 + c.lambda_b * boundary_band(y, c.band, ignore))
        loss = loss + c.lambda_c * (w * kl * valid).sum() / valid.sum().clamp(min=1)
    return loss


def build_slots(manifest, ids, b_sel, seed):
    """Training slots (id, region, draw). The selected twins fill the budget B_sel first.
    Unfilled budget reverts to clean data and goes to the source images with the fewest slots.
    There are exactly B_sel slots, so the clean/degraded composition follows the budget.
    manifest None gives clean data in every slot."""
    slots = [(e["id"], (e["family"], e["sev"]), e["draw"]) for e in (manifest["synthetic"] if manifest else [])]
    if manifest is not None and (manifest["b_sel"] != b_sel or len(slots) > b_sel):
        raise ValueError("the manifest was selected for another budget, run the selection again")
    count = dict.fromkeys(ids, 0)
    for i, _, _ in slots:
        count[i] += 1
    order = np.random.default_rng(seed).permutation(len(ids))
    heap = [(count[ids[k]], rank, ids[k]) for rank, k in enumerate(order)]
    heapq.heapify(heap)
    for _ in range(b_sel - len(slots)):
        n, rank, i = heapq.heappop(heap)
        slots.append((i, None, 0))
        heapq.heappush(heap, (n + 1, rank, i))
    return slots


def train(cfg, manifest, out, device):
    """Restart from the source checkpoint theta_0 and train on clean data and the selected twins."""
    os.makedirs(out, exist_ok=True)
    set_seed(cfg.seed)
    source, pool = Source(cfg.source, cfg.task == "binary"), Pool(cfg.pool)
    slots = build_slots(manifest, source.ids, cfg.train.b_sel, cfg.seed)
    steps = cfg.train.steps
    plan = Plan(len(slots), cfg.train.batch_size, cfg.train.scale, 1, cfg.seed)
    data = Batches(source, pool, slots, plan, steps, cfg.train.crop, "final", ignore=cfg.ignore_index)
    model = build_model(cfg).to(device)
    opt = build_optimizer(model, cfg.optim)
    sched = poly_schedule(opt, steps, cfg.optim)
    model.train()
    for t, (clean, slot, y, m) in enumerate(loader(data, cfg.workers), 1):
        loss = objective(model, clean.to(device), slot.to(device), y.to(device), m.to(device),
                         cfg.train, cfg.ignore_index)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if t % cfg.train.log_every == 0 or t == steps:
            print(f"step {t}/{steps}  loss {loss.item():.4f}", flush=True)
        if t % cfg.train.save_every == 0 or t == steps:
            torch.save(model.state_dict(), os.path.join(out, "last.pth"))
    return model


@torch.no_grad()
def evaluate(model, cfg, device):
    """mIoU for semantic segmentation, MAE for binary tasks, on every set under eval.sets."""
    model.eval()
    binary, ignore = cfg.task == "binary", cfg.ignore_index
    n_cls = 1 if binary else cfg.num_classes
    results = {}
    for name, c in cfg.eval.sets.items():
        source = Source(c, binary)
        data = EvalSet(source, [(source.img[i], i) for i in source.ids], cfg.eval.get("size"), full_label=True)
        conf, errors = torch.zeros(n_cls, n_cls, dtype=torch.long), []
        for x, y in loader(data, cfg.workers, 1):
            y = y.to(device)
            logits = F.interpolate(model(x.to(device)), size=y.shape[-2:], mode="bilinear", align_corners=False)
            valid = y != ignore
            if binary:
                error = ((logits[:, 0].sigmoid() - (y == 1).float()).abs() * valid).sum()
                errors.append(float(error / valid.sum().clamp(min=1)))
            else:
                pair = n_cls * y[valid] + logits.argmax(1)[valid]
                conf += torch.bincount(pair, minlength=n_cls * n_cls).view(n_cls, n_cls).cpu()
        if binary:
            results[name] = float(np.mean(errors))
        else:
            inter, union = conf.diag().double(), (conf.sum(0) + conf.sum(1) - conf.diag()).double()
            results[name] = float((inter[union > 0] / union[union > 0]).mean() * 100)
    return results
