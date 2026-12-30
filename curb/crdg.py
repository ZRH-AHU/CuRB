"""Matched-control probes, cRDG, the diagnostic band and curation (Secs. 3.2 to 3.5, Alg. 1)."""
import json
import math
import os
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .data import Batches, EvalSet, Plan, loader, split_ids
from .model import build_optimizer, image_loss, seg_loss
from .utils import key, load_json, save_json, set_seed


def run_probe(model, theta0, batches, cfg, device):
    """U(theta_0, S; K): K optimizer steps from the common start theta_0 on the stream S (Eq. 2).
    Probes optimise the supervised terms of Eq. 5 at probe.lr_scale times the base learning rate."""
    model.load_state_dict(theta0)
    model.train()
    set_seed(cfg.probe.seed)
    opt = build_optimizer(model, cfg.optim, cfg.probe.lr_scale)  # CHECK: constant learning rate over the K steps
    ignore = cfg.ignore_index
    for clean, slot, y, _ in loader(batches, cfg.workers):
        y = y.to(device)
        logits = model(torch.cat([clean, slot]).to(device))
        n = len(y)
        loss = seg_loss(logits[:n], y, ignore) + cfg.train.lambda_s * seg_loss(logits[n:], y, ignore)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def heldout_losses(model, source, entries, cfg, device):
    """Per-image loss on held-out images. entries = [(image path, source id)]."""
    model.eval()
    data = EvalSet(source, entries, cfg.probe.eval_size)
    out = [image_loss(model(x.to(device)), y.to(device), cfg.ignore_index).double().cpu()
           for x, y in loader(data, cfg.workers, cfg.probe.eval_batch)]
    return torch.cat(out).numpy() if out else np.array([])


def score_direction(cfg, source, pool, model, theta0, train_ids, held_ids, device, cache, calibrate):
    """One split direction. Probes update on train_ids and are scored on held_ids (Eq. 3).
    Returns G_g and H_g of every region, and the tolerance epsilon when calibrate is set.
    Results are cached after every probe, so an interrupted run resumes."""
    steps = max(1, round(cfg.train.steps * cfg.probe.horizon))  # K
    seed = cfg.probe.seed

    def stream(mode, region=None, photo_seed=seed):
        plan = Plan(len(train_ids), cfg.train.batch_size, cfg.train.scale, pool.n_draws, seed, photo_seed)
        return Batches(source, pool, train_ids, plan, steps, cfg.train.crop, mode, region, cfg.ignore_index)

    if cfg.probe.get("eval_subset"):
        held_ids = held_ids[: cfg.probe.eval_subset]
    if len(held_ids) < 2:
        raise ValueError("held-out scoring needs at least two images")
    held = set(held_ids)
    clean = [(source.img[i], i) for i in held_ids]
    # invalid held-out twins are dropped from both branches
    twins, listed = {}, {}
    for g in pool.regions:
        valid = pool.valid(g)
        listed[key(g)] = zlib.crc32(json.dumps(valid).encode())
        twins[key(g)] = [(pool.path(g, i, j), i) for i, j in valid if i in held]

    def mean(entries):
        if not entries:
            return None
        value = float(heldout_losses(model, source, entries, cfg, device).mean())
        if not math.isfinite(value):
            raise FloatingPointError("non-finite held-out loss, the probe diverged")
        return value

    # a cache is reused only for the same split, weights of theta_0, probe settings and candidates
    weights = 0
    for v in theta0.values():
        weights = zlib.crc32(v.cpu().numpy().tobytes(), weights)
    meta = json.loads(json.dumps({
        "steps": steps, "probe": cfg.probe, "optim": cfg.optim, "model": cfg.model, "theta0": weights,
        "task": [cfg.task, cfg.get("num_classes"), cfg.ignore_index],
        "batch": [cfg.train.batch_size, cfg.train.crop, cfg.train.scale, cfg.train.lambda_s],
        "ids": zlib.crc32(" ".join(train_ids + ["|"] + held_ids).encode()),
        "pool": [pool.root, pool.n_draws, listed]}))
    res = load_json(cache) if os.path.exists(cache) else {"meta": meta, "G": {}, "H": {}}
    if res.get("meta") != meta:
        raise ValueError(f"{cache} was written with other settings. Use a new output directory.")
    if "ctrl" not in res:  # the region-independent control, run once per direction
        run_probe(model, theta0, stream("control"), cfg, device)
        lc = heldout_losses(model, source, clean, cfg, device)
        if not np.isfinite(lc).all():
            raise FloatingPointError("non-finite held-out loss, the probe diverged")
        res["ctrl"] = {"clean": float(lc.mean()), "deg": {k: mean(e) for k, e in twins.items()}}
        if calibrate:
            # epsilon: one standard error of the per-image clean-loss difference between two
            # degradation-free probes that differ in their slot-augmentation draws
            run_probe(model, theta0, stream("control", photo_seed=seed + 1), cfg, device)
            d = lc - heldout_losses(model, source, clean, cfg, device)
            res["eps"] = float(d.std(ddof=1) / math.sqrt(len(d)))
            if not math.isfinite(res["eps"]):
                raise FloatingPointError("non-finite tolerance, the probe diverged")
        save_json(res, cache)
    for g in pool.regions:
        k = key(g)
        if k in res["G"]:
            continue
        run_probe(model, theta0, stream("treatment", g), cfg, device)
        deg = mean(twins[k])
        res["G"][k] = None if deg is None else res["ctrl"]["deg"][k] - deg   # degraded gain
        res["H"][k] = max(0.0, mean(clean) - res["ctrl"]["clean"])           # clean harm
        save_json(res, cache)
        gain = "none (no valid held-out twin)" if deg is None else f"{res['G'][k]:+.4f}"
        print(f"  {k:<16} G={gain}  H={res['H'][k]:.4f}", flush=True)
    return res


def crdg_scores(cfg, source, pool, model, device, out):
    """cRDG and feasibility of every region (Eq. 4). model holds theta_0.
    A region without valid held-out twins in either direction has no score and is not feasible."""
    theta0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    half_a, half_b = split_ids(source.ids, cfg.probe.split_seed)
    print("direction A->B", flush=True)
    ab = score_direction(cfg, source, pool, model, theta0, half_a, half_b, device,
                         os.path.join(out, "probe_A2B.json"), calibrate=True)  # CHECK: epsilon from A->B only
    print("direction B->A", flush=True)
    ba = score_direction(cfg, source, pool, model, theta0, half_b, half_a, device,
                         os.path.join(out, "probe_B2A.json"), calibrate=False)
    eps = ab["eps"]
    scores = {}
    for g in pool.regions:
        k = key(g)
        scored = ab["G"][k] is not None and ba["G"][k] is not None
        scores[k] = {"G_AB": ab["G"][k], "G_BA": ba["G"][k], "H_AB": ab["H"][k], "H_BA": ba["H"][k],
                     "crdg": 0.5 * (ab["G"][k] + ba["G"][k]) if scored else None,
                     "feasible": bool(scored and max(ab["H"][k], ba["H"][k]) <= eps)}
    model.load_state_dict(theta0)
    return scores, eps


def bands(scores, pool, kappa=0.5):
    """Correctable band B_d (Eq. 6) and cRDG-weighted severity centroid of every family.
    Both are diagnostics and are not used for selection."""
    out = {}
    for d in pool.families:
        c = {s: scores[key((d, s))]["crdg"] for s in range(1, pool.n_sev + 1)
             if scores[key((d, s))]["feasible"] and scores[key((d, s))]["crdg"] > 0}
        if not c:
            out[d] = {"band": [], "centroid": None}
            continue
        centre = lambda s: (2 * s - 1) / (2 * pool.n_sev)  # normalised bin centre
        out[d] = {"band": [s for s in c if c[s] >= kappa * max(c.values())],
                  "centroid": sum(centre(s) * v for s, v in c.items()) / sum(c.values())}
    return out


def k_center(feats, k):
    """Greedy k-center (farthest-first) in feature space. Returns the indices of the k picks."""
    x = F.normalize(torch.as_tensor(np.asarray(feats), dtype=torch.float32), dim=1)
    to = lambda p: (x - x[p]).norm(dim=1)
    picks = [int((x - x.mean(0)).norm(dim=1).argmin())]  # start from the most central candidate
    dist = to(picks[-1])
    while len(picks) < k:
        dist[picks[-1]] = -1.0
        picks.append(int(dist.argmax()))
        dist = torch.minimum(dist, to(picks[-1]))
    return picks


def select(scores, pool, b_sel):
    """Rank feasible positive-score regions by cRDG and fill B_sel in descending order.
    Each region is exhausted before the next. A partial final region uses k-center sampling.
    Unfilled slots revert to clean data."""
    order = sorted((g for g in pool.regions if scores[key(g)]["feasible"] and scores[key(g)]["crdg"] > 0),
                   key=lambda g: -scores[key(g)]["crdg"])
    chosen = []
    for g in order:
        need = b_sel - len(chosen)
        if need <= 0:
            break
        cand = pool.valid(g)
        if len(cand) > need:
            cand = [cand[k] for k in k_center(pool.feats(g), need)]
        chosen += [{"id": i, "family": g[0], "sev": g[1], "draw": j} for i, j in cand]
    return {"b_sel": b_sel, "ranking": [key(g) for g in order], "synthetic": chosen,
            "clean_slots": b_sel - len(chosen)}
