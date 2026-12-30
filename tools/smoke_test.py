"""End-to-end check on toy data (CPU, about a minute).

It checks that the pipeline runs and that the code follows its definitions.
It uses a toy predictor and toy features, so its numbers say nothing about real performance.

python tools/smoke_test.py
"""
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from curb.crdg import bands, crdg_scores, heldout_losses, k_center, run_probe, select
from curb.data import Batches, Plan, Pool, Source, split_ids
from curb.gate import match
from curb.model import Predictor, Tiny, boundary_band, build_model, log_probs, seg_loss
from curb.pool import build_pool
from curb.train import build_slots, evaluate, objective, train
from curb.utils import key, load_json, to_cfg

FAMILIES, N_SEV, N_DRAWS = ["dark", "fog"], 3, 2
EMPTY = "blank"  # a family without any twin, so its regions are empty


def toy_data(root, n=24, size=(168, 112), seed=0):
    """Scenes with two object classes, appearance-only twins, and some twins with structural drift.
    Every twin of scene 5 drifts, so this scene has no valid twin at all."""
    rng = np.random.default_rng(seed)
    w, h = size
    for sub in ("img", "lab"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    yy, xx = np.mgrid[:h, :w]
    drifted = []
    for k in range(n):
        i = f"scene{k:03d}"
        img = 90 + 40 * np.sin(xx / 9.0 + rng.uniform(0, 6))[..., None] * np.ones(3) + rng.normal(0, 6, (h, w, 3))
        lab = np.zeros((h, w), np.uint8)
        for cls, colour in ((1, (200, 60, 50)), (2, (50, 90, 210))):
            cx, cy, r = rng.integers(25, w - 25), rng.integers(25, h - 25), rng.integers(12, 22)
            m = (abs(xx - cx) < r) & (abs(yy - cy) < r) if cls == 1 else (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
            img[m] = np.array(colour) + rng.normal(0, 6, (int(m.sum()), 3))
            lab[m] = cls
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(root, "img", i + ".png"))
        Image.fromarray(lab).save(os.path.join(root, "lab", i + ".png"))
        for fam in FAMILIES:
            for s in range(1, N_SEV + 1):
                os.makedirs(os.path.join(root, "pool", fam, f"s{s}"), exist_ok=True)
                for j in range(N_DRAWS):
                    a = 0.2 * s
                    twin = img * (1 - a) + (255 * a if fam == "fog" else 0) + rng.normal(0, 2, img.shape)
                    if k == 5 or (k % 6 == 0 and fam == "fog" and s == N_SEV and j == 1):
                        twin = np.roll(twin, 28, axis=1)  # the structure moves, the label does not
                        drifted.append((fam, s, i, j))
                    Image.fromarray(np.clip(twin, 0, 255).astype(np.uint8)).save(
                        os.path.join(root, "pool", fam, f"s{s}", f"{i}_z{j}.png"))
    return drifted


def raises(error, fn):
    try:
        fn()
    except error:
        return True
    return False


def unit_checks(root):
    # matching never leaves the image, reports the plain cosine, and measures displacement per axis
    _, cos, disp = match(torch.ones(1, 1, 1), -torch.ones(1, 1, 1), 1)
    assert float(cos) == -1.0 and float(disp) == 0.0
    f = torch.randn(8, 3, 4, generator=torch.Generator().manual_seed(0))
    assert float(match(f, torch.roll(f, 1, 2), 1, cell=(3.0, 5.0))[2][1, 1]) == 3.0
    assert float(match(f, torch.roll(f, 1, 1), 1, cell=(3.0, 5.0))[2][1, 1]) == 5.0
    # boundaries between valid classes survive next to ignored pixels, and ignored pixels make no boundary
    assert boundary_band(torch.tensor([[[0, 1], [255, 255]]]), 0, 255).tolist() == [[[1.0, 1.0], [0.0, 0.0]]]
    assert boundary_band(torch.tensor([[[-1, 0, 0]]]), 0, -1).sum() == 0
    # saliency masks stored as 0/255 or as 0/1 give the same {0, 1} label
    mask = np.zeros((8, 8), np.uint8)
    mask[2:5, 2:6] = 1
    for sub, scale in (("m255", 255), ("m1", 1)):
        os.makedirs(os.path.join(root, sub))
        Image.fromarray(mask * scale).save(os.path.join(root, sub, "a.png"))
        src = Source(to_cfg(dict(images=f"{root}/{sub}/*.png", labels=f"{root}/{sub}/*.png",
                                 image_suffix=".png", label_suffix=".png")), binary=True)
        assert np.array_equal(np.asarray(src.label("a")), mask)
    print("[ok] matching, boundaries, label encodings")


def main():
    torch.set_num_threads(2)
    root = tempfile.mkdtemp(prefix="curb_smoke_")
    unit_checks(root)
    drifted = toy_data(root)
    data = dict(images=f"{root}/img/*.png", labels=f"{root}/lab/*.png", image_suffix=".png", label_suffix=".png")
    cfg = to_cfg(dict(
        task="semseg", num_classes=3, ignore_index=255, seed=0, workers=0, source=data,
        pool=dict(root=f"{root}/pool", families=FAMILIES + [EMPTY], n_sev=N_SEV, n_draws=N_DRAWS, n_z=4),
        gate=dict(features="toy", size=[168, 112], radius=2, band=4, percentile=99, n_calib=24, center=True),
        model=dict(name="tiny", init=None),
        optim=dict(name="adamw", lr=0.01, weight_decay=0.0, power=1.0, warmup=0),
        train=dict(steps=80, batch_size=4, crop=[112, 84], scale=[0.8, 1.2], b_sel=60, lambda_s=1.0,
                   lambda_c=0.5, lambda_b=1.0, band=2, log_every=40, save_every=80),
        probe=dict(horizon=0.1, lr_scale=0.25, seed=0, split_seed=0, eval_size=None, eval_batch=8,
                   eval_subset=None, kappa=0.5),
        eval=dict(size=None, sets=dict(source=data))))
    device = "cpu"

    # (i) gate and index the pool. Twins with structural drift are rejected, appearance-only twins pass.
    build_pool(cfg, device, generator="none")
    source, pool = Source(cfg.source), Pool(cfg.pool)
    assert all((i, j) not in pool.valid((fam, s)) for fam, s, i, j in drifted), "a drifted twin passed the gate"
    n_valid = sum(len(pool.valid(g)) for g in pool.regions)
    n_files = len(source.ids) * len(FAMILIES) * N_SEV * N_DRAWS
    assert n_valid >= 0.9 * (n_files - len(drifted)), f"gate accepted only {n_valid}/{n_files}"
    assert all(len(pool.valid(g)) == len(pool.feats(g)) for g in pool.regions)
    assert pool.valid((EMPTY, 1)) == [] and not any(i == "scene005" for g in pool.regions for i, _ in pool.valid(g))
    print(f"[ok] gate: {n_valid}/{n_files} accepted, {len(drifted)} drifted twins rejected, empty regions handled")

    # theta_0: a short clean-only run of the toy predictor
    train(cfg, None, f"{root}/theta0", device)
    cfg.model["init"] = f"{root}/theta0/last.pth"
    model = build_model(cfg).to(device)
    theta0 = {k: v.clone() for k, v in model.state_dict().items()}

    # (ii) matched probes: treatment and control share source IDs, views, labels and data order
    half_a, half_b = split_ids(source.ids, cfg.probe.split_seed)
    assert abs(len(half_a) - len(half_b)) <= 1 and not set(half_a) & set(half_b)
    steps = round(cfg.train.steps * cfg.probe.horizon)
    plan = Plan(len(half_a), cfg.train.batch_size, cfg.train.scale, N_DRAWS, cfg.probe.seed, cfg.probe.seed)
    stream = lambda mode, g=None: Batches(source, pool, half_a, plan, steps, cfg.train.crop, mode, g)
    control, treatment = stream("control"), stream("treatment", ("dark", 2))
    for t in range(steps):
        (c0, s0, y0, _), (c1, s1, y1, _) = control[t], treatment[t]
        assert torch.equal(c0, c1) and torch.equal(y0, y1) and not torch.equal(s0, s1)
    # two probes on the same stream end at the same weights, so a probe pair differs only through its slot
    clean = [(source.img[i], i) for i in half_b]
    first = heldout_losses(run_probe(model, theta0, control, cfg, device), source, clean, cfg, device)
    again = heldout_losses(run_probe(model, theta0, control, cfg, device), source, clean, cfg, device)
    assert np.array_equal(first, again)
    print("[ok] probes: matched views and data order, deterministic")

    # cRDG (Eq. 4) and feasibility, checked against an independent evaluation of Eq. 3 for one region
    out = f"{root}/curate"
    os.makedirs(out)
    model.load_state_dict(theta0)
    scores, eps = crdg_scores(cfg, source, pool, model, device, out)
    g = ("dark", 2)
    held = set(half_b)
    twins = [(pool.path(g, i, j), i) for i, j in pool.valid(g) if i in held]
    deg = run_probe(model, theta0, treatment, cfg, device)
    ld_deg, lc_deg = [heldout_losses(deg, source, e, cfg, device).mean() for e in (twins, clean)]
    ctrl = run_probe(model, theta0, control, cfg, device)
    ld_ctrl, lc_ctrl = [heldout_losses(ctrl, source, e, cfg, device).mean() for e in (twins, clean)]
    assert abs(scores[key(g)]["G_AB"] - (ld_ctrl - ld_deg)) < 1e-9
    assert abs(scores[key(g)]["H_AB"] - max(0.0, lc_deg - lc_ctrl)) < 1e-9
    for name, s in scores.items():
        if name.startswith(EMPTY):  # no valid held-out twin: no score, never selected
            assert s["crdg"] is None and not s["feasible"]
        else:
            assert abs(s["crdg"] - 0.5 * (s["G_AB"] + s["G_BA"])) < 1e-12
            assert s["feasible"] == (max(s["H_AB"], s["H_BA"]) <= eps)
    assert eps > 0 and load_json(f"{out}/probe_A2B.json")["eps"] == eps
    # a cache written for another split or another checkpoint is refused, and one held-out image is too few
    model.load_state_dict(theta0)
    cfg.probe["split_seed"] = 1
    assert raises(ValueError, lambda: crdg_scores(cfg, source, pool, model, device, out))
    cfg.probe["split_seed"] = 0
    model.load_state_dict({k: v + 1 for k, v in theta0.items()})
    assert raises(ValueError, lambda: crdg_scores(cfg, source, pool, model, device, out))
    model.load_state_dict(theta0)
    cfg.probe["eval_subset"] = 1
    assert raises(ValueError, lambda: crdg_scores(cfg, source, pool, model, device, f"{out}/too_small"))
    cfg.probe["eval_subset"] = None
    print(f"[ok] cRDG: {len(scores)} regions scored with {2 * (len(scores) + 1)} probes, epsilon = {eps:.4f}")

    # diagnostic band (Eq. 6) and centroid on a hand-made profile
    fake = {key((d, s)): {"crdg": c, "feasible": f} for d, prof in
            (("dark", [(0.1, True), (0.4, True), (0.3, True)]), ("fog", [(0.5, False), (-0.2, True), (0.2, True)]),
             (EMPTY, [(None, False)] * 3))
            for s, (c, f) in enumerate(prof, 1)}
    diag = bands(fake, pool, 0.5)
    assert diag["dark"]["band"] == [2, 3] and diag["fog"]["band"] == [3] and diag[EMPTY]["centroid"] is None
    assert abs(diag["dark"]["centroid"] - (0.1 / 6 + 0.4 * 3 / 6 + 0.3 * 5 / 6) / 0.8) < 1e-12
    assert abs(diag["fog"]["centroid"] - 5 / 6) < 1e-12

    # (iii) selection: rank order, exhaust a region before the next, k-center for the partial region
    first_n = len(pool.valid(("dark", 2)))
    man = select(fake, pool, first_n + 7)
    assert man["ranking"] == ["dark/s2", "dark/s3", "fog/s3", "dark/s1"]  # infeasible and non-positive removed
    picked = [(e["family"], e["sev"]) for e in man["synthetic"]]
    assert picked.count(("dark", 2)) == first_n and picked.count(("dark", 3)) == 7 and man["clean_slots"] == 0
    assert len({(e["id"], e["family"], e["sev"], e["draw"]) for e in man["synthetic"]}) == first_n + 7
    assert select(fake, pool, 10 ** 6)["clean_slots"] == 10 ** 6 - sum(len(pool.valid(g)) for g in
                                                                      [("dark", 1), ("dark", 2), ("dark", 3), ("fog", 3)])
    feats = pool.feats(("dark", 3))
    x = torch.nn.functional.normalize(torch.tensor(feats, dtype=torch.float32), dim=1)
    radius = lambda picks: (x[:, None] - x[picks][None]).norm(dim=2).min(1).values.max().item()  # cover radius
    picks = [k_center(feats, k) for k in (2, 5, 10, len(feats))]
    assert all(len(set(p)) == len(p) for p in picks) and len(picks[-1]) == len(feats)
    assert radius(picks[0]) >= radius(picks[1]) >= radius(picks[2]) >= radius(picks[3]) == 0.0
    print("[ok] bands and selection")

    # training slots: exactly B_sel of them, twins first, clean data on the least covered images
    ids = source.ids
    count = lambda slots: [sum(s[0] == i for s in slots) for i in ids]
    all_clean = build_slots(None, ids, 2 * len(ids), 0)
    assert all(g is None for _, g, _ in all_clean) and set(count(all_clean)) == {2}
    small = build_slots(None, ids, 10, 0)  # fewer clean slots than source images: the images rotate across passes
    assert len(small) == 10
    ds = Batches(source, pool, small, Plan(10, 4, cfg.train.scale, 1, 0), 8, cfg.train.crop, "final")
    with patch.object(source, "image", wraps=source.image) as read:
        for t in range(len(ds)):
            ds[t]
        assert {call.args[0] for call in read.call_args_list} == set(ids)
    slots = build_slots(man, ids, man["b_sel"], 0)
    assert [(i, g[0], g[1], j) for i, g, j in slots if g] == [(e["id"], e["family"], e["sev"], e["draw"])
                                                              for e in man["synthetic"]]
    assert len(slots) == man["b_sel"] and all(g is not None for _, g, _ in slots)
    partial = dict(man, b_sel=man["b_sel"] + 1, clean_slots=1)
    partial_slots = build_slots(partial, ids, partial["b_sel"], 0)
    assert len(partial_slots) == partial["b_sel"] and ("scene005", None, 0) in partial_slots
    assert raises(ValueError, lambda: build_slots(man, ids, man["b_sel"] + 1, 0))
    # a clean slot holds the weak augmentation of the clean view, with full consistency weight
    c1, s1, _, m1 = Batches(source, pool, [("scene005", None, 0)], Plan(1, 1, cfg.train.scale, 1, 0), 1,
                            cfg.train.crop, "final")[0]
    assert not torch.equal(c1, s1) and float(m1.min()) == 1.0

    # Eq. 5: the consistency term vanishes when the slot equals the clean view, and is positive otherwise
    twin_slots = [s for s in slots if s[1]]
    c0, s0, y0, m0 = Batches(source, pool, twin_slots, Plan(len(twin_slots), 4, cfg.train.scale, 1, 0), 1,
                             cfg.train.crop, "final")[0]
    assert 0.0 <= float(m0.min()) and float(m0.max()) <= 1.0 and float(m0.mean()) > 0.5
    model.load_state_dict(theta0)
    model.eval()
    sup = to_cfg(dict(cfg.train, lambda_c=0.0))
    with torch.no_grad():
        same = objective(model, c0, c0, y0, m0, cfg.train, 255) - objective(model, c0, c0, y0, m0, sup, 255)
        diff = objective(model, c0, s0, y0, m0, cfg.train, 255) - objective(model, c0, s0, y0, m0, sup, 255)
    assert abs(float(same)) < 1e-6 and float(diff) > 0

    def gradient(stop):  # kl_stop_grad changes the gradient of the consistency term, not its value
        model.zero_grad()
        loss = objective(model, c0, s0, y0, m0, to_cfg(dict(cfg.train, kl_stop_grad=stop)), 255)
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten() for p in model.parameters()])

    (v1, g1), (v2, g2) = gradient(True), gradient(False)
    assert abs(v1 - v2) < 1e-7 and not torch.allclose(g1, g2)
    # binary tasks (salient object detection) use one output channel
    net = Predictor(Tiny(1))
    yb = (y0 > 0).long()
    assert torch.isfinite(seg_loss(net(c0), yb, 255))
    assert torch.allclose(log_probs(net(c0)).exp().sum(1), torch.ones_like(yb, dtype=torch.float32), atol=1e-5)
    assert torch.isfinite(objective(net, c0, s0, yb, m0, cfg.train, 255))
    print("[ok] training slots and objective")

    # (iv) final training from theta_0 on clean data and the selected twins, then evaluation
    cfg.train["b_sel"] = man["b_sel"]
    final = train(cfg, man, f"{root}/final", device)
    result = evaluate(final, cfg, device)
    assert 0.0 <= result["source"] <= 100.0
    print(f"[ok] final training and evaluation (toy mIoU {result['source']:.1f})")
    print("smoke test passed")


if __name__ == "__main__":
    main()
