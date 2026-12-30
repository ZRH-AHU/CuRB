"""Steps (ii) and (iii): matched probes, cRDG, the clean-harm screen and rank-order selection.

python tools/curate.py --config configs/cityscapes_segformer.yaml --out runs/curate
Writes scores.json (cRDG, feasibility, diagnostic bands) and manifest.json (the selected set S*).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from curb.crdg import bands, crdg_scores, select
from curb.data import Pool, Source
from curb.model import build_model
from curb.utils import load_cfg, save_json, set_seed

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = load_cfg(a.config)
    set_seed(cfg.seed)
    os.makedirs(a.out, exist_ok=True)
    source, pool = Source(cfg.source, cfg.task == "binary"), Pool(cfg.pool)
    model = build_model(cfg).to(a.device)  # theta_0
    scores, eps = crdg_scores(cfg, source, pool, model, a.device, a.out)
    diagnostics = bands(scores, pool, cfg.probe.kappa)
    manifest = select(scores, pool, cfg.train.b_sel)
    save_json({"epsilon": eps, "regions": scores, "bands": diagnostics}, os.path.join(a.out, "scores.json"))
    save_json(manifest, os.path.join(a.out, "manifest.json"))
    print(f"epsilon = {eps:.4f}")
    for d, v in diagnostics.items():
        print(f"{d:<12} band {v['band']}  centroid {v['centroid']}")
    counts = {}
    for e in manifest["synthetic"]:
        counts[f"{e['family']}/s{e['sev']}"] = counts.get(f"{e['family']}/s{e['sev']}", 0) + 1
    print("selected:", counts, "clean slots:", manifest["clean_slots"])
