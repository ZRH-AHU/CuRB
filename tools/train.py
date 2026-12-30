"""Step (iv): restart from theta_0 and train on clean data and the selected twins, then evaluate.

python tools/train.py --config configs/cityscapes_segformer.yaml --manifest runs/curate/manifest.json --out runs/curb
python tools/train.py --config ... --manifest none --out runs/clean      # clean data in every synthetic slot
python tools/train.py --config ... --eval runs/curb/last.pth             # evaluation only
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from curb.model import build_model
from curb.train import evaluate, train
from curb.utils import load_cfg, load_json, save_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--manifest", default="none")
    p.add_argument("--out", default="runs/curb")
    p.add_argument("--eval", default=None, help="checkpoint to evaluate without training")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = load_cfg(a.config)
    if a.eval:
        cfg.model["init"] = a.eval
        model = build_model(cfg).to(a.device)
    else:
        model = train(cfg, None if a.manifest == "none" else load_json(a.manifest), a.out, a.device)
    results = evaluate(model, cfg, a.device)
    for name, value in results.items():
        print(f"{name:<20} {value:.2f}")
    if not a.eval:
        save_json(results, os.path.join(a.out, "results.json"))
