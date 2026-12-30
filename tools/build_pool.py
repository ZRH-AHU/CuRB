"""Step (i): generate the degraded twins, apply the validity gate and index the candidate pool.

python tools/build_pool.py --config configs/cityscapes_segformer.yaml
python tools/build_pool.py --config ... --shard 0/4          # one of four parallel jobs
python tools/build_pool.py --config ... --generator none     # gate twins that already exist under pool.root
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from curb.pool import build_pool
from curb.utils import load_cfg

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--generator", default="sd21", choices=["sd21", "none"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    build_pool(load_cfg(a.config), a.device, a.generator, tuple(int(v) for v in a.shard.split("/")))
