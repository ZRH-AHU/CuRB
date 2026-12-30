"""Candidate pool construction: generation, validity gating and indexing (Sec. 3.1, App. B)."""
import os
import time
import zlib

import numpy as np
from PIL import Image

from .data import Pool, Source
from .gate import Features, calibrate, gate_stats, is_valid, patch_masks
from .utils import key, load_json, save_json


def record_path(pool, i):
    return os.path.join(pool.root, "records", f"{i}.npz")


def build_pool(cfg, device, generator="sd21", shard=(0, 1)):
    """Build the gated candidate pool.

    generator "sd21" generates the twins. A twin that fails the gate is regenerated, up to n_z more draws.
    generator "none" gates twins that already exist under pool.root, for example from another generation host.
    shard = (i, n) processes every n-th source image starting at i, so several GPUs can share the work.

    A file named by gate.thresholds must exist and is reused as is. Without it, shard 0 calibrates
    <pool.root>/gate.json on this source set when the file is missing, and the other shards wait for it."""
    binary = cfg.task == "binary"
    source, pool, g = Source(cfg.source, binary), Pool(cfg.pool), cfg.gate
    path = g.get("thresholds") or os.path.join(pool.root, "gate.json")
    if g.get("thresholds") and not os.path.isfile(path):
        raise FileNotFoundError(f"gate.thresholds points to a missing file: {path}")
    if not os.path.exists(path) and shard[0] != 0:
        print("waiting for shard 0 to write the gate thresholds", flush=True)
        while not os.path.exists(path):
            time.sleep(10)
    feat = Features(g.features, g.size, device)
    if not os.path.exists(path):
        save_json(calibrate(feat, source, g, cfg.ignore_index, binary), path)
    thresholds = load_json(path)
    needed = {"corr", "disp"} | ({"corr_fg", "corr_bg"} if binary else set())
    if needed - set(thresholds):
        raise ValueError(f"{path} has no threshold for {sorted(needed - set(thresholds))}")
    print("gate thresholds:", thresholds, flush=True)

    gen = None
    if generator == "sd21":
        from .generate import SD21Generator
        gen = SD21Generator(cfg.generator, pool.n_sev, device)
    os.makedirs(os.path.join(pool.root, "records"), exist_ok=True)
    for i in source.ids[shard[0]::shard[1]]:
        if os.path.exists(record_path(pool, i)):
            continue
        img = source.image(i)
        fc, clean_feat = feat(img)
        masks = patch_masks(source.label(i), feat, g.band, cfg.ignore_index, binary)
        cell = (img.size[0] / fc.shape[-1], img.size[1] / fc.shape[-2])  # source pixels per patch
        cond = gen.conditions(img) if gen else None
        names, draws, feats = [], [], []
        for region in pool.regions:
            os.makedirs(pool.dir(region), exist_ok=True)
            for j in range(pool.n_draws):
                for attempt in range(1 + cfg.pool.n_z if gen else 1):  # the first draw, then n_z regenerations
                    if gen:
                        seed = zlib.crc32(f"{i}|{region[0]}|{region[1]}|{j}|{attempt}".encode())
                        twin = gen(cond, region[0], region[1], seed)
                    elif os.path.exists(pool.path(region, i, j)):
                        twin = Image.open(pool.path(region, i, j)).convert("RGB")
                    else:
                        break
                    fd, image_feat = feat(twin)
                    stats, m = gate_stats(fc, fd, masks, g, cell)
                    if is_valid(stats, thresholds):
                        if gen:
                            twin.save(pool.path(region, i, j))
                        Image.fromarray((m.cpu().numpy() * 255).round().astype(np.uint8)).save(pool.mpath(region, i, j))
                        names.append(key(region))
                        draws.append(j)
                        feats.append(image_feat.float().cpu().numpy())
                        break
        tmp = f"{record_path(pool, i)}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, region=np.array(names, dtype=str), draw=np.array(draws, np.int64),
                     feat=np.array(feats, np.float16).reshape(len(feats), clean_feat.shape[0]))
        os.replace(tmp, record_path(pool, i))
    left = sum(not os.path.exists(record_path(pool, i)) for i in source.ids)
    if left:
        print(f"{left} source images are left to other shards. The index is written when all are done.", flush=True)
    else:
        index_pool(pool, source.ids)


def index_pool(pool, ids):
    """Merge the per-image records into the per-region lists of valid twins and their features."""
    regions = {key(g): g for g in pool.regions}
    valid, feats = {g: [] for g in pool.regions}, {g: [] for g in pool.regions}
    for i in ids:
        with np.load(record_path(pool, i)) as rec:
            names = rec["region"]
            if names.dtype.kind != "U":
                raise ValueError(f"{record_path(pool, i)} comes from another version, build the pool in a new directory")
            for name, j, f in zip(names, rec["draw"], rec["feat"]):
                if str(name) in regions:
                    valid[regions[str(name)]].append([i, int(j)])
                    feats[regions[str(name)]].append(f)
    for g in pool.regions:
        os.makedirs(pool.dir(g), exist_ok=True)
        tmp = os.path.join(pool.dir(g), f"feats.{os.getpid()}.tmp.npy")
        np.save(tmp, np.stack(feats[g]) if feats[g] else np.zeros((0, 0), np.float16))
        os.replace(tmp, os.path.join(pool.dir(g), "feats.npy"))
        save_json(valid[g], os.path.join(pool.dir(g), "valid.json"))
    print(f"indexed {len(ids)} source images, {sum(len(v) for v in valid.values())} valid twins", flush=True)
