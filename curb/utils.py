"""Config, seeding and I/O helpers."""
import json
import os
import random

import numpy as np
import torch
import yaml


class Cfg(dict):
    """Dictionary with attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def to_cfg(x):
    if isinstance(x, dict):
        return Cfg({k: to_cfg(v) for k, v in x.items()})
    if isinstance(x, list):
        return [to_cfg(v) for v in x]
    return x


def load_cfg(path):
    with open(path) as f:
        return to_cfg(yaml.safe_load(f))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"  # write then rename, so an interrupted run never leaves a broken file
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def key(region):
    """Name of a region g = (family, severity bin), for example "fog/s5"."""
    return f"{region[0]}/s{region[1]}"
