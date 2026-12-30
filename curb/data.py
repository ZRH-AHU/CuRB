"""Source set, candidate pool, matched views and batch construction."""
import glob
import os

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from .utils import load_json

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FILL = tuple(int(round(255 * m)) for m in MEAN)  # padding colour, zero after normalisation


def to_tensor(img):
    return torch.from_numpy((np.asarray(img, np.float32) / 255.0 - MEAN) / STD).permute(2, 0, 1)


class Source:
    """Labelled image set {(x_i, y_i)}. An image ID is its file name without the suffix."""

    def __init__(self, c, binary=False):
        def index(pattern, suffix):
            paths = glob.glob(pattern, recursive=True)
            out = {os.path.basename(p).removesuffix(suffix): p for p in paths}
            if len(out) != len(paths):
                raise ValueError(f"file names are not unique under {pattern}")
            return out

        self.img, self.lab = index(c.images, c.image_suffix), index(c.labels, c.label_suffix)
        self.ids = sorted(set(self.img) & set(self.lab))
        self.binary = binary
        if not self.ids:
            raise FileNotFoundError(f"no image/label pairs found for {c.images}")
        if len(self.ids) < max(len(self.img), len(self.lab)):
            print(f"note: {len(self.img)} images and {len(self.lab)} labels give {len(self.ids)} pairs", flush=True)

    def image(self, i):
        return Image.open(self.img[i]).convert("RGB")

    def label(self, i):
        y = Image.open(self.lab[i])
        if self.binary:  # saliency mask stored as 0/255 or as 0/1 -> {0, 1}
            y = y.convert("L")
            cut = 127 if y.getextrema()[1] > 1 else 0
            y = y.point(lambda v: 1 if v > cut else 0)
        return y


class Pool:
    """Candidate pool on disk. A region g = (family, k) holds the candidates of one family and one severity bin.

    <root>/<family>/s<k>/<id>_z<j>.png     degraded twin of source image <id>, stochastic draw j
    <root>/<family>/s<k>/<id>_z<j>_m.png   consistency map M of the twin (Eq. 5)
    <root>/<family>/s<k>/valid.json        twins accepted by the validity gate, as [id, draw]
    <root>/<family>/s<k>/feats.npy         image-level features of the accepted twins, in the same order
    """

    def __init__(self, c):
        self.root, self.families, self.n_sev, self.n_draws = c.root, list(c.families), c.n_sev, c.n_draws
        self.regions = [(d, s) for d in self.families for s in range(1, self.n_sev + 1)]

    def dir(self, g):
        return os.path.join(self.root, g[0], f"s{g[1]}")

    def path(self, g, i, j):
        return os.path.join(self.dir(g), f"{i}_z{j}.png")

    def mpath(self, g, i, j):
        return os.path.join(self.dir(g), f"{i}_z{j}_m.png")

    def valid(self, g):
        return [(i, j) for i, j in load_json(os.path.join(self.dir(g), "valid.json"))]

    def feats(self, g):
        return np.load(os.path.join(self.dir(g), "feats.npy"))


def split_ids(ids, seed):
    """One fixed random split of the source IDs into two approximately equal halves A and B."""
    order = np.random.default_rng(seed).permutation(len(ids))
    half = (len(ids) + 1) // 2
    return [ids[k] for k in order[:half]], [ids[k] for k in order[half:]]


def sample_view(rng, scale):
    """Random scale, crop position and flip, shared by the clean view, the slot view and the label."""
    return dict(s=float(rng.uniform(scale[0], scale[1])), u=float(rng.random()), v=float(rng.random()),
                flip=bool(rng.random() < 0.5))


def apply_view(img, view, base, crop, resample, fill):
    """Apply a view to an image covering the field of view of a source image of size base = (W, H)."""
    w, h = max(1, round(base[0] * view["s"])), max(1, round(base[1] * view["s"]))
    img = img.resize((w, h), resample)
    cw, ch = crop
    if w < cw or h < ch:
        canvas = Image.new(img.mode, (max(w, cw), max(h, ch)), fill)
        canvas.paste(img, (0, 0))
        img, (w, h) = canvas, canvas.size
    left, top = int(view["u"] * (w - cw + 1)), int(view["v"] * (h - ch + 1))
    img = img.crop((left, top, left + cw, top + ch))
    return img.transpose(Image.FLIP_LEFT_RIGHT) if view["flip"] else img


def sample_photo(rng, jitter=0.1):  # CHECK: colour-jitter range of the weak control augmentation
    """Weak photometric augmentation of the control view: colour jitter, gamma in [0.8, 1.25], blur with sigma <= 0.6."""
    j = lambda: float(rng.uniform(1 - jitter, 1 + jitter))
    return dict(b=j(), c=j(), s=j(), gamma=float(rng.uniform(0.8, 1.25)), sigma=float(rng.uniform(0.0, 0.6)))


def weak_photometric(img, p):
    img = ImageEnhance.Brightness(img).enhance(p["b"])
    img = ImageEnhance.Contrast(img).enhance(p["c"])
    img = ImageEnhance.Color(img).enhance(p["s"])
    img = img.point([round(255 * (v / 255) ** p["gamma"]) for v in range(256)] * 3)
    return img.filter(ImageFilter.GaussianBlur(p["sigma"]))


class Plan:
    """Deterministic batch plan. Step t gives positions in a seeded per-epoch permutation of the items,
    with one geometric view, one draw index and one photometric draw per position.
    Streams built from the same plan share items, views and data order."""

    def __init__(self, n_items, batch, scale, n_draws, seed, photo_seed=0):
        self.n, self.batch, self.scale, self.n_draws = n_items, batch, scale, n_draws
        self.seed, self.photo_seed = seed, photo_seed
        self._epoch, self._perm = -1, None

    def perm(self, epoch):
        if epoch != self._epoch:
            self._epoch, self._perm = epoch, np.random.default_rng([self.seed, 1, epoch]).permutation(self.n)
        return self._perm

    def __call__(self, t):
        rng = np.random.default_rng([self.seed, 2, t])
        photo_rng = np.random.default_rng([self.photo_seed, 3, t])
        out = []
        for b in range(self.batch):
            epoch, pos = divmod(t * self.batch + b, self.n)
            out.append(dict(item=int(self.perm(epoch)[pos]), view=sample_view(rng, self.scale),
                            draw=int(rng.integers(self.n_draws)), photo=sample_photo(photo_rng)))
        return out


class Batches(torch.utils.data.Dataset):
    """One element is one batch of clean/slot pairs that share a geometric view (1:1 slot ratio).

    control    slot = weak photometric augmentation of the clean view            (S_clean + S_aug)
    treatment  slot = region-g twin of the same view, or the control view when
               the candidate has no valid twin                                   (S_clean + S_deg,g)
    final      items are slots (id, region, draw). A slot holds a selected twin. With region None it
               holds clean data, which is the same weak augmentation as in the control (clean data + S*)
    """

    def __init__(self, source, pool, items, plan, steps, crop, mode, region=None, ignore=255):
        self.source, self.pool, self.items, self.plan, self.steps = source, pool, items, plan, steps
        self.crop, self.mode, self.region, self.ignore = tuple(crop), mode, region, ignore
        self.valid = set(pool.valid(region)) if mode == "treatment" else None
        self.clean_cycle = []
        if mode == "final":
            # build_slots puts the clean slots last and gives them to source images without a slot.
            # When they cannot hold all of these images at once, the images rotate across passes.
            clean_ids = [i for i, g, _ in items if g is None]
            missing = sorted(set(source.ids) - {i for i, _, _ in items})
            if clean_ids and missing:
                np.random.default_rng(plan.seed).shuffle(missing)
                self.clean_cycle = clean_ids + missing
                self.clean_count = len(clean_ids)

    def __len__(self):
        return self.steps

    def __getitem__(self, t):
        clean, slot, label, weight = [], [], [], []
        for b, e in enumerate(self.plan(t)):
            if self.mode == "final":
                i, g, j = self.items[e["item"]]
                if g is None and self.clean_cycle:
                    epoch = (t * self.plan.batch + b) // len(self.items)
                    offset = e["item"] - (len(self.items) - self.clean_count)
                    i = self.clean_cycle[(epoch * self.clean_count + offset) % len(self.clean_cycle)]
            else:
                i, g, j = self.items[e["item"]], self.region, e["draw"]
            x0 = self.source.image(i)
            view = lambda im, resample, fill: apply_view(im, e["view"], x0.size, self.crop, resample, fill)
            x = view(x0, Image.BILINEAR, FILL)
            y = view(self.source.label(i), Image.NEAREST, self.ignore)
            m = torch.ones(self.crop[1], self.crop[0])
            if g is None or (self.mode == "treatment" and (i, j) not in self.valid):
                s = weak_photometric(x, e["photo"])  # the clean alternative of a slot
            else:
                s = view(Image.open(self.pool.path(g, i, j)).convert("RGB"), Image.BILINEAR, FILL)
                if self.mode == "final":
                    m = view(Image.open(self.pool.mpath(g, i, j)).convert("L"), Image.BILINEAR, 0)
                    m = torch.from_numpy(np.asarray(m, np.float32) / 255.0)
            clean.append(to_tensor(x))
            slot.append(to_tensor(s))
            label.append(torch.from_numpy(np.asarray(y, np.int64)))
            weight.append(m)
        return torch.stack(clean), torch.stack(slot), torch.stack(label), torch.stack(weight)


class EvalSet(torch.utils.data.Dataset):
    """Whole images with their labels. entries = [(image path, source id)]. size = (W, H) or None."""

    def __init__(self, source, entries, size=None, full_label=False):
        self.source, self.entries, self.size, self.full_label = source, entries, size, full_label

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, k):
        path, i = self.entries[k]
        y = self.source.label(i)
        size = tuple(self.size) if self.size else y.size
        x = Image.open(path).convert("RGB").resize(size, Image.BILINEAR)
        if not self.full_label:
            y = y.resize(size, Image.NEAREST)
        return to_tensor(x), torch.from_numpy(np.asarray(y, np.int64))


def loader(ds, workers, batch_size=None):
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
