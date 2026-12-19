"""COCO subset preparation (deterministic, selective extraction) and Lab dataset."""
from __future__ import annotations

import json
import os
import random
import shutil
import urllib.request
import zipfile

import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset

from .color import AB_SCALE, rgb_to_lab_tensors

COCO_URL = "http://images.cocodataset.org/zips/{split}.zip"
KNOWN_COUNTS = {"train2017": 118287, "val2017": 5000, "test2017": 40670}


# --------------------------------------------------------------------------- download
def _download_resumable(url: str, dest: str, chunk: int = 1 << 20) -> str:
    """Download url -> dest with HTTP Range resume via `dest.part`."""
    if os.path.exists(dest):
        return dest
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r:
        if have and r.status != 206:  # server ignored Range -> restart
            have = 0
        total = int(r.headers.get("Content-Length", 0)) + have
        mode = "ab" if have else "wb"
        print(f"Downloading {url} (resume from {have / 1e9:.2f} GB / {total / 1e9:.2f} GB)")
        done, last = have, 0
        with open(part, mode) as f:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if total and done - last > (500 << 20):
                    last = done
                    print(f"  {done / total * 100:5.1f}%")
    if total and os.path.getsize(part) < total:
        raise IOError(f"Incomplete download {part}; re-run to resume.")
    os.replace(part, dest)
    return dest


# --------------------------------------------------------------------------- split
def _deterministic_split(names, n_train, n_val, n_test, seed):
    """Same order as team notebook: sorted -> random.Random(seed).shuffle -> slice."""
    names = sorted(names)
    need = n_train + n_val + n_test
    if need > len(names):
        raise ValueError(f"Requested {need} images but only {len(names)} available.")
    random.Random(seed).shuffle(names)
    return {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:need],
    }


def prepare_coco_subset(split: str = "train2017", root: str = "/content/data", n_train: int = 10000,
                        n_val: int = 2000, n_test: int = 2000, seed: int = 42,
                        manifest_path: str | None = None, cleanup_zip: bool = True,
                        zip_path: str | None = None) -> dict:
    """Return {"train","val","test"} lists of absolute image paths (+ writes split_manifest.json).

    Only the needed n_train+n_val+n_test JPEGs are extracted from the COCO zip.
    """
    os.makedirs(root, exist_ok=True)
    img_dir = os.path.join(root, split)
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = manifest_path or os.path.join(root, "split_manifest.json")
    zip_path = zip_path or os.path.join(root, f"{split}.zip")
    meta = {"split": split, "seed": seed, "n_train": n_train, "n_val": n_val, "n_test": n_test}

    splits = None
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            m = json.load(f)
        if all(m.get(k) == v for k, v in meta.items()):
            splits = {k: m[k] for k in ("train", "val", "test")}
            print(f"Loaded manifest {manifest_path}")

    zf = None
    members = {}
    if splits is None:
        local = [n for n in os.listdir(img_dir) if n.lower().endswith(".jpg")]
        if len(local) >= KNOWN_COUNTS.get(split, 10 ** 9):
            names = local  # full split already extracted
        else:
            _download_resumable(COCO_URL.format(split=split), zip_path)
            zf = zipfile.ZipFile(zip_path)
            members = {os.path.basename(n): n for n in zf.namelist() if n.lower().endswith(".jpg")}
            names = list(members)
        splits = _deterministic_split(names, n_train, n_val, n_test, seed)

    wanted = splits["train"] + splits["val"] + splits["test"]
    missing = [n for n in wanted if not os.path.exists(os.path.join(img_dir, n))]
    if missing:
        if zf is None:
            _download_resumable(COCO_URL.format(split=split), zip_path)
            zf = zipfile.ZipFile(zip_path)
            members = {os.path.basename(n): n for n in zf.namelist() if n.lower().endswith(".jpg")}
        print(f"Selective extraction of {len(missing)} files -> {img_dir}")
        for i, n in enumerate(missing):
            with zf.open(members[n]) as src, open(os.path.join(img_dir, n), "wb") as dst:
                shutil.copyfileobj(src, dst)
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(missing)}")
    if zf is not None:
        zf.close()
        if cleanup_zip and os.path.exists(zip_path):
            os.remove(zip_path)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({**meta, **splits}, f)
    return {k: [os.path.join(img_dir, n) for n in v] for k, v in splits.items()}


def load_manifest(manifest_path: str, img_dir: str) -> dict:
    with open(manifest_path, encoding="utf-8") as f:
        m = json.load(f)
    return {k: [os.path.join(img_dir, n) for n in m[k]] for k in ("train", "val", "test")}


# --------------------------------------------------------------------------- dataset
class ColorizationDataset(Dataset):
    """Train: shortest-side resize (1.12x) + random crop + hflip(p=0.5) ONLY. Eval: resize + center crop.

    No vertical flip and no ab jitter (team bugs fixed).
    """

    def __init__(self, files, size: int = 256, train: bool = True, ab_scale: float = AB_SCALE,
                 hflip_p: float = 0.5):
        self.files, self.size, self.train = list(files), size, train
        self.ab_scale, self.hflip_p = ab_scale, hflip_p

    def __len__(self):
        return len(self.files)

    def load_rgb(self, i):
        img = cv2.imread(self.files[i], cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read {self.files[i]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        s = self.size
        target = int(s * 1.12) if self.train else s
        h, w = img.shape[:2]
        r = target / min(h, w)
        img = cv2.resize(img, (max(s, round(w * r)), max(s, round(h * r))),
                         interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC)
        h, w = img.shape[:2]
        if self.train:
            y, x = random.randint(0, h - s), random.randint(0, w - s)
        else:
            y, x = (h - s) // 2, (w - s) // 2
        img = img[y:y + s, x:x + s]
        if self.train and random.random() < self.hflip_p:
            img = img[:, ::-1]
        return np.ascontiguousarray(img)

    def __getitem__(self, i):
        return rgb_to_lab_tensors(self.load_rgb(i), self.ab_scale)


def make_loaders(splits: dict, cfg, device: str = "cuda") -> dict:
    kw = dict(num_workers=cfg.num_workers, pin_memory=(device == "cuda"),
              persistent_workers=cfg.num_workers > 0)
    return {
        "train": DataLoader(ColorizationDataset(splits["train"], cfg.img_size, True, cfg.ab_scale),
                            batch_size=cfg.batch_size, shuffle=True, drop_last=True, **kw),
        "val": DataLoader(ColorizationDataset(splits["val"], cfg.img_size, False, cfg.ab_scale),
                          batch_size=cfg.batch_size, shuffle=False, **kw),
        "test": DataLoader(ColorizationDataset(splits["test"], cfg.img_size, False, cfg.ab_scale),
                           batch_size=cfg.batch_size, shuffle=False, **kw),
    }
