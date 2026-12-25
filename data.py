"""Data loading for FER2013 (folder layout: <root>/{train,test}/<emotion>/*.png)."""
import json
import os
import random
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .dedup import clean_train

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EXTS = (".jpg", ".jpeg", ".png")


def _load_folder(folder):
    xs, ys = [], []
    for i, emo in enumerate(CLASSES):
        d = os.path.join(folder, emo)
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(EXTS):
                xs.append(np.array(Image.open(os.path.join(d, name)).convert("L"), dtype=np.uint8))
                ys.append(i)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_arrays(root, cache="fer_cache.npz"):
    """Read all images once and cache them (uint8, 48x48) so later runs start fast."""
    cache = os.path.join(root, cache)
    if os.path.exists(cache):
        z = np.load(cache)
        return z["xtr"], z["ytr"], z["xte"], z["yte"]
    xtr, ytr = _load_folder(os.path.join(root, "train"))
    xte, yte = _load_folder(os.path.join(root, "test"))
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


class FERDataset(Dataset):
    def __init__(self, x, y, transform=None):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])  # uint8 2-D array -> grayscale "L" image
        img = self.transform(img) if self.transform else T.ToTensor()(img)  # ToTensor scales to [0,1]
        return img, int(self.y[i])


def train_transform(augment=True):
    if not augment:
        return T.ToTensor()
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomAffine(degrees=10, scale=(0.9, 1.1)),  # small rotation + zoom, as in the proposal
        T.ToTensor(),
    ])


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def get_loaders(root, batch_size=128, augment=True, seed=42, num_workers=0, clean=True,
                stats_path="runs/data_stats.json"):
    xtr, ytr, xte, yte = load_arrays(root)
    if clean:  # remove leaked / blank / conflicting / duplicate TRAIN images (see dedup.py)
        xtr, ytr, stats = clean_train(xtr, ytr, xte, yte)
        if stats_path:
            os.makedirs(os.path.dirname(stats_path), exist_ok=True)
            with open(stats_path, "w") as f:
                json.dump(stats, f, indent=2)
    # 90/10 stratified split of the (cleaned) training folder, fixed seed; test folder untouched.
    xtr, xva, ytr, yva = train_test_split(xtr, ytr, test_size=0.10, random_state=seed, stratify=ytr)
    g = torch.Generator(); g.manual_seed(seed)  # makes the shuffling order reproducible

    def mk(x, y, tf, sh):
        return DataLoader(FERDataset(x, y, tf), batch_size=batch_size, shuffle=sh, num_workers=num_workers,
                          pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker, generator=g)

    return (mk(xtr, ytr, train_transform(augment), True),
            mk(xva, yva, None, False),
            mk(xte, yte, None, False),
            ytr)
