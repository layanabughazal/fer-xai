"""Data-quality cleaning for FER2013 (numpy only, no torch needed).

FER2013 is known to contain exact duplicate images, the same face with different
labels, near-blank images, and images that appear in both train and test.
This module finds them with an MD5 hash of the raw pixels and cleans the TRAINING
folder only. The official test folder is left untouched so results stay comparable
with other work, but any training image that also appears in test is removed
(otherwise the model could have seen test images during training = data leakage).
"""
import hashlib
from collections import defaultdict

import numpy as np


def _hash(img):
    return hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()


def clean_train(xtr, ytr, xte, yte, blank_std=1.0):
    """Returns cleaned (xtr, ytr) and a dict of statistics.

    Order of rules (each image is counted under the first rule that removes it):
      1. leakage   : train image identical to some test image
      2. blank     : near-constant image (pixel std < blank_std)
      3. conflict  : identical images inside train that carry different labels -> drop all copies
      4. duplicate : identical images inside train with the same label -> keep one copy
    """
    assert xtr.shape[1:] == (48, 48) and xte.shape[1:] == (48, 48), "all images must be 48x48"
    htr = [_hash(a) for a in xtr]
    hte = [_hash(a) for a in xte]
    test_set = set(hte)

    keep = np.ones(len(xtr), dtype=bool)
    reason = {"leakage": 0, "blank": 0, "conflict": 0, "duplicate": 0}

    for i, h in enumerate(htr):
        if h in test_set:
            keep[i] = False; reason["leakage"] += 1
    std = xtr.reshape(len(xtr), -1).std(1)
    for i in np.where(keep & (std < blank_std))[0]:
        keep[i] = False; reason["blank"] += 1

    groups = defaultdict(list)
    for i in np.where(keep)[0]:
        groups[htr[i]].append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        if len(set(ytr[idx])) > 1:
            keep[idx] = False; reason["conflict"] += len(idx)
        else:
            keep[idx[1:]] = False; reason["duplicate"] += len(idx) - 1

    # facts about the test folder (reported, not changed)
    tg = defaultdict(list)
    for i, h in enumerate(hte):
        tg[h].append(i)
    test_dup_copies = sum(len(v) - 1 for v in tg.values() if len(v) > 1)
    test_conflict_groups = sum(1 for v in tg.values() if len(v) > 1 and len(set(yte[v])) > 1)
    test_leaked = sum(1 for h in hte if h in set(htr))
    test_blank = int((xte.reshape(len(xte), -1).std(1) < blank_std).sum())

    stats = {
        "train_raw": int(len(xtr)), "test_raw": int(len(xte)),
        "removed_from_train": {k: int(v) for k, v in reason.items()},
        "removed_total": int((~keep).sum()),
        "train_clean": int(keep.sum()),
        "train_clean_per_class": np.bincount(ytr[keep], minlength=7).tolist(),
        "test_images_also_in_train": int(test_leaked),
        "test_duplicate_copies": int(test_dup_copies),
        "test_conflicting_label_groups": int(test_conflict_groups),
        "test_blank_images": test_blank,
    }
    return xtr[keep], ytr[keep], stats
