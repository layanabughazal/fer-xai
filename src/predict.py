"""Demo: find the face in any photo, predict its expression and show the Grad-CAM heat map.

    python -m src.predict --image photo.jpg                  # uses the final model (runs/final_tag.txt)
    python -m src.predict --image photo.jpg --tag aug_cw_ls  # or any trained run
    python -m src.predict --examples FER2013                 # figure with demo outputs on test faces

The face is found with OpenCV's Haar face detector, cropped, converted to grayscale and resized
to 48x48 like the FER2013 images. If no face is found, the centre of the image is used.
"""
import argparse, os
import cv2
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

from .data import CLASSES
from .gradcam import GradCAM
from .utils import device, load_run

FACE_DETECTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def to_gray(img):
    """uint8 image (H,W), (H,W,3) RGB or (H,W,4) RGBA -> uint8 grayscale."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img * (255 if img.max() <= 1 else 1), 0, 255).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    return img


def find_face(gray):
    """Largest detected face as (x, y, w, h), or None. A small margin is added around the box."""
    if FACE_DETECTOR.empty():  # detector file missing in this OpenCV build -> fall back to the image centre
        return None
    faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.08 * w)
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, gray.shape[1]), min(y + h + m, gray.shape[0])
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def centre_square(gray):
    h, w = gray.shape; s = min(h, w)
    return (w - s) // 2, (h - s) // 2, s, s


class Explainer:
    """Loads a trained run once and explains images with it."""

    def __init__(self, tag=None, dev=None):
        self.tag = tag or open(os.path.join("runs", "final_tag.txt")).read().strip()
        self.dev = dev or device()
        self.model, self.cfg = load_run(self.tag, self.dev)
        self.cam = GradCAM(self.model, self.model.gradcam_layer)

    def __call__(self, img, detect=True):
        gray = to_gray(img)
        box = find_face(gray) if detect else None
        found = box is not None
        x, y, w, h = box if found else centre_square(gray)
        face = cv2.resize(gray[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
        t = torch.tensor(face, dtype=torch.float32)[None, None].div(255).to(self.dev)
        cam, pred, probs = self.cam(t)
        return {"face": face, "box": (x, y, w, h), "face_found": found, "cam": cam[0].cpu().numpy(),
                "pred": CLASSES[int(pred[0])], "probs": dict(zip(CLASSES, probs[0].cpu().numpy().tolist()))}


def overlay(face, cam, size=192, alpha=0.45):
    """48x48 face + heat map -> RGB uint8 image of size x size."""
    f = cv2.resize(face, (size, size), interpolation=cv2.INTER_CUBIC)
    c = cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    heat = (mpl.colormaps["jet"](c)[..., :3] * 255).astype(np.uint8)
    rgb = np.repeat(f[..., None], 3, axis=2)
    return cv2.addWeighted(rgb, 1 - alpha, heat, alpha, 0)


def draw_box(img, box, found):
    img = np.asarray(img).copy()
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = img[..., :3].astype(np.uint8)
    x, y, w, h = box
    colour = (40, 200, 60) if found else (230, 150, 30)
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, max(2, img.shape[1] // 200))
    return img


def figure(img, r, path, title=None):
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1.3, 1, 1, 1.4]})
    ax[0].imshow(draw_box(img, r["box"], r["face_found"])); ax[0].set_title("input" + ("" if r["face_found"] else " (no face found: centre used)"), fontsize=9)
    ax[1].imshow(r["face"], cmap="gray"); ax[1].set_title("face, 48 x 48", fontsize=9)
    ax[2].imshow(overlay(r["face"], r["cam"])); ax[2].set_title(f"Grad-CAM: {r['pred']}", fontsize=9)
    p = r["probs"]; ax[3].barh(CLASSES, [p[c] for c in CLASSES], color=["#d62728" if c == r["pred"] else "#7f7f7f" for c in CLASSES])
    ax[3].set_xlim(0, 1); ax[3].invert_yaxis(); ax[3].set_title("probabilities", fontsize=9)
    for a in ax[:3]: a.axis("off")
    if title: fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def examples(ex, data, path, per_class=1, seed=0):
    """Demo output on held-out test faces (one per class): face, Grad-CAM and top prediction."""
    from .data import load_arrays
    _, _, xte, yte = load_arrays(data)
    rng = np.random.RandomState(seed)
    idx = [int(rng.choice(np.where(yte == c)[0])) for c in range(7) for _ in range(per_class)]
    fig, ax = plt.subplots(2, len(idx), figsize=(1.7 * len(idx), 3.9))
    for k, i in enumerate(idx):
        r = ex(xte[i], detect=False)
        conf = r["probs"][r["pred"]]
        ax[0, k].imshow(xte[i], cmap="gray"); ax[0, k].axis("off"); ax[0, k].set_title(f"true: {CLASSES[yte[i]]}", fontsize=8)
        ax[1, k].imshow(overlay(r["face"], r["cam"])); ax[1, k].axis("off")
        ax[1, k].set_title(f"pred: {r['pred']} ({conf:.2f})", fontsize=8, color="green" if r["pred"] == CLASSES[yte[i]] else "red")
    fig.suptitle(f"Demo output on test faces (model: {ex.tag})", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="any photo with a face")
    ap.add_argument("--examples", metavar="DATA", help="dataset folder: make runs/demo/demo_examples.png")
    ap.add_argument("--tag", default=None, help="run to use (default: the final model)")
    ap.add_argument("--out", default="prediction.png")
    a = ap.parse_args()
    ex = Explainer(a.tag)
    if a.examples:
        os.makedirs(os.path.join("runs", "demo"), exist_ok=True)
        examples(ex, a.examples, os.path.join("runs", "demo", "demo_examples.png")); print("saved runs/demo/demo_examples.png")
    if a.image:
        img = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
        r = ex(img)
        for c, p in sorted(r["probs"].items(), key=lambda kv: -kv[1]):
            print(f"{c:>9s} {p:.3f}")
        figure(img, r, a.out, f"model: {ex.tag}"); print("saved", a.out)


if __name__ == "__main__":
    main()
