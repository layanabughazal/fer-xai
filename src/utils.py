import random
import numpy as np
import torch
from sklearn.metrics import f1_score


def set_seed(seed=42):
    """Fix every random number generator so a run can be repeated."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, loader, dev, criterion=None):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        if criterion is not None:
            loss_sum += criterion(out, y).item() * len(y)
        n += len(y)
        ps.append(out.argmax(1).cpu()); ys.append(y.cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p, (loss_sum / n if criterion is not None else None)


def summarize(y, p):
    return {"acc": float((y == p).mean()), "macro_f1": float(f1_score(y, p, average="macro"))}


def load_run(tag, dev, runs="runs"):
    """Rebuild the model of runs/<tag> from its config.json and load best.pt."""
    import json, os
    from .model import build_model
    cfg = json.load(open(os.path.join(runs, tag, "config.json")))
    model = build_model(cfg.get("model", "cnn"), pretrained=False).to(dev)
    model.load_state_dict(torch.load(os.path.join(runs, tag, "best.pt"), map_location=dev))
    model.eval()
    return model, cfg


@torch.no_grad()
def logits_of(model, loader, dev, tta=False):
    """All logits + labels for a loader. tta=True averages the logits of the image and its mirror."""
    model.eval(); L, Y = [], []
    for x, y in loader:
        x = x.to(dev); out = model(x)
        if tta:
            out = (out + model(torch.flip(x, dims=[3]))) / 2
        L.append(out.float().cpu()); Y.append(y)
    return torch.cat(L), torch.cat(Y)
