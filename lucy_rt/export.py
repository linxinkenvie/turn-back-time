"""Export seed totals only. No pickle, paths, environment data or logs in the CSV."""
import csv
from collections import defaultdict
from pathlib import Path

import torch

from .world import AGES, KS, SEEDS

GRID = (0, 1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 256, 512, 768, 832, 896, 960, 1024)
AGE_COLUMNS = tuple(f"hits{k}" for k in KS)
COLUMNS = ("study", "model", "condition", "age", "seed", "worlds", *AGE_COLUMNS,
           "coordinates_correct", "sets_exact")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def count(arm, model, condition, age, seed, h, scores=None, z=None):
    n = len(h)
    if h.ndim != 2 or h.shape[1] != len(KS) or h.dtype != torch.int16:
        raise ValueError("Expected twice-hit integer query counts.")
    if not (0 <= h.min() <= h.max() <= 256):
        raise ValueError("Invalid query count.")
    correct, exact = "", ""
    if scores is not None:
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :4]
        found = z.gather(1, top).sum(1)
        correct, exact = int(found.sum()), int((found == 4).sum())
    return (arm, model, condition, age, seed, n, *h.long().sum(0).tolist(), correct, exact)


def transfer_rows(file):
    data = defaultdict(list)
    with file.open(newline="", encoding="utf-8") as f:
        for line in csv.DictReader(f):
            hits = [float(line[f"k{k}"]) * 256 for k in KS]
            if any(h != int(h) for h in hits):
                raise ValueError("V13 count is not an integer.")
            data[line["arm"], line["target_type"], int(line["seed"])].append(hits)
    for (model, target, seed), h in data.items():
        yield count("V13", model, target, 16, seed, torch.tensor(h, dtype=torch.int16))


def horizon_rows(root, s):
    for a in "ABCDE":
        obs = load(root / f"seed_{s}" / a / "blind.pt")["hits"]
        for drive in ("T", "U", "Zf"):
            for step in GRID if drive == "T" else (16, 1024):
                yield count("V14", a, drive, step, s, obs[f"F_{drive}_{step}_raw"])
        for tag in ("I", "O", "T_LE"):
            yield count("V14", a, tag, 1024 if tag == "T_LE" else 0, s, obs[tag])


def support_rows(root, s):
    folder = root / f"seed_{s}"
    gate = load(folder / "gate1.pt")
    src = load(folder / "source.pt")
    test = load(folder / "score.pt")
    z = src["z"]
    for key, h in gate["hits"].items():
        a, variant = key.split("/")
        yield count("V15-oracle", a, variant, 0, s, h)
    for key, h in test["hits"].items():
        a, variant = key.split("/")
        if a == "H":
            scores = src["stat"]["U" if variant == "U" else "T"]
        else:
            scores = src["probe"][a + "/U" if variant == "U" else a]
        if variant == "X":
            scores = scores.roll(len(z)//2, 1)
        for index, age in enumerate(AGES):
            yield count("V15", a, variant, age, s, h[index],
                        scores[index] if age else None, z)


def intervention_rows(root, previous, s):
    folder = root / f"seed_{s}"
    b = load(folder / "score.pt")
    edits = load(folder / "interventions.pt")
    src = load(previous / f"seed_{s}" / "source.pt")
    for a, obs in b["hits"].items():
        fit = src["fits"][a]
        for k, h in obs.items():
            scores = None
            if k in ("native", "repair", "repairX"):
                x = edits["phi"][a][k].double().flatten(1)
                scores = (x - fit["x_mean"][-1]) @ fit["coef"][-1] + fit["y_mean"][-1]
            yield count("V15b", a, k, 64, s, h, scores, b["z"])


def export(v13, v14, v15, v15b, dest, seeds=SEEDS):
    rows = list(transfer_rows(v13 / "eval_worlds.csv"))
    for s in seeds:
        rows.extend(horizon_rows(v14, s))
        rows.extend(support_rows(v15, s))
        rows.extend(intervention_rows(v15b, v15, s))
    with Path(dest).open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(sorted(rows))
    return len(rows)
