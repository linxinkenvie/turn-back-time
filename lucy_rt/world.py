"""Persistent support sets and the V15 held-out combinations."""
from __future__ import annotations
import functools
import itertools
from pathlib import Path
from typing import Any
import torch
from .writers import V14

SEEDS: tuple[int, ...] = (131, 257, 389)
AGES: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64)
KS: tuple[int, ...] = (0, 1, 2, 4, 8, 16)

DIM = 12
ACTIVE_K = 4
SPLIT_SEED = 1500000
TARGET_SEED_BASE = 1510000
HIST_TEST_SEED_BASE = 1520000
COIN_TEST_SEED_BASE = 1530000
HIST_TRAIN_SEED_BASE = 1540000
COIN_TRAIN_SEED_BASE = 1550000
LIFE_TRAIN_SEED_BASE = 1560000


def gen(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def _orbits_to_masks(orbits: list[tuple[tuple[int, ...], ...]]) -> torch.Tensor:
    rows: list[list[float]] = []
    for orbit in orbits:
        for coords in orbit:
            row = [0.0] * DIM
            for c in coords:
                row[c] = 1.0
            rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


@functools.lru_cache(maxsize=1)
def _build_splits_cached() -> dict[str, torch.Tensor]:
    distinct_orbits = sorted(
        {
            tuple(
                sorted(
                    {
                        tuple(sorted((c + shift) % DIM for c in comb))
                        for shift in range(DIM)
                    }
                )
            )
            for comb in itertools.combinations(range(DIM), ACTIVE_K)
        }
    )
    full_orbits = [orb for orb in distinct_orbits if len(orb) == DIM]
    short_orbits = [orb for orb in distinct_orbits if len(orb) < DIM]

    perm = torch.randperm(len(full_orbits), generator=gen(SPLIT_SEED)).tolist()
    permuted = [full_orbits[i] for i in perm]

    test_orbits = permuted[:10]
    dev_orbits = permuted[10:13]
    train_orbits = permuted[13:] + short_orbits

    return {
        "train": _orbits_to_masks(train_orbits),
        "dev": _orbits_to_masks(dev_orbits),
        "test": _orbits_to_masks(test_orbits),
    }


def splits() -> dict[str, torch.Tensor]:
    """Keep all cyclic shifts of a coordinate set in the same partition."""
    return {k: v.clone() for k, v in _build_splits_cached().items()}


def masks(part: str) -> torch.Tensor:
    sp = _build_splits_cached()
    if part == "test":
        return sp["test"].repeat_interleave(4, dim=0)
    if part == "train":
        return sp["train"].repeat_interleave(2, dim=0)
    raise ValueError(f"Unsupported masks part: {part!r}; expected 'test' or 'train'")


def draw(
    z: torch.Tensor,
    n_tasks: int,
    n_examples: int,
    g: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample fresh coefficients and independent inputs for each task, conditional on support z."""
    n = int(z.shape[0])
    z_f = z.to(dtype=torch.float32)
    w = torch.randn((n, n_tasks, DIM), generator=g, dtype=torch.float32) * z_f[:, None]
    x = torch.randn((n, n_tasks, n_examples, DIM), generator=g, dtype=torch.float32)
    y = torch.where((x * w[:, :, None]).sum(dim=-1) >= 0.0, 1.0, -1.0)
    return w, x, y


def target(s: int) -> tuple[torch.Tensor, torch.Tensor]:
    _, x, y = draw(masks("test"), 1, 144, gen(TARGET_SEED_BASE + int(s)))
    return x[:, 0], y[:, 0]


def history(
    s: int,
    part: str = "test",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a sequence of 64 tasks and a matched stream of independent random signs."""
    seed = int(s)
    if part == "test":
        data_seed = HIST_TEST_SEED_BASE + seed
        coin_seed = COIN_TEST_SEED_BASE + seed
    elif part == "train":
        data_seed = HIST_TRAIN_SEED_BASE + seed
        coin_seed = COIN_TRAIN_SEED_BASE + seed
    else:
        raise ValueError(f"Unsupported history part: {part!r}; expected 'test' or 'train'")

    _, x, y = draw(masks(part), 64, 16, gen(data_seed))
    coin = torch.randint(0, 2, y.shape, generator=gen(coin_seed)).float() * 2.0 - 1.0
    return x, y, coin


def mismatch(tensor: torch.Tensor) -> torch.Tensor:
    n = int(tensor.shape[0])
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Expected even batch size >= 2 for mismatch roll, got {n}")
    return tensor.roll(n // 2, dims=0)


def load_model(out: Path, s: int, a: str) -> V14:
    """B and C come from the previous stage. M is a new B trained across task boundaries."""
    seed = int(s)
    if a in ("B", "C"):
        ckpt_path = Path(out).parent / "v14" / f"seed_{seed}" / a / "ckpt.pt"
        mode = a
    elif a == "M":
        ckpt_path = Path(out) / f"seed_{seed}" / "M" / "ckpt.pt"
        mode = "B"
    else:
        raise ValueError(f"Unsupported arm: {a!r}; expected 'B', 'C', or 'M'")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    if isinstance(cfg, dict) and "mode" in cfg and cfg["mode"] != mode:
        raise ValueError(f"Checkpoint mode mismatch at {ckpt_path}: {cfg['mode']} != {mode}")

    model = V14(mode=mode)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def write_text_exclusive(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def save_torch_exclusive(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        torch.save(obj, f)
