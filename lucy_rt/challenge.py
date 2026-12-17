"""Evaluate input and state interventions on one common fresh target stream."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from . import world as world_mod, evaluate as eval15_mod

MODELS = ("B", "C", "M")
MASK_KEYS = (
    "native", "oracle", "wrong", "hard", "hardX", "soft", "softX",
    "d0", "d1", "d2", "d3", "d4",
)
PHI_ONLY_KEYS = (
    "erase", "repair", "repairX", "null_erase", "null_repair", "null_repairX",
)
PHI_KEYS = ("native",) + PHI_ONLY_KEYS
ALL_ARMS = MASK_KEYS + PHI_ONLY_KEYS
K0_HALF_HITS = 128
MAX_HALF_HITS = 256
N_EPISODES = 480
N_ITEMS = 144
DIM = 12
FRESH_SEED_OFFSET = 2510000


def _squeeze_task(t: torch.Tensor, expected_ndim: int) -> torch.Tensor:
    if t.ndim == expected_ndim + 1 and t.shape[1] == 1:
        return t.squeeze(1)
    return t


def _check_hits(h: torch.Tensor, tag: str) -> None:
    assert isinstance(h, torch.Tensor)
    assert h.dtype == torch.int16
    assert h.shape == (N_EPISODES, 6)
    assert int(h.min()) >= 0 and int(h.max()) <= MAX_HALF_HITS
    assert bool((h[:, 0] == K0_HALF_HITS).all())


def _save_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("xb") as f:
        torch.save(payload, f)


def run_eval(
    out_dir: Path,
    seed: int,
    old_dir: Path,
) -> dict[str, Any]:
    """Score frozen edits on new tasks and check agreement with the original evaluation."""
    seed_dir = out_dir / f"seed_{seed}"
    score_path = seed_dir / "score.pt"
    if score_path.exists():
        raise FileExistsError(f"Output already exists: {score_path}")

    iv_path = seed_dir / "interventions.pt"
    old_score_path = old_dir / f"seed_{seed}" / "score.pt"
    iv = torch.load(iv_path, weights_only=True, map_location="cpu")
    old_score = torch.load(old_score_path, weights_only=True, map_location="cpu")


    z: torch.Tensor = iv["z"]
    masks: dict[str, dict[str, torch.Tensor]] = iv["masks"]
    phi: dict[str, dict[str, torch.Tensor]] = iv["phi"]
    assert z.shape == (N_EPISODES, DIM) and z.dtype == torch.float32

    hits: dict[str, dict[str, torch.Tensor]] = {}
    replay: dict[str, torch.Tensor] = {}
    encode_counts: dict[str, int] = {}

    with torch.inference_mode():
        w_raw, x_raw, y_raw = world_mod.draw(
            z, 1, N_ITEMS, world_mod.gen(FRESH_SEED_OFFSET + seed)
        )
        w = _squeeze_task(w_raw, 2)
        x = _squeeze_task(x_raw, 3)
        y = _squeeze_task(y_raw, 2)
        assert x.shape == (N_EPISODES, N_ITEMS, DIM)
        assert y.shape == (N_EPISODES, N_ITEMS)

        tx_raw, ty_raw = world_mod.target(seed)
        tx = _squeeze_task(tx_raw, 3)
        ty = _squeeze_task(ty_raw, 2)
        assert tx.shape == (N_EPISODES, N_ITEMS, DIM) and ty.shape == (N_EPISODES, N_ITEMS)

        for a in MODELS:
            assert set(masks[a].keys()) == set(MASK_KEYS)
            assert set(phi[a].keys()) == set(PHI_KEYS)
            assert bool((masks[a]['native'] == 1.0).all())
            assert torch.equal(masks[a]['d4'], masks[a]['oracle'])

            model = world_mod.load_model(old_dir, seed, a)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            feat_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
            enc_n = 0

            def get_feat(mask: torch.Tensor) -> torch.Tensor:
                nonlocal enc_n
                for cm, cf in feat_cache:
                    if torch.equal(mask, cm):
                        return cf
                cf = eval15_mod.encode_chunked(model, x * mask[:, None, :].to(x.dtype))
                feat_cache.append((mask, cf))
                enc_n += 1
                return cf

            arm_hits: dict[str, torch.Tensor] = {}
            phi_native = phi[a]["native"]
            assert phi_native.shape == (N_EPISODES, DIM, DIM)

            for k in MASK_KEYS:
                f = get_feat(masks[a][k])
                h = eval15_mod.eval_model_target(model, f, y, phi_native)
                _check_hits(h, f"seed={seed}/{a}/{k}")
                arm_hits[k] = h

            f_native = get_feat(masks[a]["native"])
            for k in PHI_ONLY_KEYS:
                phi_k = phi[a][k]
                assert phi_k.shape == (N_EPISODES, DIM, DIM)
                h = eval15_mod.eval_model_target(model, f_native, y, phi_k)
                _check_hits(h, f"seed={seed}/{a}/{k}")
                arm_hits[k] = h

            assert torch.equal(arm_hits['d4'], arm_hits['oracle'])
            hits[a] = arm_hits


            f_rep = eval15_mod.encode_chunked(model, tx)
            enc_n += 1
            h_rep = eval15_mod.eval_model_target(model, f_rep, ty, phi_native)
            _check_hits(h_rep, f"replay/{seed}/{a}")
            ref = old_score["hits"][f"{a}/T"][-1]
            assert torch.equal(h_rep, ref)
            replay[a] = h_rep
            encode_counts[a] = enc_n

    payload = {"z": z, "w": w, "x": x, "y": y, "hits": hits, "replay": replay}
    _save_exclusive(score_path, payload)
    return {"score_path": score_path, "encode_counts": encode_counts}
