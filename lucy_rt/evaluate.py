"""Oracle tests, histories, post-training linear probes and transfer scores."""
from __future__ import annotations
import os
from pathlib import Path
import torch
from . import world

def save_exclusive(obj: object, path: Path) -> None:
    """Write once and reject collisions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        os.link(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def encode_chunked(model, x: torch.Tensor, max_samples: int = 4096) -> torch.Tensor:
    """Bound peak memory and preserve the shape of all leading dimensions."""
    orig = x.shape[:-1]
    t = x.shape[-2]
    flat = x.reshape(-1, t, x.shape[-1])
    step = max(1, max_samples // t)
    chunks = [model.encode(flat[i : i + step]) for i in range(0, flat.shape[0], step)]
    out = torch.cat(chunks, dim=0)
    return out.reshape(*orig, out.shape[-1])


def score_hits(pred: torch.Tensor, yq: torch.Tensor) -> torch.Tensor:
    """Twice the number correct plus one for each tied query."""
    assert torch.isfinite(pred).all()
    margin = pred * yq
    return ((margin > 0).to(torch.int16) * 2 + (margin == 0).to(torch.int16)).sum(dim=-1, dtype=torch.int16)


def top4_indices(scores: torch.Tensor) -> torch.Tensor:
    return torch.sort(scores, dim=-1, descending=True, stable=True).indices[..., :4]


def top4_mask(scores: torch.Tensor) -> torch.Tensor:
    idx = top4_indices(scores)
    mask = torch.zeros_like(scores, dtype=torch.float32)
    mask.scatter_(-1, idx, 1.0)
    return mask


def eval_model_target(
    model, f: torch.Tensor, y: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """Reset W, then hold the given learner state fixed for all 16 labeled examples."""
    n = f.shape[0]
    fs, fq = f[:, :16], f[:, 16:]
    ys, yq = y[:, :16], y[:, 16:]
    k_idx = {k: i for i, k in enumerate(world.KS)}
    hits = torch.empty((n, len(world.KS)), dtype=torch.int16)
    frozen = phi.clone()
    W = model.init_W(n)
    assert not W.any()
    if 0 in k_idx:
        hits[:, k_idx[0]] = score_hits(model.predict(fq, W), yq)
    for t in range(16):
        W, after, _, _ = model.step(fs[:, t], ys[:, t], W, phi, write_state=False)
        assert torch.equal(after,frozen) and torch.equal(phi,frozen) and torch.isfinite(W).all()
        k = t + 1
        if k in k_idx:
            hits[:, k_idx[k]] = score_hits(model.predict(fq, W), yq)
    return hits


def eval_h(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Use the accumulated label-weighted input as a linear classifier."""
    xs, xq = x[:, :16], x[:, 16:]
    ys, yq = y[:, :16], y[:, 16:]
    yx = xs * ys.unsqueeze(-1)
    csum = torch.cat([torch.zeros_like(xs[:, :1]), yx.cumsum(dim=1)], dim=1)
    hits = torch.empty((x.shape[0], len(world.KS)), dtype=torch.int16)
    for i, k in enumerate(world.KS):
        pred = (xq * csum[:, k].unsqueeze(1)).sum(dim=-1)
        hits[:, i] = score_hits(pred, yq)
    return hits


def run_history(model, f: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Reset W on every task. Carry individual learner states across tasks."""
    n, n_tasks, n_ex = f.shape[:3]
    S = model.init_state(n)
    a_idx = {a: i for i, a in enumerate(world.AGES)}
    out = torch.empty((len(world.AGES), n, S.shape[1], S.shape[2]), dtype=S.dtype)
    if 0 in a_idx:
        out[a_idx[0]] = S
    for j in range(n_tasks):
        W = model.init_W(n)
        assert not W.any()
        for t in range(n_ex):
            W, S, _, _ = model.step(f[:, j, t], y[:, j, t], W, S, write_state=True)
            assert torch.isfinite(W).all() and torch.isfinite(S).all()
        age = j + 1
        if age in a_idx:
            out[a_idx[age]] = S
    return out


def compute_stat(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Square each task mean before averaging evidence across independent tasks."""
    task_sq = (x * y.unsqueeze(-1)).mean(dim=2).square()
    csum = task_sq.cumsum(dim=1)
    out = torch.zeros((len(world.AGES), x.shape[0], x.shape[-1]), dtype=torch.float32)
    for i, age in enumerate(world.AGES):
        if age > 0:
            out[i] = (csum[:, age - 1] / float(age)).to(torch.float32)
    return out


def fit_ridge(
    phi_tr: torch.Tensor, z_tr: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Fit a centered ridge probe with an intercept in float64."""
    X = phi_tr.reshape(phi_tr.shape[0], -1).to(torch.float64)
    Y = z_tr.to(torch.float64)
    d = X.shape[1]
    xm = X.mean(dim=0)
    ym = Y.mean(dim=0)
    Xc = X - xm
    Yc = Y - ym
    G = Xc.T @ Xc
    tr = float(torch.trace(G).item())
    lam = 0.001 * tr / float(d)
    if tr <= 1e-12:
        coef = torch.zeros((d, Y.shape[1]), dtype=torch.float64)
    else:
        A = G + lam * torch.eye(d, dtype=torch.float64)
        coef = torch.linalg.solve(A, Xc.T @ Yc)
    return coef, xm, ym, lam, tr


def predict_ridge(
    phi: torch.Tensor, coef: torch.Tensor, xm: torch.Tensor, ym: torch.Tensor
) -> torch.Tensor:
    X = phi.reshape(phi.shape[0], -1).to(torch.float64)
    return (X - xm) @ coef + ym


@torch.inference_mode()
def run_gate1(out: Path, seed: int) -> Path:
    z = world.masks("test")
    x, y = world.target(seed)
    n = z.shape[0]
    z_wrong = z.roll(n // 2, 0)
    variants = (
        ("full", x),
        ("true", x * z[:, None, :]),
        ("wrong", x * z_wrong[:, None, :]),
    )
    hits: dict[str, torch.Tensor] = {}
    for arm in ("B", "C"):
        model = world.load_model(out, seed, arm)
        phi0 = model.init_state(n)[:, :12]
        for vname, xv in variants:
            f = encode_chunked(model, xv)
            hits[f"{arm}/{vname}"] = eval_model_target(model, f, y, phi0)
    for vname, xv in variants:
        hits[f"H/{vname}"] = eval_h(xv, y)
    dst = out / f"seed_{seed}" / "gate1.pt"
    save_exclusive({"z": z, "x": x, "y": y, "hits": hits}, dst)
    return dst


@torch.inference_mode()
def run_source(out: Path, seed: int) -> Path:
    z = world.masks("test")
    x, y, coin = world.history(seed, "test")
    z_tr = world.masks("train")
    x_tr, y_tr, _ = world.history(seed, "train")
    n_ages = len(world.AGES)
    n_te = z.shape[0]

    states: dict[str, torch.Tensor] = {}
    probe: dict[str, torch.Tensor] = {}
    fits: dict[str, dict[str, torch.Tensor]] = {}

    for arm in ("B", "C", "M"):
        model = world.load_model(out, seed, arm)
        f_te = encode_chunked(model, x)
        s_t = run_history(model, f_te, y)
        s_u = run_history(model, f_te, coin)
        states[f"{arm}/T"] = s_t
        states[f"{arm}/U"] = s_u
        del f_te

        f_tr = encode_chunked(model, x_tr)
        s_tr = run_history(model, f_tr, y_tr)
        del f_tr

        p_t = torch.empty((n_ages, n_te, 12), dtype=torch.float64)
        p_u = torch.empty((n_ages, n_te, 12), dtype=torch.float64)
        coefs, xms, yms, lams, trs = [], [], [], [], []
        for ai in range(n_ages):
            coef, xm, ym, lam, tr = fit_ridge(s_tr[ai, :, :12], z_tr)
            p_t[ai] = predict_ridge(s_t[ai, :, :12], coef, xm, ym)
            p_u[ai] = predict_ridge(s_u[ai, :, :12], coef, xm, ym)
            coefs.append(coef)
            xms.append(xm)
            yms.append(ym)
            lams.append(lam)
            trs.append(tr)
        assert torch.isfinite(p_t).all() and torch.isfinite(p_u).all()
        print("Completed histories and probes",arm,seed,flush=True)

        probe[arm] = p_t
        probe[f"{arm}/U"] = p_u
        fits[arm] = {
            "train_phi": s_tr[:,:,:12].contiguous().clone(),
            "coef": torch.stack(coefs, dim=0),
            "x_mean": torch.stack(xms, dim=0),
            "y_mean": torch.stack(yms, dim=0),
            "lam": torch.tensor(lams, dtype=torch.float64),
            "trace": torch.tensor(trs, dtype=torch.float64),
        }

    stat = {"T": compute_stat(x, y), "U": compute_stat(x, coin)}
    dst = out / f"seed_{seed}" / "source.pt"
    save_exclusive(
        {
            "z": z,
            "x": x,
            "y": y,
            "coin": coin,
            "states": states,
            "stat": stat,
            "probe": probe,
            "fits": fits,
        },
        dst,
    )
    return dst


@torch.inference_mode()
def run_score(out: Path, seed: int) -> Path:
    src = torch.load(out / f"seed_{seed}" / "source.pt", map_location="cpu", weights_only=True)
    z = world.masks("test")
    x, y = world.target(seed)
    if not torch.equal(z, src["z"]):
        raise ValueError("Test masks mismatch between world.masks('test') and source.pt")
    n = z.shape[0]
    n_ages = len(world.AGES)
    hits: dict[str, torch.Tensor] = {}

    for arm in ("B", "C", "M"):
        model = world.load_model(out, seed, arm)
        f = encode_chunked(model, x)
        phi_t = src["states"][f"{arm}/T"][:, :, :12]
        phi_u = src["states"][f"{arm}/U"][:, :, :12]
        phi_x = phi_t.roll(n // 2, 1)
        for cond, phi_all in (("T", phi_t), ("U", phi_u), ("X", phi_x)):
            h = torch.empty((n_ages, n, len(world.KS)), dtype=torch.int16)
            for ai in range(n_ages):
                h[ai] = eval_model_target(model, f, y, phi_all[ai])
            hits[f"{arm}/{cond}"] = h

    st_t = src["stat"]["T"]
    st_u = src["stat"]["U"]
    st_x = st_t.roll(n // 2, 1)
    for cond, st in (("T", st_t), ("U", st_u), ("X", st_x)):
        h = torch.empty((n_ages, n, len(world.KS)), dtype=torch.int16)
        for ai, age in enumerate(world.AGES):
            x_in = x if age == 0 else x * top4_mask(st[ai])[:, None, :]
            h[ai] = eval_h(x_in, y)
        hits[f"H/{cond}"] = h

    dst = out / f"seed_{seed}" / "score.pt"
    save_exclusive({"z": z, "x": x, "y": y, "hits": hits}, dst)
    return dst
