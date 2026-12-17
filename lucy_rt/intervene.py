"""V15b. Change the input or the probe-readable part of a frozen matrix."""
from __future__ import annotations
import math
from pathlib import Path
from typing import Any
import torch

MODELS: tuple[str, ...] = ("B", "C", "M")
EDITS: tuple[str, ...] = ("erase", "repair", "repairX")
DEFAULT_SEEDS: tuple[int, ...] = (131, 257, 389)

N_SAMPLES = 480
N_SLOTS = 12
N_ACTIVE = 4
ROLL_SHIFT = 240
FLAT_DIM = N_SLOTS * N_SLOTS

SVD_REL_CUTOFF = 1e-10
EXPECTED_RANK = 11
PROBE_MATCH_TOL = 1e-8
FP64_RESIDUAL_TOL = 1e-10
FP32_RESIDUAL_TOL = 1e-4
NORM_ABS_TOL = 1e-4
NORM_REL_TOL = 1e-3
DEG_EPS = 1e-12


def center_scores(scores: torch.Tensor) -> torch.Tensor:
    return scores - scores.mean(dim=-1, keepdim=True)


def stable_desc_sort(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.sort(scores, dim=-1, descending=True, stable=True)


def topk_mask(scores: torch.Tensor, k: int = N_ACTIVE) -> torch.Tensor:
    _, idx = stable_desc_sort(scores)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, idx[:, :k], True)
    return mask


def vector_angle(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xn = x.norm(dim=-1)
    yn = y.norm(dim=-1)
    valid = (xn > 0.0) & (yn > 0.0)
    u = torch.where(valid.unsqueeze(-1), x / torch.clamp(xn, min=1e-30).unsqueeze(-1), torch.zeros_like(x))
    v = torch.where(valid.unsqueeze(-1), y / torch.clamp(yn, min=1e-30).unsqueeze(-1), torch.zeros_like(y))
    ang = 2.0 * torch.atan2((u - v).norm(dim=-1), (u + v).norm(dim=-1))
    return torch.where(valid, ang, torch.zeros_like(ang))


def build_dose_masks(z_bool: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    """Use nested sets with exactly zero to four relevant coordinates."""
    g = torch.Generator(device="cpu").manual_seed(2520000 + seed)
    u = torch.rand((N_SAMPLES, N_SLOTS), dtype=torch.float32, generator=g)

    inf = torch.tensor(float("inf"), dtype=torch.float32)
    u_act = torch.where(z_bool, u, inf)
    u_inact = torch.where(~z_bool, u, inf)
    act_order = torch.sort(u_act, dim=-1, descending=False, stable=True).indices[:, :N_ACTIVE]
    inact_order = torch.sort(u_inact, dim=-1, descending=False, stable=True).indices[:, : N_SLOTS - N_ACTIVE]

    out: dict[str, torch.Tensor] = {}
    for d in range(N_ACTIVE + 1):
        m = torch.zeros((N_SAMPLES, N_SLOTS), dtype=torch.float32)
        if d > 0:
            m.scatter_(1, act_order[:, :d], 1.0)
        if N_ACTIVE - d > 0:
            m.scatter_(1, inact_order[:, : N_ACTIVE - d], 1.0)
        out[f"d{d}"] = m
    return out


def build_model_masks(
    z_f32: torch.Tensor,
    scores_fp64: torch.Tensor,
    dose_masks: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    hard_bool = topk_mask(scores_fp64, N_ACTIVE)
    hard = hard_bool.to(torch.float32)
    hard_x = hard.roll(ROLL_SHIFT, dims=0)
    scale = math.sqrt(2.0)
    soft = (torch.where(hard_bool, 1.0, 0.5) * scale).to(torch.float32)
    soft_x = soft.roll(ROLL_SHIFT, dims=0)

    masks: dict[str, torch.Tensor] = {
        "native": torch.ones((N_SAMPLES, N_SLOTS), dtype=torch.float32),
        "oracle": z_f32.clone(),
        "wrong": z_f32.roll(ROLL_SHIFT, dims=0),
        "hard": hard,
        "hardX": hard_x,
        "soft": soft,
        "softX": soft_x,
    }
    for d in range(N_ACTIVE + 1):
        key = f"d{d}"
        masks[key] = dose_masks[key].clone()
    return masks


def fit_centered_subspace(coef: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove the common score offset and decompose the 11 independent directions."""
    A = coef - coef.mean(dim=1, keepdim=True)
    U_full, S, Vh_full = torch.linalg.svd(A, full_matrices=False)
    assert torch.isfinite(S).all() and S[0].item() > 0.0
    rank = int((S > SVD_REL_CUTOFF * S[0]).sum().item())
    assert rank == EXPECTED_RANK

    U = U_full[:, :EXPECTED_RANK]
    S_r = S[:EXPECTED_RANK]
    Vh_r = Vh_full[:EXPECTED_RANK, :]

    A_pinv = (Vh_r.T / S_r.unsqueeze(0)) @ U.T  # [12, 144]
    return U, S, A_pinv, A


def compute_repair(
    x: torch.Tensor,
    scores: torch.Tensor,
    target_bool: torch.Tensor,
    A_pinv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder scores while preserving their multiset. Use the minimum-norm displacement."""
    sorted_vals, _ = stable_desc_sort(scores)
    ninf = torch.tensor(-float("inf"), dtype=torch.float64)
    act_order = stable_desc_sort(torch.where(target_bool, scores, ninf))[1][:, :N_ACTIVE]
    inact_order = stable_desc_sort(torch.where(~target_bool, scores, ninf))[1][:, : N_SLOTS - N_ACTIVE]

    target_scores = torch.empty_like(scores)
    target_scores.scatter_(1, act_order, sorted_vals[:, :N_ACTIVE])
    target_scores.scatter_(1, inact_order, sorted_vals[:, N_ACTIVE:])

    delta_s = target_scores - scores
    unchanged = (delta_s == 0.0).all(dim=-1)
    delta_sc = center_scores(delta_s)
    delta_x = delta_sc @ A_pinv
    delta_x = torch.where(unchanged.unsqueeze(-1), torch.zeros_like(delta_x), delta_x)
    return x + delta_x, delta_x, target_scores


def make_null_control(
    x: torch.Tensor,
    delta: torch.Tensor,
    U: torch.Tensor,
    ctrl_seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Match displacement length and angle while keeping centered probe scores fixed."""
    g = torch.Generator(device="cpu").manual_seed(ctrl_seed)
    r = torch.randn(x.shape, dtype=torch.float64, generator=g)

    d = delta.norm(dim=-1)
    p = (x * delta).sum(dim=-1)
    zero_mask = d == 0.0


    N = x - (x @ U) @ U.T
    N = N - (N @ U) @ U.T
    n_norm = N.norm(dim=-1)
    n_deg = n_norm <= DEG_EPS
    n_safe = torch.where(n_deg, torch.ones_like(n_norm), n_norm)
    n_hat = torch.where(n_deg.unsqueeze(-1), torch.zeros_like(N), N / n_safe.unsqueeze(-1))


    r_orth = r - (r @ U) @ U.T
    r_orth = r_orth - (r_orth * n_hat).sum(dim=-1, keepdim=True) * n_hat
    r_orth = r_orth - (r_orth @ U) @ U.T
    r_orth = r_orth - (r_orth * n_hat).sum(dim=-1, keepdim=True) * n_hat
    r_norm = r_orth.norm(dim=-1)
    r_deg = r_norm <= DEG_EPS
    r_safe = torch.where(r_deg, torch.ones_like(r_norm), r_norm)
    q_hat = torch.where(r_deg.unsqueeze(-1), torch.zeros_like(r_orth), r_orth / r_safe.unsqueeze(-1))

    alpha_raw = torch.where(n_deg, torch.zeros_like(p), p / n_safe)
    clipped = (~zero_mask) & (~n_deg) & (alpha_raw.abs() > d * (1.0 + 1e-12))
    n_infeasible = (~zero_mask) & n_deg & (p.abs() > DEG_EPS * torch.clamp(d, min=1.0))

    alpha = torch.clamp(alpha_raw, min=-d, max=d)
    alpha = torch.where(zero_mask | n_deg, torch.zeros_like(alpha), alpha)
    beta = torch.sqrt(torch.clamp(d * d - alpha * alpha, min=0.0))
    beta = torch.where(zero_mask, torch.zeros_like(beta), beta)

    need_q = (~zero_mask) & (beta > DEG_EPS * torch.clamp(d, min=1.0))
    r_deg_used = need_q & r_deg

    delta_null = alpha.unsqueeze(-1) * n_hat + beta.unsqueeze(-1) * q_hat
    delta_null = torch.where(zero_mask.unsqueeze(-1), torch.zeros_like(delta_null), delta_null)
    feasible = ~(clipped | n_infeasible | r_deg_used)

    meta = {
        "ctrl_seed": ctrl_seed,
        "feasible": feasible,
        "clipped": clipped,
        "n_degenerate": (~zero_mask) & n_deg,
        "r_orth_degenerate": r_deg_used,
        "n_norm": n_norm,
    }
    return delta_null, meta


def audit_phi_arm(
    *,
    arm_name: str,
    phi_f32: torch.Tensor,
    x_fp64: torch.Tensor,
    x_native: torch.Tensor,
    phi_native_f32: torch.Tensor,
    coef: torch.Tensor,
    x_mean: torch.Tensor,
    y_mean: torch.Tensor,
    intended_raw: torch.Tensor,
    intended_centered: torch.Tensor,
    z_bool: torch.Tensor,
    target_bool: torch.Tensor,
    native_centered: torch.Tensor,
    native_raw: torch.Tensor,
    paired_edit_name: str | None = None,
    paired_delta_fp64: torch.Tensor | None = None,
    paired_delta_actual: torch.Tensor | None = None,
    null_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify geometry after casting the edited state back to float32."""
    assert phi_f32.dtype == torch.float32 and phi_f32.shape == (N_SAMPLES, N_SLOTS, N_SLOTS)
    assert torch.isfinite(phi_f32).all()

    x_actual = phi_f32.reshape(N_SAMPLES, FLAT_DIM).to(torch.float64)
    raw = (x_actual - x_mean) @ coef + y_mean
    centered = center_scores(raw)
    assert torch.isfinite(raw).all() and torch.isfinite(centered).all()

    raw_fp64 = (x_fp64 - x_mean) @ coef + y_mean
    centered_fp64 = center_scores(raw_fp64)
    fp64_res = (centered_fp64 - intended_centered).abs().max().item()
    assert fp64_res <= FP64_RESIDUAL_TOL

    centered_res = centered - intended_centered
    row_max_res = centered_res.abs().max(dim=-1).values
    max_centered_res = float(row_max_res.max().item())
    assert max_centered_res <= FP32_RESIDUAL_TOL

    pred = topk_mask(raw, N_ACTIVE)
    recall_true = (pred & z_bool).sum(dim=-1).to(torch.float64) / float(N_ACTIVE)
    exact_true = (pred == z_bool).all(dim=-1)
    recall_target = (pred & target_bool).sum(dim=-1).to(torch.float64) / float(N_ACTIVE)
    exact_target = (pred == target_bool).all(dim=-1)

    s_sorted, _ = stable_desc_sort(raw)
    any_ties = (s_sorted[:, :-1] == s_sorted[:, 1:]).any(dim=-1)
    boundary_ties = s_sorted[:, N_ACTIVE - 1] == s_sorted[:, N_ACTIVE]
    top4_gap = s_sorted[:, N_ACTIVE - 1] - s_sorted[:, N_ACTIVE]

    delta_actual = x_actual - x_native
    delta_fp64 = x_fp64 - x_native
    norm = x_actual.norm(dim=-1)
    x_native_norm = x_native.norm(dim=-1)
    delta_norm = delta_actual.norm(dim=-1)
    delta_norm_fp64 = delta_fp64.norm(dim=-1)
    zero_delta = delta_norm_fp64 == 0.0
    if zero_delta.any():
        assert torch.equal(phi_f32[zero_delta], phi_native_f32[zero_delta])

    norm_abs_err = (delta_norm - delta_norm_fp64).abs()
    norm_rel_err = torch.where(
        zero_delta,
        torch.zeros_like(norm_abs_err),
        norm_abs_err / torch.clamp(delta_norm_fp64, min=1e-30),
    )
    assert (norm_abs_err <= NORM_ABS_TOL + NORM_REL_TOL * delta_norm_fp64).all()

    dot_native = (x_native * delta_actual).sum(dim=-1)
    ang = vector_angle(x_native, x_actual)

    diag: dict[str, Any] = {
        "raw_scores": raw,
        "centered_scores": centered,
        "intended_raw_scores": intended_raw,
        "intended_centered_scores": intended_centered,
        "row_max_centered_residual": row_max_res,
        "max_centered_residual": max_centered_res,
        "max_fp64_centered_residual": float(fp64_res),
        "recall_true": recall_true,
        "exact_true": exact_true,
        "recall_target": recall_target,
        "exact_target": exact_target,
        "norm": norm,
        "delta_norm": delta_norm,
        "delta_norm_fp64": delta_norm_fp64,
        "edit_norm_abs_err": norm_abs_err,
        "edit_norm_rel_err": norm_rel_err,
        "max_edit_norm_abs_err": float(norm_abs_err.max().item()),
        "max_edit_norm_rel_err": float(norm_rel_err.max().item()),
        "dot_with_native": dot_native,
        "angle": ang,
        "zero_delta": zero_delta,
        "any_ties": any_ties,
        "boundary_ties": boundary_ties,
        "min_top4_gap": float(top4_gap.min().item()),
    }

    if null_meta is not None:
        assert paired_edit_name is not None and paired_delta_fp64 is not None and paired_delta_actual is not None
        edit_dn = paired_delta_actual.norm(dim=-1)
        edit_dn_fp64 = paired_delta_fp64.norm(dim=-1)
        ctrl_norm_mis = (delta_norm - edit_dn).abs()
        ctrl_norm_rel_mis = torch.where(
            edit_dn == 0.0,
            torch.zeros_like(ctrl_norm_mis),
            ctrl_norm_mis / torch.clamp(edit_dn, min=1e-30),
        )
        ctrl_norm_mis_fp64 = (delta_norm_fp64 - edit_dn_fp64).abs()
        assert (ctrl_norm_mis_fp64 <= FP64_RESIDUAL_TOL * (1.0 + edit_dn_fp64)).all()
        assert (ctrl_norm_mis <= NORM_ABS_TOL + NORM_REL_TOL * edit_dn).all()

        edit_dot = (x_native * paired_delta_actual).sum(dim=-1)
        edit_dot_fp64 = (x_native * paired_delta_fp64).sum(dim=-1)
        ctrl_dot_fp64 = (x_native * delta_fp64).sum(dim=-1)
        ctrl_dot_mis = (dot_native - edit_dot).abs()
        ctrl_dot_mis_fp64 = (ctrl_dot_fp64 - edit_dot_fp64).abs()

        feasible = null_meta["feasible"]
        if feasible.any():
            f_tol64 = FP64_RESIDUAL_TOL * (1.0 + x_native_norm[feasible] * edit_dn_fp64[feasible])
            assert (ctrl_dot_mis_fp64[feasible] <= f_tol64).all()
            f_tol32 = NORM_ABS_TOL * (1.0 + x_native_norm[feasible]) + NORM_REL_TOL * (
                x_native_norm[feasible] * edit_dn[feasible]
            )
            assert (ctrl_dot_mis[feasible] <= f_tol32).all()

        null_drift = (centered - native_centered).abs().max(dim=-1).values
        max_null_drift = float(null_drift.max().item())
        assert max_null_drift <= FP32_RESIDUAL_TOL
        null_raw_drift = (raw - native_raw).abs().max(dim=-1).values

        diag.update(
            {
                "paired_edit": paired_edit_name,
                "ctrl_seed": int(null_meta["ctrl_seed"]),
                "feasible": feasible,
                "clipped": null_meta["clipped"],
                "n_degenerate": null_meta["n_degenerate"],
                "r_orth_degenerate": null_meta["r_orth_degenerate"],
                "control_norm_mismatch": ctrl_norm_mis,
                "control_norm_rel_mismatch": ctrl_norm_rel_mis,
                "control_dot_mismatch": ctrl_dot_mis,
                "control_dot_mismatch_fp64": ctrl_dot_mis_fp64,
                "null_score_drift": null_drift,
                "max_null_score_drift": max_null_drift,
                "null_raw_score_drift": null_raw_drift,
                "max_null_raw_score_drift": float(null_raw_drift.max().item()),
            }
        )
    return diag


def validate_masks(masks_all: dict[str, dict[str, torch.Tensor]], z_f32: torch.Tensor) -> None:
    wrong = z_f32.roll(ROLL_SHIFT, dims=0)
    z_bool = z_f32 > 0.5
    ref_dose = {f"d{d}": masks_all[MODELS[0]][f"d{d}"] for d in range(N_ACTIVE + 1)}

    for m_name in MODELS:
        ms = masks_all[m_name]
        for k, t in ms.items():
            assert t.dtype == torch.float32 and t.shape == (N_SAMPLES, N_SLOTS)
            assert torch.isfinite(t).all()
        assert torch.equal(ms["native"], torch.ones_like(z_f32))
        assert torch.equal(ms["oracle"], z_f32)
        assert torch.equal(ms["wrong"], wrong)
        for k in ("hard", "hardX", "d0", "d1", "d2", "d3", "d4"):
            t = ms[k]
            assert ((t == 0.0) | (t == 1.0)).all() and (t.sum(dim=-1) == N_ACTIVE).all()
        assert torch.equal(ms["d4"], z_f32)
        for d in range(N_ACTIVE + 1):
            cur = ms[f"d{d}"]
            assert torch.equal(cur, ref_dose[f'd{d}'])
            assert ((cur > 0.5) & z_bool).sum(dim=-1).eq(d).all()
            if d > 0:
                prev = ms[f"d{d - 1}"]
                assert (prev * z_f32 <= cur * z_f32).all()
                assert (cur * (1.0 - z_f32) <= prev * (1.0 - z_f32)).all()


def save_exclusive(payload: dict[str, Any], out_path: Path) -> None:
    """Write once and reject collisions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("xb") as f:
        try:
            torch.save(payload, f)
        except Exception:
            out_path.unlink(missing_ok=True)
            raise


@torch.inference_mode()
def run_seed(out_dir: Path, seed: int, old_dir: Path) -> Path:
    """Construct input masks and state interventions without reading any target queries."""

    out_path = out_dir / f"seed_{seed}" / "interventions.pt"
    if out_path.exists():
        raise FileExistsError(f"Output already exists: {out_path}")

    src_path = old_dir / f"seed_{seed}" / "source.pt"
    src = torch.load(src_path, weights_only=True, map_location="cpu")


    z_f32 = src["z"].to(torch.float32).contiguous()
    assert z_f32.shape == (N_SAMPLES, N_SLOTS) and torch.isfinite(z_f32).all()
    assert ((z_f32 == 0.0) | (z_f32 == 1.0)).all() and (z_f32.sum(dim=-1) == N_ACTIVE).all()
    z_bool = z_f32 > 0.5
    wrong_bool = z_bool.roll(ROLL_SHIFT, dims=0)

    dose_masks = build_dose_masks(z_bool, seed)
    masks_all: dict[str, dict[str, torch.Tensor]] = {}
    phi_all: dict[str, dict[str, torch.Tensor]] = {}
    diagnostics_all: dict[str, dict[str, Any]] = {}

    for m_idx, model in enumerate(MODELS):
        st = src["states"][f"{model}/T"]
        assert st.ndim == 4 and st.shape[1] == N_SAMPLES and st.shape[2] >= N_SLOTS and st.shape[3] == N_SLOTS
        phi_native_f32 = st[-1, :, :N_SLOTS, :].to(torch.float32).contiguous()
        assert torch.isfinite(phi_native_f32).all()

        fit = src["fits"][model]
        coef = fit["coef"][-1].to(torch.float64)
        x_mean = fit["x_mean"][-1].to(torch.float64)
        y_mean = fit["y_mean"][-1].to(torch.float64)
        probe_ref = src["probe"][model][-1].to(torch.float64)
        assert coef.shape == (FLAT_DIM, N_SLOTS) and x_mean.shape == (FLAT_DIM,) and y_mean.shape == (N_SLOTS,)
        assert probe_ref.shape == (N_SAMPLES, N_SLOTS)
        assert all(torch.isfinite(t).all() for t in (coef, x_mean, y_mean, probe_ref))

        x_native = phi_native_f32.reshape(N_SAMPLES, FLAT_DIM).to(torch.float64)
        scores_native = (x_native - x_mean) @ coef + y_mean
        probe_diff = float((scores_native - probe_ref).abs().max().item())
        assert probe_diff <= PROBE_MATCH_TOL
        native_centered = center_scores(scores_native)

        masks_all[model] = build_model_masks(z_f32, scores_native, dose_masks)
        U, S, A_pinv, _ = fit_centered_subspace(coef)


        delta_erase = -((x_native - x_mean) @ U) @ U.T
        x_erase = x_native + delta_erase
        erase_raw_intended = (x_erase - x_mean) @ coef + y_mean
        erase_centered_intended = center_scores(y_mean).unsqueeze(0).expand(N_SAMPLES, N_SLOTS)

        x_repair, delta_repair, repair_raw_intended = compute_repair(x_native, scores_native, z_bool, A_pinv)
        x_repair_x, delta_repair_x, repair_x_raw_intended = compute_repair(x_native, scores_native, wrong_bool, A_pinv)

        edit_specs = {
            "erase": (x_erase, delta_erase, erase_raw_intended, erase_centered_intended, z_bool),
            "repair": (x_repair, delta_repair, repair_raw_intended, center_scores(repair_raw_intended), z_bool),
            "repairX": (x_repair_x, delta_repair_x, repair_x_raw_intended, center_scores(repair_x_raw_intended), wrong_bool),
        }

        phi_m: dict[str, torch.Tensor] = {"native": phi_native_f32}
        arms_diag: dict[str, Any] = {}
        arms_diag["native"] = audit_phi_arm(
            arm_name=f"{model}/native",
            phi_f32=phi_native_f32,
            x_fp64=x_native,
            x_native=x_native,
            phi_native_f32=phi_native_f32,
            coef=coef,
            x_mean=x_mean,
            y_mean=y_mean,
            intended_raw=scores_native,
            intended_centered=native_centered,
            z_bool=z_bool,
            target_bool=z_bool,
            native_centered=native_centered,
            native_raw=scores_native,
        )

        for e_idx, edit_name in enumerate(EDITS):
            x_ed, delta_ed, int_raw, int_cent, tgt_bool = edit_specs[edit_name]
            phi_ed_f32 = x_ed.reshape(N_SAMPLES, N_SLOTS, N_SLOTS).to(torch.float32).contiguous()
            phi_m[edit_name] = phi_ed_f32
            arms_diag[edit_name] = audit_phi_arm(
                arm_name=f"{model}/{edit_name}",
                phi_f32=phi_ed_f32,
                x_fp64=x_ed,
                x_native=x_native,
                phi_native_f32=phi_native_f32,
                coef=coef,
                x_mean=x_mean,
                y_mean=y_mean,
                intended_raw=int_raw,
                intended_centered=int_cent,
                z_bool=z_bool,
                target_bool=tgt_bool,
                native_centered=native_centered,
                native_raw=scores_native,
            )

            ctrl_name = f"null_{edit_name}"
            ctrl_seed = 2530000 + seed + 10000 * m_idx + 1000 * e_idx
            delta_null, null_meta = make_null_control(x_native, delta_ed, U, ctrl_seed)
            assert float((delta_null @ U).abs().max().item()) <= FP64_RESIDUAL_TOL * (
                1.0 + float(delta_null.norm(dim=-1).max().item())
            )
            x_null = x_native + delta_null
            phi_null_f32 = x_null.reshape(N_SAMPLES, N_SLOTS, N_SLOTS).to(torch.float32).contiguous()
            phi_m[ctrl_name] = phi_null_f32

            null_raw_intended = (x_null - x_mean) @ coef + y_mean
            delta_ed_actual = phi_ed_f32.reshape(N_SAMPLES, FLAT_DIM).to(torch.float64) - x_native
            arms_diag[ctrl_name] = audit_phi_arm(
                arm_name=f"{model}/{ctrl_name}",
                phi_f32=phi_null_f32,
                x_fp64=x_null,
                x_native=x_native,
                phi_native_f32=phi_native_f32,
                coef=coef,
                x_mean=x_mean,
                y_mean=y_mean,
                intended_raw=null_raw_intended,
                intended_centered=native_centered,
                z_bool=z_bool,
                target_bool=tgt_bool,
                native_centered=native_centered,
                native_raw=scores_native,
                paired_edit_name=edit_name,
                paired_delta_fp64=delta_ed,
                paired_delta_actual=delta_ed_actual,
                null_meta=null_meta,
            )

        phi_all[model] = phi_m
        ties_summary = {
            "native_any_tie_rows": int(arms_diag["native"]["any_ties"].sum().item()),
            "native_boundary_tie_rows": int(arms_diag["native"]["boundary_ties"].sum().item()),
            "native_min_top4_gap": arms_diag["native"]["min_top4_gap"],
            "zero_delta_rows": {k: int(arms_diag[k]["zero_delta"].sum().item()) for k in EDITS},
            "arm_boundary_tie_rows": {k: int(arms_diag[k]["boundary_ties"].sum().item()) for k in arms_diag},
            "null_clipped_rows": {f"null_{k}": int(arms_diag[f"null_{k}"]["clipped"].sum().item()) for k in EDITS},
            "null_infeasible_rows": {f"null_{k}": int((~arms_diag[f"null_{k}"]["feasible"]).sum().item()) for k in EDITS},
            "null_n_degenerate_rows": {
                f"null_{k}": int(arms_diag[f"null_{k}"]["n_degenerate"].sum().item()) for k in EDITS
            },
            "null_r_orth_degenerate_rows": {
                f"null_{k}": int(arms_diag[f"null_{k}"]["r_orth_degenerate"].sum().item()) for k in EDITS
            },
        }
        diagnostics_all[model] = {
            "seed": seed,
            "probe_max_abs_diff": probe_diff,
            "svd_singular_values": S,
            "svd_rank": EXPECTED_RANK,
            "svd_rel_cutoff": SVD_REL_CUTOFF,
            "svd_cond_rank11": float((S[0] / S[EXPECTED_RANK - 1]).item()),
            "ties_and_degeneracies": ties_summary,
            "arms": arms_diag,
        }

    validate_masks(masks_all, z_f32)
    payload = {
        "z": z_f32,
        "masks": masks_all,
        "phi": phi_all,
        "diagnostics": diagnostics_all,
    }
    save_exclusive(payload, out_path)
    return out_path
