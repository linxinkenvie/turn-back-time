"""Train the original episodic models and evaluate near and independent transfer."""
from __future__ import annotations
import math
import json
import time
from pathlib import Path
import torch
from .model import EVAL_STEPS, LearnerModel, N_SUP, accuracy, make_episodes

def _encode_chunked(model: LearnerModel, x: torch.Tensor, bs: int = 64) -> torch.Tensor:
    return torch.cat([model.encode(x[i:i + bs]) for i in range(0, x.shape[0], bs)], dim=0)


def _run_source(model: LearnerModel, fs, ys, fsq, ysq, bs: int = 64):
    n, write_s = fs.shape[0], model.mode != "fixed"
    Ws, Ss, accs = [], [], []
    for i in range(0, n, bs):
        j = min(i + bs, n)
        W, st = model.init_W(j - i), model.init_state(j - i)
        for t in range(fs.shape[1]):
            W, st, _, _ = model.step(fs[i:j, t], ys[i:j, t], W, st, write_state=write_s)
        Ws.append(W); Ss.append(st); accs.append(accuracy(model.predict(fsq[i:j], W), ysq[i:j]))
    return torch.cat(Ws, 0), torch.cat(Ss, 0), torch.cat(accs, 0)


def _run_target(model: LearnerModel, ft, yt, ftq, ytq, W0, S0, bs: int = 64):
    n, accs, dw0s, max_sdiff = ft.shape[0], {k: [] for k in EVAL_STEPS}, [], 0.0
    for i in range(0, n, bs):
        j = min(i + bs, n)
        W, st = W0[i:j].clone(), S0[i:j].clone()
        st_init = st.clone()
        def score(k):
            w_before = W.clone()
            logits = model.predict(ftq[i:j], W)
            assert torch.isfinite(logits).all()
            if k == 0 and not W.any():
                assert not logits.any()
            accs[k].append(accuracy(logits, ytq[i:j]))
            assert torch.equal(W, w_before) and torch.equal(st, st_init)
        score(0)
        for t in range(ft.shape[1]):
            W, st, dw, _ = model.step(ft[i:j, t], yt[i:j, t], W, st, write_state=False)
            assert torch.equal(st, st_init) and torch.isfinite(W).all()
            if t == 0:
                dw0s.append(dw)
            k = t + 1
            if k in accs:
                score(k)
        max_sdiff = max(max_sdiff, float((st - st_init).abs().max()))
    return {k: torch.cat(v, 0) for k, v in accs.items()}, torch.cat(dw0s, 0), max_sdiff


def train_one(seed: int, mode: str, args, cls=LearnerModel) -> Path:
    run_dir = Path(args.out) / f"seed_{seed}" / mode
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(10000 + seed)
    model = cls(mode=mode)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    g_train = torch.Generator().manual_seed(20000 + seed)
    log_path, t0 = run_dir / "train_log.jsonl", time.time()
    last_m = {}
    with log_path.open("w", encoding="utf-8") as lf:
        for step in range(1, args.steps + 1):
            lr_mult = min(1.0, step / max(1, min(30, args.steps // 10))) * (
                0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.steps)))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_mult
            ep = make_episodes(args.batch, N_SUP, args.train_queries, g_train, include_far=False)
            opt.zero_grad(set_to_none=True)
            loss, m = model.meta_loss(ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            last_m = m
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                rec = dict(seed=seed, mode=mode, step=step, sec=round(time.time() - t0, 2), **m)
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(f"[train] seed={seed} mode={mode:6s} step={step:4d}/{args.steps} "
                      f"loss={m['loss']:.4f} src={m['src_loss']:.4f} k2={m['k2']:.3f} k8={m['k8']:.3f} ({rec['sec']}s)")
    ckpt = run_dir / "ckpt.pt"
    torch.save(dict(state_dict=model.state_dict(), config=model.config, seed=seed, mode=mode,
                    steps=args.steps, batch=args.batch, lr=args.lr, metrics=last_m), ckpt)
    return ckpt


def _load_model(out_dir: Path, seed: int, mode: str) -> LearnerModel:
    ckpt = torch.load(out_dir / f"seed_{seed}" / mode / "ckpt.pt", map_location="cpu", weights_only=True)
    m = LearnerModel(**ckpt["config"])
    m.load_state_dict(ckpt["state_dict"])
    return m.eval().requires_grad_(False)


@torch.no_grad()
def eval_seed(seed: int, args) -> tuple[list[dict], dict]:
    out_dir = Path(args.out)
    g_eval = torch.Generator().manual_seed(90000 + seed)
    ep = make_episodes(args.worlds, N_SUP, args.eval_queries, g_eval, include_far=True)
    models = {m: _load_model(out_dir, seed, m) for m in ("phi", "fixed", "memory")}
    frozen = {k: [p.clone() for p in m.parameters()] for k,m in models.items()}
    rng = torch.get_rng_state()
    masks = {k: ((ep['w_'+k] != 0).long() @ (2**torch.arange(12))).tolist()
             for k in ('src','near','far')}
    assert masks['near'] == masks['src']
    samples = torch.cat([ep[k] for k in ('xs','xsq','xt_near','xtq_near','xt_far','xtq_far')],1)
    assert all(len(set(map(bytes, row.numpy()))) == row.size(0) for row in samples)
    feats, src_out = {}, {}
    for name, mod in models.items():
        x_all = torch.cat([ep["xs"], ep["xsq"], ep["xt_near"], ep["xtq_near"], ep["xt_far"], ep["xtq_far"]], 1)
        q = args.eval_queries
        fs, fsq, ftn, ftqn, ftf, ftqf = _encode_chunked(mod, x_all).split([N_SUP, q, N_SUP, q, N_SUP, q], 1)
        feats[name] = dict(near=(ftn, ep["yt_near"], ftqn, ep["ytq_near"]),
                           far=(ftf, ep["yt_far"], ftqf, ep["ytq_far"]))
        src_out[name] = _run_source(mod, fs, ep["ys"], fsq, ep["ysq"])
    W_phi, S_phi, src_phi = src_out["phi"]
    _, S_fix, src_fix = src_out["fixed"]
    _, S_mem, src_mem = src_out["memory"]
    W0, phi0 = models["phi"].init_W(args.worlds), models["phi"].init_state(args.worlds)
    arm_specs = {
        "transplant": ("phi", W0.clone(), S_phi.clone(), src_phi),
        "cut":        ("phi", W0.clone(), phi0.clone(), src_phi),
        "mismatch":   ("phi", W0.clone(), torch.roll(S_phi, shifts=1, dims=0), src_phi),
        "adult":      ("phi", W_phi.clone(), S_phi.clone(), src_phi),
        "fixed":      ("fixed", W0.clone(), S_fix.clone(), src_fix),
        "memory":     ("memory", W0.clone(), S_mem.clone(), src_mem),
    }
    rows, dw0_store, immut_max = [], {}, 0.0
    for ttype in ("near", "far"):
        dw0_store[ttype] = {}
        for arm, (mname, w_init, s_init, s_acc) in arm_specs.items():
            ft, yt, ftq, ytq = feats[mname][ttype]
            accs, dw0, sdiff = _run_target(models[mname], ft, yt, ftq, ytq, w_init, s_init)
            immut_max = max(immut_max, sdiff)
            dw0_store[ttype][arm] = dw0
            for wi in range(args.worlds):
                rows.append(dict(seed=seed, world=wi, target_type=ttype, arm=arm, src_acc=float(s_acc[wi]),
                                 **{f"mask_{key}": v[wi] for key,v in masks.items()},
                                 **{f"k{k}": float(accs[k][wi]) for k in EVAL_STEPS}))
    reset_w_max = max(float(arm_specs[a][1].abs().max()) for a in ("transplant", "cut", "mismatch", "fixed", "memory"))
    reset_phi_max = float((arm_specs["cut"][2] - phi0).abs().max())
    fixed_chg_max = float((S_fix - models["fixed"].init_state(args.worlds)).abs().max())
    phi_chg = float((S_phi - phi0).flatten(1).norm(dim=-1).mean())
    audit = dict(
        seed=seed, worlds=args.worlds,
        phi_change_frob_mean=phi_chg,
        phi_change_rel=phi_chg / (float(models["phi"].state0.norm()) + 1e-8),
        mem_change_l2_mean=float((S_mem - models["memory"].init_state(args.worlds)).norm(dim=-1).mean()),
        fixed_phi_change_max=fixed_chg_max,
        dw0_l2_diff_near=float((dw0_store["near"]["transplant"] - dw0_store["near"]["cut"]).norm(dim=-1).mean()),
        dw0_max_diff_near=float((dw0_store["near"]["transplant"] - dw0_store["near"]["cut"]).abs().max()),
        dw0_l2_diff_far=float((dw0_store["far"]["transplant"] - dw0_store["far"]["cut"]).norm(dim=-1).mean()),
        dw0_max_diff_far=float((dw0_store["far"]["transplant"] - dw0_store["far"]["cut"]).abs().max()),
        immutability_max_diff=immut_max, reset_w_max=reset_w_max, reset_phi_max=reset_phi_max,
        adult_w_retained_norm=float(W_phi.norm(dim=-1).mean()),
        mismatch_phi_shift_frob=float((arm_specs["mismatch"][2] - S_phi).flatten(1).norm(dim=-1).mean()),
    )
    assert immut_max == 0.0 and reset_w_max == 0.0 and reset_phi_max == 0.0 and fixed_chg_max == 0.0, f"Audit fail: {audit}"
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(p,q) for k,m in models.items() for p,q in zip(m.parameters(),frozen[k]))
    assert all(r["k0"] == .5 for r in rows if r["arm"] != "adult")
    audit.update(queries_read_only=True, zero_reset_logits=True, rng_unchanged=True,
                 params_unchanged=True, unique_inputs_within_world=True, frozen_all_steps=True)
    torch.save(dict(phi0=phi0, phi=S_phi, W=W_phi, memory=S_mem, dw=dw0_store,
                    teachers={k:ep['w_'+k] for k in masks}),
               out_dir / f"seed_{seed}" / "states.pt")
    print(f"[eval] seed={seed} phi_chg={phi_chg:.3f} dw0_diff_near={audit['dw0_l2_diff_near']:.4f} "
          f"immut={immut_max:.1e} reset_w={reset_w_max:.1e} reset_phi={reset_phi_max:.1e}")
    return rows, audit
