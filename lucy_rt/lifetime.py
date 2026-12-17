"""Training under shared input relevance and changing task coefficients."""
from __future__ import annotations
import json
import time
import math
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F
from . import world

STEPS = 1800
BATCH_SIZE = 12
N_HISTORY_TASKS = 6
N_TOTAL_TASKS = N_HISTORY_TASKS + 1
N_SUPPORT = 16
N_QUERY = 8
N_EXAMPLES = N_SUPPORT + N_QUERY
TARGET_KS: tuple[int, ...] = (2, 4, 8, 16)
BASE_LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 30
CLIP_NORM = 1.0
MODEL_SEED_BASE = 10000
LOG_EVERY = 100


def lr_at(step: int, total_steps: int = STEPS) -> float:
    warmup = min(1.0, step / float(WARMUP_STEPS))
    cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps)))
    return BASE_LR * warmup * cosine


def run_life_episode(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    return_states: bool = False,
) -> dict[str, Any]:
    """Backpropagate through six tasks and freeze the learner on the seventh."""
    b = int(x.shape[0])

    f_all = model.encode(x.reshape(b * N_TOTAL_TASKS, N_EXAMPLES, world.DIM)).reshape(
        b, N_TOTAL_TASKS, N_EXAMPLES, -1
    )
    f_sup = f_all[:, :, :N_SUPPORT]
    f_qry = f_all[:, :, N_SUPPORT:]
    y_sup = y[:, :, :N_SUPPORT]
    t_qry = (y[:, :, N_SUPPORT:] > 0.0).float()

    s_state = model.init_state(b)
    hist_losses: list[torch.Tensor] = []
    hist_states: list[torch.Tensor] = []

    for task_idx in range(N_HISTORY_TASKS):
        w_fast = model.init_W(b)
        for step_idx in range(N_SUPPORT):
            w_fast, s_state, _, _ = model.step(
                f_sup[:, task_idx, step_idx],
                y_sup[:, task_idx, step_idx],
                w_fast,
                s_state,
                write_state=True,
            )
        if return_states:
            hist_states.append(s_state)
        logits_h = model.predict(f_qry[:, task_idx], w_fast)
        hist_losses.append(F.binary_cross_entropy_with_logits(logits_h, t_qry[:, task_idx]))

    hist_loss = torch.stack(hist_losses).mean()


    w_fast = model.init_W(b)
    s_frozen = s_state
    target_losses: dict[int, torch.Tensor] = {}
    target_states: list[torch.Tensor] = []
    logits_k16: torch.Tensor | None = None

    for step_idx in range(N_SUPPORT):
        w_fast, s_next, _, _ = model.step(
            f_sup[:, N_HISTORY_TASKS, step_idx],
            y_sup[:, N_HISTORY_TASKS, step_idx],
            w_fast,
            s_frozen,
            write_state=False,
        )
        if return_states:
            target_states.append(s_next)
        k = step_idx + 1
        if k in TARGET_KS:
            logits_t = model.predict(f_qry[:, N_HISTORY_TASKS], w_fast)
            target_losses[k] = F.binary_cross_entropy_with_logits(
                logits_t, t_qry[:, N_HISTORY_TASKS]
            )
            if k == 16:
                logits_k16 = logits_t

    loss = (
        hist_loss
        + target_losses[2]
        + target_losses[4]
        + target_losses[8]
        + target_losses[16]
    ) / 5.0

    assert logits_k16 is not None
    with torch.no_grad():
        target_acc_k16 = ((logits_k16 >= 0.0) == (t_qry[:, N_HISTORY_TASKS] > 0.5)).float().mean()

    out: dict[str, Any] = {
        "loss": loss,
        "hist_loss": hist_loss,
        "hist_losses": hist_losses,
        "target_losses": target_losses,
        "target_acc_k16": target_acc_k16,
    }
    if return_states:
        out["hist_states"] = hist_states
        out["target_states"] = target_states
    return out


def train_life(
    out_dir: Path,
    seed: int,
    steps: int = STEPS,
) -> Path:
    """Train M with labels for classification only. Never expose the coordinate set."""
    seed = int(seed)
    run_dir = Path(out_dir) / f"seed_{seed}" / "M"
    ckpt_path = run_dir / "ckpt.pt"
    log_path = run_dir / "train.jsonl"

    if ckpt_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {ckpt_path}")
    if log_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing log: {log_path}")

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(MODEL_SEED_BASE + seed)

    model = world.V14(mode="B")
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BASE_LR,
        weight_decay=WEIGHT_DECAY,
    )
    train_masks = world.splits()["train"]
    n_train_masks = int(train_masks.shape[0])
    g = world.gen(world.LIFE_TRAIN_SEED_BASE + seed)

    t0 = time.monotonic()
    last_record: dict[str, Any] = {}

    with open(log_path, "x", encoding="utf-8") as log_f:
        for step in range(1, steps + 1):
            idx = torch.randint(0, n_train_masks, (BATCH_SIZE,), generator=g)
            z = train_masks[idx]
            _, x, y = world.draw(z, N_TOTAL_TASKS, N_EXAMPLES, g)

            optimizer.zero_grad(set_to_none=True)
            ep = run_life_episode(model, x, y)
            loss = ep["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=CLIP_NORM,
                error_if_nonfinite=True,
            )

            lr = lr_at(step, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()

            if step == 1 or step % LOG_EVERY == 0:
                rec = {
                    "step": step,
                    "lr": lr,
                    "loss": float(loss.item()),
                    "hist_loss": float(ep["hist_loss"].item()),
                    "target_k2": float(ep["target_losses"][2].item()),
                    "target_k4": float(ep["target_losses"][4].item()),
                    "target_k8": float(ep["target_losses"][8].item()),
                    "target_k16": float(ep["target_losses"][16].item()),
                    "target_acc_k16": float(ep["target_acc_k16"].item()),
                    "grad_norm": float(grad_norm.item()),
                    "elapsed_sec": round(time.monotonic() - t0, 3),
                }
                last_record = rec
                log_f.write(json.dumps(rec, sort_keys=True) + "\n")
                log_f.flush()

    config = {
        "mode": "B",
        "arm": "M",
        "seed": seed,
        "steps": steps,
        "batch_size": BATCH_SIZE,
        "n_history_tasks": N_HISTORY_TASKS,
        "n_support": N_SUPPORT,
        "n_query": N_QUERY,
        "target_ks": list(TARGET_KS),
        "base_lr": BASE_LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": WARMUP_STEPS,
        "clip_norm": CLIP_NORM,
        "model_seed": MODEL_SEED_BASE + seed,
        "data_seed": world.LIFE_TRAIN_SEED_BASE + seed,
    }
    ckpt = {
        "config": config,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "seed": seed,
        "steps": steps,
    }
    world.save_torch_exclusive(ckpt_path, ckpt)

    total_sec = time.monotonic() - t0
    print(
        f"[seed={seed}] done steps={steps} elapsed={total_sec:.2f}s "
        f"loss={last_record.get('loss', float('nan')):.4f} "
        f"target_k16={last_record.get('target_k16', float('nan')):.4f} "
        f"ckpt={ckpt_path}",
        flush=True,
    )
    return ckpt_path
