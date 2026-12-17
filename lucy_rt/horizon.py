"""V14 free trajectories, with the state norm restoration control."""
from pathlib import Path
import torch
from .model import LearnerModel
from .writers import V14
from .export import GRID, load
from .evaluate import encode_chunked, eval_model_target, save_exclusive


def _draw(n, length, seed):
    g = torch.Generator().manual_seed(seed)
    indices = torch.rand(n,12,generator=g).argsort(1)[:,:4]
    w = torch.zeros(n,12).scatter_(1,indices,1.) * torch.randn(n,12,generator=g)
    x = torch.randn(n,length,12,generator=g)
    y = torch.where(torch.einsum("btd,bd->bt", x, w) >= 0, 1., -1.)
    return x,y


def _model(root, s, a):
    path = root / ("v13" if a == "A" else "v14") / f"seed_{s}"
    ck = load(path / ("phi" if a == "A" else a) / "ckpt.pt")
    net = (LearnerModel if a == "A" else V14)(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def write(root, s, a, *, n=512, length=1024):
    if length < 16:
        raise ValueError("A trajectory needs at least 16 source observations")
    model = _model(root, s, a)
    x,y = _draw(n, length, 710000+s)
    coin = torch.randint(0, 2, y.shape, generator=torch.Generator().manual_seed(720000+s)).float()*2-1
    f = encode_chunked(model, x)
    initial = model.init_state(1)[0,:12].clone()
    matrices = {"I":initial, "O":torch.zeros_like(initial)}
    for drive,labels in (("T",y),("U",coin),("Zf",torch.zeros_like(y))):
        w = model.init_W(n)
        state = model.init_state(n)
        times = set(GRID if drive=="T" else (16,length)) | {length}
        for t in range(length+1):
            if t in times:
                matrices[f"F_{drive}_{t}_raw"] = state[:,:12].double().mean(0).float()
            if t < length:
                feat = f[:,t] if drive!="Zf" else torch.zeros_like(f[:,t])
                w, state, _, _ = model.step(feat, labels[:,t], w, state, write_state=True)
                assert torch.isfinite(state).all() and torch.isfinite(w).all()
    late = matrices[f"F_T_{length}_raw"].double()
    early = matrices["F_T_16_raw"].double()
    assert min(late.norm(),early.norm()) > 1.e-12
    matrices["T_LE"] = (late/late.norm()*early.norm()).float()
    save_exclusive(matrices, root / "v14" / f"seed_{s}" / a / "matrices.pt")


@torch.inference_mode()
def evaluate(root, s, a, n=1024):
    model = _model(root, s, a)
    folder = root / "v14" / f"seed_{s}" / a
    mats = load(folder/"matrices.pt")
    x,y = _draw(n, 144, 810000+s)
    features = encode_chunked(model,x)
    hits = {k:eval_model_target(model, features, y, m.expand(n,-1,-1).clone())
            for k,m in mats.items()}
    save_exclusive({"hits":hits},folder/"blind.pt")
