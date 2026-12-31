"""ssl_b.py - Phase 3 SSL B wave: image contrastive (Crop36) and video pretext tasks (KITTI-MOTS clips), S check.

    python p3/ssl_b.py --model nnclr
Image (ResNet-18 small variant, as ssl_img.py): simclr_v2 nnclr wmse pirl cmc moco_v3
  Evaluation: linear probe on frozen features (Crop36, 36 classes) vs the same random-init network.
Video (video ViT-Tiny, as ssl_video.py): speednet pacepred rotnet3d cliporder videojigsaw videomoco
  Evaluation: ridge probe of clip speed / yaw rate (test MSE, std units) vs the same random-init network.
Pass: pre-training loss decreased and the probe better than the random-init reference.
Compact Workshop implementations of each method's core objective; deviations in NOTES / result.json.
"""
import argparse
import copy
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, common, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import ResNet, ema, extract, jitter, linear_probe, mlp, rand_theta, ridge_probe, warp  # noqa: E402
from ssl_video import H, T, W, VideoViT, clip_set, to_clip  # noqa: E402

NOTES = {
    "simclr_v2": "SimCLR v2 (Chen et al. 2020b): NT-Xent (tau 0.1) with a 3-layer projection head; Workshop: no "
                 "MoCo memory, no distillation stage",
    "nnclr": "NNCLR (Dwibedi et al. 2021): positive = nearest neighbour of the view-1 embedding in a support queue "
             "(8192), symmetric InfoNCE (tau 0.1), predictor MLP",
    "wmse": "W-MSE (Ermolov et al. 2021): Cholesky whitening of the batch embeddings (dim 64, sub-batches of 128), "
            "MSE between normalised whitened views",
    "pirl": "PIRL (Misra & van der Maaten 2020): invariance between an image and its 3x3 jigsaw (patch "
            "representations concatenated), NCE against a memory bank (momentum 0.5, 4096 negatives), "
            "loss 0.5 / 0.5",
    "cmc": "CMC (Tian et al. 2020): two encoders on two views - intensity and Sobel gradient magnitude (Workshop "
           "substitute for the Lab L / ab split of colour images, the crops are grayscale), cross-view InfoNCE; "
           "probe on the intensity encoder",
    "moco_v3": "MoCo v3 (Chen et al. 2021) ResNet variant: momentum encoder (0.99), predictor, symmetric InfoNCE "
               "(tau 0.2) within the batch, no queue",
    "speednet": "SpeedNet (Benaim et al. 2020): classify normal (stride 1) vs sped-up (stride 2) clips",
    "pacepred": "Pace prediction (Wang et al. 2020): classify the sampling pace 1-4 of the clip",
    "rotnet3d": "3D RotNet (Jing et al. 2018): rotate every frame of the central 64 x 64 crop by 0/90/180/270 "
                "degrees (resized back to 64 x 192), classify the rotation",
    "cliporder": "Clip order prediction (VCOP, Xu et al. 2019): 4 chunks of 2 frames shuffled with one of 24 "
                 "orders, classify the order",
    "videojigsaw": "Video Jigsaw (Ahsan et al. 2019): 2 temporal x 3 spatial pieces shuffled with one of 30 fixed "
                   "permutations (incl. identity), classify the permutation",
    "videomoco": "VideoMoCo (Pan et al. 2021): MoCo (queue 4096, momentum 0.99, tau 0.1) between two clips of the "
                 "same sequence position, the query with randomly dropped frames (Workshop: random temporal "
                 "dropping instead of the adversarial generator)",
}
NOTES.update({   # 12-31 holiday wave: robot / video SSL B on the same clip protocol
    "tcn": "TCN (Sermanet et al. 2018), single-view: triplet loss (margin 0.2, normalised features) - anchor clip, "
           "positive clip shifted by 1 frame, negative clip >= 8 frames away in the same sequence",
    "vip": "VIP (Ma et al. 2023): value-implicit pre-training - V(o; g) = -||phi(o) - phi(g)||, goal = the last "
           "clip of a 24-frame window; loss (1 - gamma) E[-V(o_0; g)] + log E exp(-(r + gamma V(o_t+1; g) - "
           "V(o_t; g))), r = -1, gamma 0.98",
    "coclr": "CoCLR (Han et al. 2020) reduced: RGB encoder and frame-difference encoder (Workshop substitute for "
             "TV-L1 flow); stage 1 (first half): InfoNCE per modality (tau 0.1, queue 2048); stage 2: the RGB "
             "encoder's positives are extended by the 5 nearest queue entries in the frame-difference space "
             "(multi-instance InfoNCE), and vice versa; probe on the RGB encoder",
})
IMG = ("simclr_v2", "nnclr", "wmse", "pirl", "cmc", "moco_v3")


def view(x, dev):
    return jitter(warp(x, rand_theta(len(x), dev, (0.4, 1.0)), (64, 64)))


def nt_xent(a, b, tau):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    z = torch.cat([a, b])
    sim = z @ z.T / tau
    sim.fill_diagonal_(-1e9)
    n = len(a)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(a.device)
    return F.cross_entropy(sim, tgt)


def info_nce(q, k, tau, neg=None):
    q, k = F.normalize(q, dim=1), F.normalize(k, dim=1)
    if neg is None:
        return F.cross_entropy(q @ k.T / tau, torch.arange(len(q), device=q.device))
    pos = (q * k).sum(1, keepdim=True)
    logits = torch.cat([pos, q @ neg.T], 1) / tau
    return F.cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))


def whiten(z):
    z = z - z.mean(0)
    cov = (z.T @ z) / (len(z) - 1) + 1e-3 * torch.eye(z.shape[1], device=z.device)
    L = torch.linalg.cholesky(cov)
    return torch.linalg.solve_triangular(L, z.T, upper=False).T


def sobel(x):
    kx = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]], device=x.device).view(1, 1, 3, 3)
    gx, gy = F.conv2d(x, kx, padding=1), F.conv2d(x, kx.transpose(2, 3), padding=1)
    return (torch.sqrt(gx ** 2 + gy ** 2 + 1e-6) / 2).clamp(0, 2) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=0, help="0 = 128 (image) / 32 (video)")
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"sslb_{m}", "SSL_B", "S-train", a.max_min)
    notes = NOTES[m]
    step = 0

    # ============================================================== image contrastive
    if m in IMG:
        bs = a.bs or 128
        data, _ = common.load_crops(dev)
        xtr, ytr = data["train"]
        xte, yte = data["test"]
        net = ResNet(1).to(dev)
        ref_net = copy.deepcopy(net).eval()
        extra = nn.ModuleDict()
        proj_dim = 64 if m == "wmse" else 128
        extra["proj"] = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 512),
                                      nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, proj_dim)) if m == "simclr_v2" \
            else mlp(512 * (9 if m == "pirl" else 1), 1024, proj_dim)
        if m in ("nnclr", "moco_v3"):
            extra["pred"] = mlp(proj_dim, 1024, proj_dim)
        if m == "pirl":
            extra["proj_img"] = mlp(512, 1024, proj_dim)
        if m == "cmc":
            net2 = ResNet(1).to(dev)
            extra["net2"] = net2
            extra["proj2"] = mlp(512, 1024, proj_dim)
        extra = extra.to(dev)
        enc = lambda x: net(x).mean((2, 3))                                           # noqa: E731
        params = list(net.parameters()) + list(extra.parameters())
        opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-5)
        if m == "moco_v3":
            k_net, k_proj = copy.deepcopy(net), copy.deepcopy(extra["proj"])
        queue = F.normalize(torch.randn(8192, proj_dim, device=dev), dim=1) if m == "nnclr" else None
        bank = F.normalize(torch.randn(len(xtr), proj_dim, device=dev), dim=1) if m == "pirl" else None
        for step in range(a.steps):
            idx = torch.from_numpy(rng.choice(len(xtr), bs, replace=False)).to(dev)
            x = xtr[idx]
            v1, v2 = view(x, dev), view(x, dev)
            if m == "simclr_v2":
                loss = nt_xent(extra["proj"](enc(v1)), extra["proj"](enc(v2)), 0.1)
            elif m == "nnclr":
                z1, z2 = extra["proj"](enc(v1)), extra["proj"](enc(v2))
                p1, p2 = extra["pred"](z1), extra["pred"](z2)
                with torch.no_grad():
                    nn1 = queue[(F.normalize(z1, dim=1) @ queue.T).argmax(1)]
                    nn2 = queue[(F.normalize(z2, dim=1) @ queue.T).argmax(1)]
                loss = 0.5 * (info_nce(nn1, p2, 0.1) + info_nce(nn2, p1, 0.1))
                with torch.no_grad():
                    queue = torch.cat([F.normalize(z1.detach(), dim=1), queue])[:8192]
            elif m == "wmse":
                z = torch.cat([extra["proj"](enc(v1)), extra["proj"](enc(v2))])
                w1, w2 = whiten(z).chunk(2)
                loss = F.mse_loss(F.normalize(w1, dim=1), F.normalize(w2, dim=1)) * 2 * proj_dim
            elif m == "pirl":
                tiles = v2.unfold(2, 21, 21).unfold(3, 21, 21)[:, :, :3, :3]               # N 1 3 3 21 21
                perm = torch.from_numpy(rng.permutation(9)).to(dev)
                tiles = tiles.reshape(len(x), 1, 9, 21, 21)[:, :, perm].transpose(1, 2).reshape(-1, 1, 21, 21)
                ft = net(F.interpolate(tiles, size=32, mode="bilinear", align_corners=False)).mean((2, 3))
                zj = extra["proj"](ft.view(len(x), -1))
                zi = extra["proj_img"](enc(v1))
                neg = bank[torch.from_numpy(rng.choice(len(bank), 4096)).to(dev)]
                mi = bank[idx]
                loss = 0.5 * info_nce(mi, zj, 0.07, neg) + 0.5 * info_nce(mi, zi, 0.07, neg)
                with torch.no_grad():
                    bank[idx] = F.normalize(0.5 * bank[idx] + 0.5 * F.normalize(zi, dim=1), dim=1)
            elif m == "cmc":
                za = extra["proj"](enc(v1))
                zb = extra["proj2"](extra["net2"](sobel(v1)).mean((2, 3)))
                loss = 0.5 * (info_nce(za, zb, 0.07) + info_nce(zb, za, 0.07))
            else:                                                                   # moco_v3
                q1, q2 = extra["pred"](extra["proj"](enc(v1))), extra["pred"](extra["proj"](enc(v2)))
                with torch.no_grad():
                    k1, k2 = k_proj(k_net(v1).mean((2, 3))), k_proj(k_net(v2).mean((2, 3)))
                loss = info_nce(q1, k2, 0.2) + info_nce(q2, k1, 0.2)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            if m == "moco_v3":
                ema(k_net, net, 0.99)
                ema(k_proj, extra["proj"], 0.99)
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()
        acc = linear_probe(extract(net.features, xtr), ytr, extract(net.features, xte), yte, 36)
        ref = linear_probe(extract(ref_net.features, xtr), ytr, extract(ref_net.features, xte), yte, 36)
        conv = loss_decreased(run)
        ok = conv and acc > ref
        reason = "converged, probe above random-init" if ok else ("no loss decrease" if not conv else
                                                                  "probe not above random-init")
        return finish(run, "pass" if ok else "fail", reason, "linear-probe top-1 (36 classes)", acc, ref,
                      notes + f"; {step + 1} steps x {bs} crops")

    # ============================================================== video pretext
    bs = a.bs or 32
    try:
        z = dict(np.load(DATA / "kmots_vid.npz"))
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=notes)
    tr_seq, te_seq = range(0, 16), range(16, 21)
    frames = {k: torch.from_numpy(z[k]).to(dev) for k in z if k.startswith("f_")}
    keys = [f"f_{s_:04d}" for s_ in tr_seq if f"f_{s_:04d}" in frames]

    def clip_at(stride=1, length=T):
        k = keys[int(rng.integers(len(keys)))]
        n = len(frames[k])
        i = int(rng.integers(0, max(1, n - stride * length)))
        idx = torch.clamp(torch.arange(i, i + stride * length, stride, device=dev), max=n - 1)
        return frames[k][idx]

    def clip_from(k, i, length=T):
        n = len(frames[k])
        idx = torch.clamp(torch.arange(i, i + length, device=dev), 0, n - 1)
        return frames[k][idx]

    def batch(fn):
        xs, ys = zip(*[fn() for _ in range(bs)])
        x = to_clip(torch.stack(xs))
        return x, torch.tensor(ys, device=dev)

    perms4 = list(itertools.permutations(range(4)))
    g = np.random.default_rng(777)
    perms6 = [tuple(range(6))] + [tuple(g.permutation(6)) for _ in range(29)]
    n_cls = {"speednet": 2, "pacepred": 4, "rotnet3d": 4, "cliporder": 24, "videojigsaw": 30}.get(m, 0)

    def sample():
        if m == "speednet":
            y = int(rng.integers(2))
            return clip_at(1 + y), y
        if m == "pacepred":
            y = int(rng.integers(4))
            return clip_at(1 + y), y
        c = clip_at()
        if m == "rotnet3d":
            y = int(rng.integers(4))
            sq = c[:, :, W // 2 - H // 2: W // 2 + H // 2]
            sq = torch.rot90(sq, y, dims=(1, 2)).permute(0, 3, 1, 2).float()
            c = F.interpolate(sq, size=(H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            return c.round().clamp(0, 255).to(torch.uint8), y
        if m == "cliporder":
            y = int(rng.integers(24))
            return torch.cat([c[2 * j:2 * j + 2] for j in perms4[y]]), y
        y = int(rng.integers(30))                                                     # videojigsaw
        pieces = [c[4 * t:4 * t + 4, :, 64 * sx:64 * sx + 64] for t in range(2) for sx in range(3)]
        pieces = [pieces[j] for j in perms6[y]]
        rows = [torch.cat(pieces[3 * t:3 * t + 3], 2) for t in range(2)]
        return torch.cat(rows, 0), y

    net = VideoViT().to(dev)
    ref_net = copy.deepcopy(net).eval()
    if m in ("tcn", "vip", "coclr"):
        head = mlp(192, 512, 128).to(dev)
        extra = nn.ModuleList()
        if m == "coclr":
            net2, head2 = VideoViT().to(dev), mlp(192, 512, 128).to(dev)
            k1, k2 = copy.deepcopy(net), copy.deepcopy(net2)
            kh1, kh2 = copy.deepcopy(head), copy.deepcopy(head2)
            extra.extend([net2, head2])
            Q1 = F.normalize(torch.randn(2048, 128, device=dev), dim=1)
            Q2 = F.normalize(torch.randn(2048, 128, device=dev), dim=1)
        params = list(net.parameters()) + list(head.parameters()) + list(extra.parameters())
        opt = torch.optim.AdamW(params, 1.5e-4, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200))

        def diff(u8):                                    # frame-difference "motion" clip, uint8-like range
            d = (u8[:, 1:].float() - u8[:, :-1].float())
            d = torch.cat([d, d[:, -1:]], 1)
            return (d / 2 + 127.5).clamp(0, 255)
        for step in range(a.steps):
            ks = [keys[int(rng.integers(len(keys)))] for _ in range(bs)]
            if m == "tcn":
                A_, P_, N_ = [], [], []
                for k in ks:
                    n = len(frames[k])
                    i = int(rng.integers(0, max(1, n - T - 1)))
                    far = [j for j in range(0, max(1, n - T)) if abs(j - i) >= 8] or [max(0, n - T)]
                    A_.append(clip_from(k, i))
                    P_.append(clip_from(k, i + 1))
                    N_.append(clip_from(k, int(rng.choice(far))))
                za, zp, zn = [F.normalize(head(net(to_clip(torch.stack(c))).mean(1)), dim=1) for c in (A_, P_, N_)]
                loss = F.relu((za - zp).pow(2).sum(1) - (za - zn).pow(2).sum(1) + 0.2).mean()
            elif m == "vip":
                O0, Ot, Ot1, G = [], [], [], []
                for k in ks:
                    n = len(frames[k])
                    s0 = int(rng.integers(0, max(1, n - 24 - T)))
                    t_ = s0 + int(rng.integers(0, 22))
                    O0.append(clip_from(k, s0))
                    Ot.append(clip_from(k, t_))
                    Ot1.append(clip_from(k, t_ + 1))
                    G.append(clip_from(k, s0 + 24))
                e0, et, et1, eg = [head(net(to_clip(torch.stack(c))).mean(1)) for c in (O0, Ot, Ot1, G)]
                V = lambda e: -(e - eg).norm(dim=1)  # noqa: E731
                gam = 0.98
                loss = (1 - gam) * (-V(e0)).mean() + torch.logsumexp(-(-1 + gam * V(et1) - V(et)), 0) \
                    - np.log(len(ks))
            else:                                                                     # coclr
                c1 = torch.stack([clip_at() for _ in range(bs)])
                xa, xb = to_clip(c1), to_clip(c1.flip(3))                              # two views (flip)
                da = to_clip(diff(c1))
                db = to_clip(diff(c1.flip(3)))
                q1 = F.normalize(head(net(xa).mean(1)), dim=1)
                q2 = F.normalize(head2(net2(da).mean(1)), dim=1)
                with torch.no_grad():
                    p1 = F.normalize(kh1(k1(xb).mean(1)), dim=1)
                    p2 = F.normalize(kh2(k2(db).mean(1)), dim=1)
                lab = torch.zeros(bs, dtype=torch.long, device=dev)
                l1 = torch.cat([(q1 * p1).sum(1, keepdim=True), q1 @ Q1.T], 1) / 0.1
                l2 = torch.cat([(q2 * p2).sum(1, keepdim=True), q2 @ Q2.T], 1) / 0.1
                if step < a.steps // 2:
                    loss = F.cross_entropy(l1, lab) + F.cross_entropy(l2, lab)
                else:                                                                  # co-training
                    with torch.no_grad():
                        nn2 = (p2 @ Q2.T).topk(5, 1).indices                           # neighbours by motion
                        nn1 = (p1 @ Q1.T).topk(5, 1).indices                           # neighbours by RGB
                        m1 = torch.zeros_like(l1).scatter_(1, nn2 + 1, 1.0)
                        m1[:, 0] = 1
                        m2 = torch.zeros_like(l2).scatter_(1, nn1 + 1, 1.0)
                        m2[:, 0] = 1
                    mil = lambda lg, mk: -(torch.logsumexp(lg.masked_fill(mk == 0, -1e4), 1)  # noqa: E731
                                           - torch.logsumexp(lg, 1)).mean()
                    loss = mil(l1, m1) + mil(l2, m2)
                with torch.no_grad():
                    Q1 = torch.cat([p1, Q1])[:2048]
                    Q2 = torch.cat([p2, Q2])[:2048]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            sched.step()
            if m == "coclr":
                ema(k1, net, 0.99)
                ema(k2, net2, 0.99)
                ema(kh1, head, 0.99)
                ema(kh2, head2, 0.99)
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
    elif m == "videomoco":
        head = mlp(192, 512, 128).to(dev)
        k_net, k_head = copy.deepcopy(net), copy.deepcopy(head)
        vq = F.normalize(torch.randn(4096, 128, device=dev), dim=1)
    else:
        head = nn.Linear(192, n_cls).to(dev)
    if m not in ("tcn", "vip", "coclr"):
        params = list(net.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, 1.5e-4, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200))
    for step in (range(a.steps) if m not in ("tcn", "vip", "coclr") else []):
        if m == "videomoco":
            base = [clip_at() for _ in range(bs)]
            xk = to_clip(torch.stack(base))
            drop = []
            for c in base:
                keep = torch.from_numpy(np.sort(rng.choice(T, T - 2, replace=False))).to(dev)
                d = c[keep]
                drop.append(torch.cat([d, d[-1:].expand(2, -1, -1, -1)]))
            xq = to_clip(torch.stack(drop))
            q = head(net(xq).mean(1))
            with torch.no_grad():
                k = k_head(k_net(xk).mean(1))
            loss = info_nce(q, k, 0.1, vq)
            with torch.no_grad():
                vq = torch.cat([F.normalize(k, dim=1), vq])[:4096]
        else:
            x, y = batch(sample)
            if rng.random() < 0.5 and m in ("speednet", "pacepred", "cliporder"):
                x = x.flip(-1)
            loss = F.cross_entropy(head(net(x).mean(1)), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        if m == "videomoco":
            ema(k_net, net, 0.99)
            ema(k_head, head, 0.99)
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    net.eval()
    Xa, Ya = clip_set(z, tr_seq, 4)
    Xb, Yb = clip_set(z, te_seq, 4)

    def feats(model, X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                out.append(model.features(to_clip(torch.from_numpy(X[i:i + 64]).to(dev))).float().cpu())
        return torch.cat(out).numpy()
    mse = ridge_probe(feats(net, Xa), Ya, feats(net, Xb), Yb)
    ref = ridge_probe(feats(ref_net, Xa), Ya, feats(ref_net, Xb), Yb)
    conv = loss_decreased(run)
    ok = conv and mse < ref
    reason = "converged, probe below random-init error" if ok else ("no loss decrease" if not conv else
                                                                    "probe not below random-init error")
    finish(run, "pass" if ok else "fail", reason, "clip-probe test MSE (speed, yaw rate; std units)", mse, ref,
           notes + f"; {step + 1} steps x {bs} clips; probe {len(Xa)} / {len(Xb)} clips")


if __name__ == "__main__":
    main()
