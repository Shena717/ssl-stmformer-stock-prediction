from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M
import compare_ms as CM
from compare_sup_ssl import build_shared
from ssl_stmformer.data import make_loaders
from ssl_stmformer.utils import set_seed

OUT = ROOT / "results" / "diag_crash_out.txt"
_lines = []


def log(msg):
    s = str(msg)
    _lines.append(s)
    print(s)


def grad_global_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def param_global_norm(model):
    total = 0.0
    for p in model.parameters():
        total += p.data.norm(2).item() ** 2
    return total ** 0.5


def run(seed, epochs=40, tag_ms=True):
    log(f"\n{'='*70}")
    log(f"seed={seed} group={'ms_gate' if tag_ms else 'single'}")
    log(f"{'='*70}")
    base_cfg, base_dir = M._load_config(str(ROOT / "configs" / "stock24_best.yaml"))
    splits, m_cfg, lap, hop, dtw = build_shared(base_cfg, base_dir)
    name = "ms_gate" if tag_ms else "single"
    cfg, cfg_dir = CM.load_group_cfg(name)
    set_seed(seed)
    model, m_cfg2 = M._build_model(cfg, splits)
    model.set_static_masks(hop, dtw_mask=dtw)
    device = torch.device("cpu")
    model = model.to(device)
    lap_t = torch.from_numpy(lap).float().to(device)
    graph_t = torch.from_numpy(splits.adj).float().to(device)
    loaders = make_loaders(splits, batch_size=cfg["train"]["batch_size"],
                           num_workers=int(cfg["train"].get("num_workers", 0)))
    tcfg = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]),
                           weight_decay=float(tcfg.get("weight_decay", 0.0)))
    out_dim = int(m_cfg2.output_dim)
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    target_idx = int(getattr(splits, "target_feature_idx", 0))

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()
    pn0 = param_global_norm(model)
    log(f"init param_norm={pn0:.4f} grad_clip={grad_clip} n_train={len(splits.train)}")

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        gnorms = []
        lps = []
        max_gate = 0.0
        for bi, batch in enumerate(loaders["train"]):
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            r1, r2, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow)
            lp, ls, lt = model.compute_losses(r1, r2, pred, y)
            loss = lp
            if torch.isnan(loss):
                log(f"  !! ep{ep} batch{bi} NaN loss, skip")
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = grad_global_norm(model)  # pre-clip
            gnorms.append(gn)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tot += loss.item()
            lps.append(loss.item())
            if tag_ms and hasattr(model, "ms_fusion") and hasattr(model.ms_fusion, "gate_logits"):
                w = torch.softmax(model.ms_fusion.gate_logits, dim=0).detach().cpu().numpy()
                max_gate = max(max_gate, float(w.max()))

        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for batch in loaders["val"]:
                x, y = batch["X"].to(device), batch["y"].to(device)
                tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
                if tod is not None:
                    tod, dow = tod.to(device), dow.to(device)
                _, _, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=False)
                vtot += F.l1_loss(pred, y[..., :out_dim]).item()
        val = vtot / max(1, len(loaders["val"]))
        pn = param_global_norm(model)
        gn_mean = sum(gnorms) / max(1, len(gnorms))
        gn_max = max(gnorms) if gnorms else 0.0
        gate_str = f" gate_max={max_gate:.3f}" if tag_ms and hasattr(model, "ms_fusion") else ""
        log(f"  ep{ep:02d} train={tot/max(1,len(lps)):.4f} val={val:.4f} "
            f"gnorm(mean/max)={gn_mean:.3f}/{gn_max:.3f} pnorm={pn:.4f} "
            f"gn/pn={gn_mean/max(pn,1e-8):.4f}{gate_str} best={best_val:.4f}@{best_ep}")
        if val < best_val:
            best_val, best_ep, not_improved = val, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            not_improved += 1
            if not_improved >= int(tcfg.get("early_stop_patience", 20)):
                log(f"  early stop @ ep{ep}")
                break
        # 崩溃预警：梯度范数 suddenly 远大于参数范数
        if gn_max > 10 * max(pn, 1e-8):
            log(f"  *** WARNING: grad_norm {gn_max:.3f} >> param_norm {pn:.4f} at ep{ep} ***")

    log(f"done in {time.time()-t0:.1f}s best_val={best_val:.4f}@{best_ep} final_pnorm={param_global_norm(model):.4f}")


def main():
    # 崩溃案例 + 正常对照，各跑 ms_gate
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="52,53", help="要诊断的 seed 列表")
    ap.add_argument("--epochs", type=int, default=40)
    arg = ap.parse_args()
    cases = [(int(s), True) for s in arg.seeds.split(",") if s.strip()]
    for seed, ms in cases:
        run(seed, epochs=arg.epochs, tag_ms=ms)
    OUT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\n[diag] wrote {OUT}")


if __name__ == "__main__":
    main()
