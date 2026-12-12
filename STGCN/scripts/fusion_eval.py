"""深度模型集成 + 手工特徵梯度提升 的機率融合評估（攻擊類型，整段影片 × 雙人）。

1. 深度：多個 checkpoint（不同隨機種子）的攻擊類型機率取平均
2. 手工特徵：HistGradientBoosting（超參數在驗證集上選）
3. 融合：p = α·p_deep + (1−α)·p_gbdt，α 與判定門檻只在驗證集上選，測試集只用來報告最終數字

    python scripts/fusion_eval.py --data data/processed_clips_yolopose --models checkpoints/pair_yolopose_s*.pt
"""
import argparse
import glob
import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT_DIR, SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from app.core.intent.nets import build_model  # noqa: E402
from datasets.skeleton_dataset import IntentWindowDataset  # noqa: E402
from feature_baseline import load_split  # noqa: E402
from utils.metrics import classification_metrics  # noqa: E402


def deep_probs(paths, split_dir, device):
    ds = IntentWindowDataset(split_dir)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    per_model = []
    for path in paths:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        m = build_model(ckpt["config"]).to(device)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        out = []
        with torch.no_grad():
            for b in loader:
                out.append(torch.softmax(m(b["skel"].to(device), b["xseq"].to(device))["action_logits"], 1).cpu().numpy())
        per_model.append(np.concatenate(out))
    y = np.array([it["action"] for it in ds.items])
    return np.stack(per_model), y


def metrics(y, prob_fight, thr, classes):
    return classification_metrics(y, (prob_fight >= thr).astype(int), len(classes), classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "processed_clips_yolopose"))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default=str(config.LOG_DIR / "fusion_eval.json"))
    args = ap.parse_args()
    paths = sorted({p for pat in args.models for p in glob.glob(pat)})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = json.load(open(os.path.join(args.data, "dataset_meta.json"), encoding="utf-8"))["config"]["action_classes"]
    fight = classes.index("fight")

    pv_all, yv = deep_probs(paths, os.path.join(args.data, "val"), device)
    pt_all, yt = deep_probs(paths, os.path.join(args.data, "test"), device)
    print(f"深度模型 {len(paths)} 個：{[os.path.basename(p) for p in paths]}")

    # 手工特徵 + HGB（同 feature_baseline 的搜尋）
    Xtr, ytr, _ = load_split(args.data, "train")
    Xva, yva, _ = load_split(args.data, "val")
    Xte, yte, _ = load_split(args.data, "test")
    assert (yva == yv).all() and (yte == yt).all(), "樣本順序不一致"
    w = {c: len(ytr) / (2 * max(1, (ytr == c).sum())) for c in np.unique(ytr)}
    sw = np.array([w[c] for c in ytr])
    best = None
    for lr in (0.03, 0.06, 0.1):
        for depth in (3, 5, None):
            for l2 in (0.0, 1.0):
                m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, l2_regularization=l2,
                                                   max_iter=400, early_stopping=False, random_state=0)
                m.fit(Xtr, ytr, sample_weight=sw)
                f1 = classification_metrics(yva, m.predict(Xva), len(classes), classes)["macro_f1"]
                if best is None or f1 > best[0]:
                    best = (f1, m, f"lr={lr} depth={depth} l2={l2}")
    gv, gt = best[1].predict_proba(Xva)[:, fight], best[1].predict_proba(Xte)[:, fight]

    report = {"models": [os.path.basename(p) for p in paths], "gbdt": best[2], "results": {}}

    def record(name, pv, pt, thr=0.5):
        r = {"threshold": thr, "val": metrics(yv, pv, thr, classes), "test": metrics(yt, pt, thr, classes)}
        report["results"][name] = r
        print(f"{name:<34} val F1 {r['val']['macro_f1']:.3f} | test Top-1 {r['test']['top1']:.3f} "
              f"Macro-F1 {r['test']['macro_f1']:.3f} Recall {r['test']['macro_recall']:.3f}  CM {r['test']['confusion_matrix']}")

    for i, p in enumerate(paths):
        record(f"深度 單一（{os.path.basename(p)}）", pv_all[i, :, fight], pt_all[i, :, fight])
    dv, dt = pv_all[:, :, fight].mean(0), pt_all[:, :, fight].mean(0)
    record(f"深度 集成（{len(paths)} 個）", dv, dt)
    record("手工特徵 + HGB", gv, gt)

    # 融合：在驗證集上選 α 與門檻
    cand = []
    for a in np.linspace(0, 1, 11):
        for thr in np.linspace(0.3, 0.7, 9):
            f1 = metrics(yv, a * dv + (1 - a) * gv, thr, classes)["macro_f1"]
            cand.append((f1, a, thr))
    f1, a, thr = max(cand, key=lambda t: (round(t[0], 4), -abs(t[1] - 0.5), -abs(t[2] - 0.5)))
    record(f"融合 α={a:.1f} 門檻={thr:.2f}（驗證選）", a * dv + (1 - a) * gv, a * dt + (1 - a) * gt, thr)
    report["fusion"] = {"alpha": float(a), "threshold": float(thr)}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=float)
    print("報告 →", args.out)


if __name__ == "__main__":
    main()
