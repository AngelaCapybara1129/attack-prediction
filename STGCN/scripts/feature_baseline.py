"""手工特徵 + 傳統分類器基線（攻擊類型，整段影片 × 雙人樣本）。

用途：在不靠深度模型的情況下，量測「骨架資料本身」對打架／正常的可分辨程度，
作為 ST-GCN 模型的比較基準，也用來判斷瓶頸在資料還是在模型。

輸入：preprocess_clips.py 產生的資料夾（skel (3,T,33,2)、xseq (T,9)、labels.csv）
特徵（約 150 維）：
  - 每人：全身／手腕／腳踝／頭部的速度與加速度統計（平均、標準差、最大、P90）
  - 每人：手肘伸展角度統計、手腕高於肩膀的比例
  - 雙人：骨盆距離（最小／平均／標準差）、接近速度、手腕到對方軀幹的最近距離、兩人速度相關
  - X1–X9 的平均與最大值、骨架覆蓋率
分類器：HistGradientBoosting 與 Logistic Regression，在驗證集上選超參數，最後報告測試集。

    python scripts/feature_baseline.py --data data/processed_clips_yolopose
"""
import argparse
import csv
import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  # noqa: E402,F401

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from utils.metrics import classification_metrics  # noqa: E402

# MediaPipe 33 點索引
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LANK, RANK = 0, 11, 12, 13, 14, 15, 16, 23, 24, 27, 28
FPS = 15.0   # 重取樣後約 15 幀/秒（5 秒 × 15）


def stats(x, prefix):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"{prefix}_{k}": 0.0 for k in ("mean", "std", "max", "p90")}
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(), f"{prefix}_max": x.max(),
            f"{prefix}_p90": np.percentile(x, 90)}


def elbow_angle(p, sh, el, wr):
    a, b = p[:, sh] - p[:, el], p[:, wr] - p[:, el]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def person_features(p, present, tag):
    """p: (T,33,2) 正規化座標（軀幹長度單位）；present: (T,) bool。"""
    f = {}
    f[f"{tag}_presence"] = present.mean()
    if present.sum() < 3:
        for name in ("body_v", "wrist_v", "ankle_v", "head_v", "wrist_a", "elbow_ang", "hip_v"):
            f.update(stats([], f"{tag}_{name}"))
        f[f"{tag}_wrist_above"] = 0.0
        return f
    q = p[present]
    v = np.linalg.norm(np.diff(q, axis=0), axis=-1) * FPS        # (T-1,33)
    f.update(stats(v.mean(axis=1), f"{tag}_body_v"))
    f.update(stats(v[:, [LWR, RWR]].max(axis=1), f"{tag}_wrist_v"))
    f.update(stats(v[:, [LANK, RANK]].max(axis=1), f"{tag}_ankle_v"))
    f.update(stats(v[:, NOSE], f"{tag}_head_v"))
    hip = (q[:, LHIP] + q[:, RHIP]) / 2
    f.update(stats(np.linalg.norm(np.diff(hip, axis=0), axis=-1) * FPS, f"{tag}_hip_v"))
    acc = np.abs(np.diff(v[:, [LWR, RWR]], axis=0)).max(axis=1) * FPS if len(v) > 1 else np.zeros(1)
    f.update(stats(acc, f"{tag}_wrist_a"))
    ang = np.concatenate([elbow_angle(q, LSH, LEL, LWR), elbow_angle(q, RSH, REL, RWR)])
    f.update(stats(ang, f"{tag}_elbow_ang"))
    sh_y = (q[:, LSH, 1] + q[:, RSH, 1]) / 2
    f[f"{tag}_wrist_above"] = float(((q[:, LWR, 1] < sh_y) | (q[:, RWR, 1] < sh_y)).mean())
    return f


def pair_features(pa, pb, pres_a, pres_b):
    f = {}
    both = pres_a & pres_b
    f["pair_both"] = both.mean()
    if both.sum() < 3:
        for name in ("dist", "approach", "wrist_to_torso"):
            f.update(stats([], f"pair_{name}"))
        f["pair_min_dist"] = 10.0
        f["pair_speed_corr"] = 0.0
        return f
    a, b = pa[both], pb[both]
    ha, hb = (a[:, LHIP] + a[:, RHIP]) / 2, (b[:, LHIP] + b[:, RHIP]) / 2
    ta, tb = (a[:, LSH] + a[:, RSH] + ha * 2) / 4, (b[:, LSH] + b[:, RSH] + hb * 2) / 4   # 軀幹中心
    d = np.linalg.norm(ha - hb, axis=-1)
    f.update(stats(d, "pair_dist"))
    f["pair_min_dist"] = d.min()
    f.update(stats(-np.diff(d) * FPS, "pair_approach"))
    w2t = np.minimum(
        np.linalg.norm(a[:, [LWR, RWR]] - tb[:, None], axis=-1).min(axis=1),
        np.linalg.norm(b[:, [LWR, RWR]] - ta[:, None], axis=-1).min(axis=1))
    f.update(stats(-w2t, "pair_wrist_to_torso"))   # 取負號：越近值越大
    va = np.linalg.norm(np.diff(a, axis=0), axis=-1).mean(axis=1)
    vb = np.linalg.norm(np.diff(b, axis=0), axis=-1).mean(axis=1)
    f["pair_speed_corr"] = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 1e-6 and vb.std() > 1e-6 else 0.0
    return f


def sample_features(skel, xseq):
    pts = skel[:2].transpose(1, 2, 0, 3)   # (T,33,2,M)
    feats = {}
    people = []
    for m in range(skel.shape[3]):
        p = pts[..., m]
        present = np.abs(p).sum(axis=(1, 2)) > 0
        people.append((p, present))
    # 兩人依動作量排序（動作較大者為 A），讓特徵與人物順序無關
    def energy(pp):
        p, pr = pp
        q = p[pr]
        return np.abs(np.diff(q, axis=0)).sum() / max(1, len(q)) if pr.sum() > 2 else -1
    people.sort(key=energy, reverse=True)
    for tag, (p, pr) in zip(("a", "b"), people):
        feats.update(person_features(p, pr, tag))
    feats.update(pair_features(people[0][0], people[1][0], people[0][1], people[1][1]))
    for i in range(xseq.shape[1]):
        feats[f"x{i + 1}_mean"] = float(xseq[:, i].mean())
        feats[f"x{i + 1}_max"] = float(xseq[:, i].max())
    return feats


def load_split(root, split):
    rows = list(csv.DictReader(open(os.path.join(root, split, "labels.csv"), encoding="utf-8")))
    X, y, names = [], [], None
    for r in rows:
        with np.load(os.path.join(root, split, "samples", r["sample_id"] + ".npz")) as z:
            f = sample_features(z["skel"], z["xseq"])
        if names is None:
            names = list(f)
        X.append([f[k] for k in names])
        y.append(int(r["label"]))
    return np.nan_to_num(np.asarray(X, dtype=np.float64)), np.asarray(y), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "processed_clips_yolopose"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data, "dataset_meta.json"), encoding="utf-8"))
    classes = meta["config"]["action_classes"]
    Xtr, ytr, names = load_split(args.data, "train")
    Xva, yva, _ = load_split(args.data, "val")
    Xte, yte, _ = load_split(args.data, "test")
    print(f"特徵 {len(names)} 維；訓練 {len(ytr)}、驗證 {len(yva)}、測試 {len(yte)}")

    # 類別權重
    w = {c: len(ytr) / (2 * max(1, (ytr == c).sum())) for c in np.unique(ytr)}
    sw = np.array([w[c] for c in ytr])

    candidates = []
    for lr in (0.03, 0.06, 0.1):
        for depth in (3, 5, None):
            for l2 in (0.0, 1.0):
                m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, l2_regularization=l2,
                                                   max_iter=400, early_stopping=False, random_state=0)
                m.fit(Xtr, ytr, sample_weight=sw)
                f1 = classification_metrics(yva, m.predict(Xva), len(classes), classes)["macro_f1"]
                candidates.append((f1, f"HGB lr={lr} depth={depth} l2={l2}", m))
    for c in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
        m.fit(Xtr, ytr)
        f1 = classification_metrics(yva, m.predict(Xva), len(classes), classes)["macro_f1"]
        candidates.append((f1, f"LogReg C={c}", m))

    candidates.sort(key=lambda t: -t[0])
    print("驗證集前 5 名：")
    for f1, name, _ in candidates[:5]:
        print(f"  {name:<34} val Macro-F1 {f1:.3f}")
    report = {"data": args.data, "n_features": len(names), "models": {}}
    best_by_family = {}
    for f1, name, m in candidates:
        fam = name.split()[0]
        if fam not in best_by_family:
            best_by_family[fam] = (f1, name, m)
    for fam, (vf1, name, m) in best_by_family.items():
        te = classification_metrics(yte, m.predict(Xte), len(classes), classes)
        report["models"][fam] = {"config": name, "val_macro_f1": vf1, "test": te}
        print(f"[測試集] {name:<34} Top-1={te['top1']:.4f}  Macro-F1={te['macro_f1']:.4f}  "
              f"Recall={te['macro_recall']:.4f}  CM={te['confusion_matrix']}")

    # 最重要的特徵（HGB 以排列重要度近似：只取前 15，避免太慢）
    from sklearn.inspection import permutation_importance
    _, name, m = best_by_family["HGB"]
    imp = permutation_importance(m, Xva, yva, scoring="f1_macro", n_repeats=5, random_state=0)
    order = np.argsort(-imp.importances_mean)[:15]
    report["top_features"] = [(names[i], float(imp.importances_mean[i])) for i in order]
    print("最重要的特徵（驗證集排列重要度）：")
    for i in order:
        print(f"  {names[i]:<26} {imp.importances_mean[i]:+.4f}")

    out = args.out or str(config.LOG_DIR / f"feature_baseline_{os.path.basename(os.path.normpath(args.data))}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)
    print("報告 →", out)


if __name__ == "__main__":
    main()
