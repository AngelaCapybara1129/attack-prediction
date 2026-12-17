"""雙人樣本的手工特徵（攻擊類型分類用；即時系統與 STGCN/scripts/feature_baseline.py 共用）。

輸入 skel (3,T,33,2)（normalize_pair_sequence 的輸出）與 xseq (T,9)，輸出 {特徵名: 值}（93 維）。
"""
import numpy as np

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
