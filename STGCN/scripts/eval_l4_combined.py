"""L4「武器 + 攻擊行為」組合規則的實測評估（UCF-Crime）。

單獨規則：  武器信心 ≥ c 持續 ≥ d 秒                                 （目前系統，c=0.5、d=0.5）
組合規則：  武器信心 ≥ c 持續 ≥ d 秒，且前後 ±W 秒內畫面中有人攻擊行為指數 A ≥ a
            A = max(X2 拳擊姿態, X3 追逐衝刺, X6 距離侵略, X7 群聚對峙)，取畫面中所有人的最大值
目的：降低武器門檻提高命中率，同時用行為條件壓住正常畫面的誤報。

武器信心來自 eval_weapon_detector.py 存下的 logs/weapon_l4_<model>.npz（5 fps，整張畫面 640）；
攻擊行為指數由 UCF 骨架 session（data/interim/sessions_ucf_yolopose）重新計算 X1–X9 得到。

    python scripts/eval_l4_combined.py
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT_DIR, SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)
import config  # noqa: E402

from eval_weapon_detector import GRACE, GROUPS  # noqa: E402
from preprocess import find_sessions, load_meta, load_records, replay  # noqa: E402

AGG_IDX = [1, 2, 5, 6]     # X2, X3, X6, X7


def weapon_runs(ts, conf, thr, dur):
    """回傳所有「信心 ≥ thr 連續 ≥ dur 秒」區段 [(起, 迄)]。"""
    runs, start, last = [], None, None
    for t, c in zip(ts, conf):
        if c >= thr:
            if start is None or t - last > GRACE:
                if start is not None and last - start >= dur:
                    runs.append((start, last))
                start = t
            last = t
    if start is not None and last - start >= dur:
        runs.append((start, last))
    return runs


def aggression_series(session: Path):
    meta = load_meta(session)
    records = load_records(session)
    if not records:
        return np.zeros(0), np.zeros(0)
    by_t = defaultdict(float)
    for tl in replay(records, meta).values():
        for item in tl:
            t, x = round(float(item[0]), 2), item[2]
            by_t[t] = max(by_t[t], float(np.max(x[AGG_IDX])))
    ts = np.array(sorted(by_t))
    return ts, np.array([by_t[t] for t in ts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weapon-npz", default=str(config.LOG_DIR / "weapon_l4_weapon_yolo26s.npz"))
    ap.add_argument("--sessions", default=str(config.DATA_DIR / "interim" / "sessions_ucf_yolopose"))
    ap.add_argument("--window", type=float, default=2.0, help="武器區段前後幾秒內要出現攻擊行為")
    ap.add_argument("--out", default=str(config.LOG_DIR / "l4_combined.json"))
    args = ap.parse_args()

    z = np.load(args.weapon_npz)
    weapon = {k[: -len("__conf")]: (z[k[: -len("__conf")] + "__ts"], z[k]) for k in z.files if k.endswith("__conf")}
    videos = {}
    sessions = find_sessions([Path(args.sessions)])
    for i, s in enumerate(sessions, 1):
        meta = load_meta(s)
        name = Path(str(meta.get("video") or "")).name
        folder = Path(str(meta.get("video") or "")).parent.name
        if name not in weapon or folder not in GROUPS:
            continue
        ats, agg = aggression_series(s)
        videos[name] = {"folder": folder, "wts": weapon[name][0], "wconf": weapon[name][1], "ats": ats, "agg": agg}
        if i % 50 == 0:
            print(f"[{i}/{len(sessions)}] 重算攻擊行為指數…", flush=True)
    print(f"可評估影片 {len(videos)} 支")

    def triggered(v, c, d, a):
        for (s, e) in weapon_runs(v["wts"], v["wconf"], c, d):
            if a is None:
                return True
            sel = (v["ats"] >= s - args.window) & (v["ats"] <= e + args.window)
            if sel.any() and v["agg"][sel].max() >= a:
                return True
        return False

    rows = []
    for c in (0.3, 0.4, 0.5):
        for d in (0.0, 0.5, 1.0):
            for a in (None, 0.4, 0.5, 0.6):
                r = {"conf": c, "dur": d, "agg": a}
                for folder in GROUPS:
                    hits = [triggered(v, c, d, a) for v in videos.values() if v["folder"] == folder]
                    r[folder] = float(np.mean(hits)) if hits else None
                r["hit_rate"] = float(np.mean([r["Robbery"], r["Shooting"]]))
                r["normal_fa"] = r["Testing_Normal_Videos_Anomaly"]
                rows.append(r)
    print(f"\n{'conf':>5} {'dur':>4} {'行為A':>6} | {'Robbery':>8} {'Shooting':>9} | {'Fighting':>9} {'Normal':>7} | 命中率")
    for r in rows:
        a = "-" if r["agg"] is None else f"{r['agg']:.1f}"
        print(f"{r['conf']:>5.1f} {r['dur']:>4.1f} {a:>6} | {r['Robbery']:>8.1%} {r['Shooting']:>9.1%} | "
              f"{r['Fighting']:>9.1%} {r['Testing_Normal_Videos_Anomaly']:>7.1%} | {r['hit_rate']:.1%}")
    Path(args.out).write_text(json.dumps({"window": args.window, "rows": rows}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print("→", args.out)


if __name__ == "__main__":
    main()
