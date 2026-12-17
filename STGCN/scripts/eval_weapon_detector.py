"""在 UCF-Crime 影片上量測武器偵測器對 L4（X1 武器準備）的實際效果。

模擬表 2 的 L4 規則：「武器信心 ≥ conf_thr 持續 ≥ dur 秒」（容許 GRACE 秒的偵測閃爍）。
  命中率：Robbery / Shooting 影片中，觸發 L4 的影片比例
  誤報率：Testing_Normal_Videos_Anomaly / Fighting 影片中，觸發 L4 的影片比例（這些影片不該出現武器）
另外比較舊的 COCO yolo26n（knife/scissors/baseball bat）與新的刀槍偵測器。
註：即時系統還要求武器靠近某人的手腕／身體（features._assign_weapons），這裡不做人物關聯，誤報率是上限估計。

    python scripts/eval_weapon_detector.py --model ../backend/weights/weapon_yolo26s.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import config  # noqa: E402

GROUPS = {
    "Robbery": "weapon", "Shooting": "weapon",
    "Fighting": "no_weapon", "Testing_Normal_Videos_Anomaly": "no_weapon",
}
COCO_WEAPONS = [34, 43, 76]
GRACE = 0.6


def crop_confs(model, person_model, frames, classes, imgsz, pad=0.25):
    """人物裁切模式：先偵測人，把每個人（外擴 pad）裁切出來再偵測武器，回傳每幀最大信心。"""
    out = []
    for frame, pr in zip(frames, person_model.predict(frames, imgsz=640, conf=0.3, classes=[0], verbose=False)):
        h, w = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in (pr.boxes.xyxy.cpu().numpy() if pr.boxes is not None else []):
            bw, bh = x2 - x1, y2 - y1
            if bh < 24:
                continue
            a, b = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * 0.5 * bh))
            c, d = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * 0.5 * bh))
            crops.append(frame[b:d, a:c])
        best = 0.0
        if crops:
            for r in model.predict(crops, imgsz=imgsz, conf=0.1, classes=classes, verbose=False):
                if r.boxes is not None and len(r.boxes):
                    best = max(best, float(r.boxes.conf.max()))
        out.append(best)
    return out


def video_confs(model, path: Path, fps_sample: float, classes, batch: int = 32, person_model=None, imgsz=640):
    """回傳 (時間戳, 每個取樣幀的最大武器信心)。"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / fps_sample)))
    ts, confs, frames, idx = [], [], [], 0

    def flush():
        if not frames:
            return
        if person_model is not None:
            confs.extend(crop_confs(model, person_model, frames, classes, imgsz))
        else:
            for r in model.predict(frames, imgsz=imgsz, conf=0.1, classes=classes, verbose=False):
                confs.append(float(r.boxes.conf.max()) if r.boxes is not None and len(r.boxes) else 0.0)
        frames.clear()

    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(frame)
                ts.append(idx / fps)
                if len(frames) >= batch:
                    flush()
        idx += 1
    flush()
    cap.release()
    return np.array(ts), np.array(confs)


def longest_run(ts, conf, thr):
    """信心 ≥ thr 的最長連續時間（中斷 ≤ GRACE 秒仍視為連續）。"""
    best, start, last = 0.0, None, None
    for t, c in zip(ts, conf):
        if c >= thr:
            if start is None or t - last > GRACE:
                start = t
            last = t
            best = max(best, last - start)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="武器偵測權重；coco 表示舊的 COCO yolo26n")
    ap.add_argument("--raw", default=str(config.RAW_DIR / "ucf_crime"))
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--max-videos", type=int, default=0, help="每個資料夾最多幾支（0=全部）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", choices=["frame", "crop"], default="frame",
                    help="frame=整張畫面偵測；crop=先偵測人物再裁切放大偵測武器（小物體）")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.model == "coco":
        model, classes, tag = YOLO(str(config.BACKEND_DIR / "weights" / "yolo26n.pt")), COCO_WEAPONS, "coco_yolo26n"
    else:
        model, classes, tag = YOLO(args.model), None, Path(args.model).stem
    person_model = YOLO(str(config.BACKEND_DIR / "weights" / "yolo26n.pt")) if args.mode == "crop" else None
    tag = f"{tag}_{args.mode}{args.imgsz}" + (f"_n{args.max_videos}" if args.max_videos else "")
    cache = {}
    for folder, group in GROUPS.items():
        vids = sorted((Path(args.raw) / folder).glob("*.mp4"))
        if args.max_videos:
            vids = vids[: args.max_videos]
        for k, v in enumerate(vids, 1):
            ts, conf = video_confs(model, v, args.fps, classes, person_model=person_model, imgsz=args.imgsz)
            cache[v.name] = {"folder": folder, "group": group, "ts": ts, "conf": conf}
            print(f"[{tag}] {folder} {k}/{len(vids)} {v.name}  max={conf.max() if conf.size else 0:.2f}", flush=True)

    grid = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        for dur in (0.0, 0.5, 1.0, 2.0, 3.0):
            row = {"conf": thr, "dur": dur}
            for folder in GROUPS:
                hits = [longest_run(d["ts"], d["conf"], thr) >= dur and (d["conf"] >= thr).any()
                        for d in cache.values() if d["folder"] == folder]
                row[folder] = float(np.mean(hits)) if hits else None
            w = [row[f] for f, g in GROUPS.items() if g == "weapon" and row[f] is not None]
            n = [row[f] for f, g in GROUPS.items() if g == "no_weapon" and row[f] is not None]
            row["hit_rate"] = float(np.mean(w)) if w else None
            row["false_alarm"] = float(np.mean(n)) if n else None
            grid.append(row)
    print(f"\n[{tag}] 影片層級 L4 觸發率（武器信心 ≥ conf 持續 ≥ dur 秒）")
    print(f"{'conf':>5} {'dur':>4} | {'Robbery':>8} {'Shooting':>9} | {'Fighting':>9} {'Normal':>7} | 命中率  誤報率")
    for r in grid:
        print(f"{r['conf']:>5.1f} {r['dur']:>4.1f} | {r['Robbery']:>8.1%} {r['Shooting']:>9.1%} | "
              f"{r['Fighting']:>9.1%} {r['Testing_Normal_Videos_Anomaly']:>7.1%} | {r['hit_rate']:.1%}  {r['false_alarm']:.1%}")
    out = args.out or str(config.LOG_DIR / f"weapon_l4_{tag}.json")
    Path(out).write_text(json.dumps({"model": tag, "fps": args.fps, "grid": grid}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    np.savez_compressed(Path(out).with_suffix(".npz"),
                        **{f"{k}__ts": d["ts"] for k, d in cache.items()},
                        **{f"{k}__conf": d["conf"] for k, d in cache.items()})
    print("→", out)


if __name__ == "__main__":
    main()
