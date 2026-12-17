"""刀槍偵測器訓練資料：OD-WeaponDetection（VOC XML）→ YOLO 格式，並加入監視器畫面負樣本。

來源（CC BY-SA 4.0，https://github.com/ari-dasci/OD-WeaponDetection）：
  Pistol detection/Weapons + xmls（3,000 張）、Knife_detection/Images + annotations（2,078 張）
負樣本：UCF-Crime Normal_Videos_for_Event_Recognition 的影格（無武器的監視器畫面，降低誤報）。
  Testing_Normal_Videos_Anomaly 不使用，保留給誤報率評估（scripts/eval_weapon_detector.py）。

    python scripts/prepare_weapon_dataset.py
輸出 data/weapons_yolo/{images,labels}/{train,val} 與 data/weapons_yolo/data.yaml（類別 0=knife, 1=pistol）
"""
import argparse
import hashlib
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import config  # noqa: E402

CLASSES = ["knife", "pistol"]
NAME_MAP = {"knife": 0, "cuchillo": 0, "pistol": 1, "pistola": 1, "handgun": 1, "gun": 1, "arma": 1, "armas": 1}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def split_of(name: str, val_ratio: float) -> str:
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16) % 1000 / 1000.0
    return "val" if h < val_ratio else "train"


def find_image(img_dir: Path, stem: str, filename: str):
    for cand in [img_dir / filename] + [img_dir / f"{stem}{e}" for e in (".jpg", ".JPG", ".jpeg", ".png", ".bmp")]:
        if cand.is_file():
            return cand
    return None


def convert(img_dir: Path, xml_dir: Path, out: Path, prefix: str, val_ratio: float, stats: dict):
    for xml in sorted(xml_dir.glob("*.xml")):
        root = ET.parse(xml).getroot()
        img = find_image(img_dir, xml.stem, root.findtext("filename") or "")
        if img is None:
            stats["missing_image"] += 1
            continue
        w = float(root.findtext("size/width") or 0)
        h = float(root.findtext("size/height") or 0)
        if w <= 0 or h <= 0:
            im = cv2.imread(str(img))
            if im is None:
                stats["unreadable"] += 1
                continue
            h, w = im.shape[:2]
        lines = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            cls = NAME_MAP.get(name)
            if cls is None:
                stats[f"unknown_class:{name}"] = stats.get(f"unknown_class:{name}", 0) + 1
                continue
            x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            stats[CLASSES[cls]] += 1
        if not lines:
            stats["no_objects"] += 1
            continue
        name = f"{prefix}_{img.stem}".replace(" ", "_").replace("(", "").replace(")", "")
        sp = split_of(name, val_ratio)
        shutil.copy2(img, out / "images" / sp / f"{name}{img.suffix.lower()}")
        (out / "labels" / sp / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[f"images_{sp}"] += 1


def add_negatives(video_dir: Path, out: Path, n_total: int, val_ratio: float, stats: dict):
    videos = sorted(p for p in video_dir.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mkv"})
    if not videos:
        return
    per = max(1, n_total // len(videos))
    rng = random.Random(0)
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:
            continue
        sp = split_of(v.stem, val_ratio)        # 同一支影片的影格放同一份
        for k in sorted(rng.sample(range(n), min(per, n))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            if not ok:
                continue
            name = f"neg_{v.stem}_{k}"
            ok, buf = cv2.imencode(".jpg", frame)       # cv2.imwrite 在中文路徑下會靜默失敗
            if not ok:
                continue
            buf.tofile(str(out / "images" / sp / f"{name}.jpg"))
            (out / "labels" / sp / f"{name}.txt").write_text("", encoding="utf-8")
            stats[f"negatives_{sp}"] += 1
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(config.RAW_DIR / "weapons" / "od_src"))
    ap.add_argument("--negatives", default=str(config.RAW_DIR / "ucf_crime" / "Normal_Videos_for_Event_Recognition"))
    ap.add_argument("--n-negatives", type=int, default=800)
    ap.add_argument("--out", default=str(config.DATA_DIR / "weapons_yolo"))
    ap.add_argument("--val-ratio", type=float, default=0.15)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    for sub in ("images", "labels"):
        for sp in ("train", "val"):
            (out / sub / sp).mkdir(parents=True, exist_ok=True)
    from collections import Counter
    stats = Counter()
    convert(src / "Pistol detection" / "Weapons", src / "Pistol detection" / "xmls", out, "pistol", args.val_ratio, stats)
    convert(src / "Knife_detection" / "Images", src / "Knife_detection" / "annotations", out, "knife", args.val_ratio, stats)
    add_negatives(Path(args.negatives), out, args.n_negatives, args.val_ratio, stats)
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    print(dict(stats))
    print("→", out / "data.yaml")


if __name__ == "__main__":
    main()
