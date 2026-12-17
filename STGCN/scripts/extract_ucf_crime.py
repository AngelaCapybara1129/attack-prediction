"""從 UCF-Crime 官方整包（Anomaly-Detection-Dataset.zip，內含多個未壓縮的子 zip）只取出攻擊相關類別。

不需要先把 100 GB 全部解壓：直接讀外層 zip 裡的子 zip，只複製需要的影片。

    python scripts/extract_ucf_crime.py --zip "C:/.../Anomaly-Detection-Dataset.zip"

輸出 data/raw/ucf_crime/<類別資料夾>/*.mp4 與標註 txt（config.FOLDER_LABELS 依資料夾名稱判斷標籤）。
"""
import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import config  # noqa: E402

# 子 zip → 要取出的資料夾（最後一層名稱）
WANTED = {
    "Anomaly-Videos-Part-1.zip": {"Abuse", "Assault"},
    "Anomaly-Videos-Part-2.zip": {"Fighting"},
    "Anomaly-Videos-Part-3.zip": {"Robbery", "Shooting"},
    "Testing_Normal_Videos.zip": {"Testing_Normal_Videos_Anomaly"},
    "Normal_Videos_for_Event_Recognition.zip": {"Normal_Videos_for_Event_Recognition"},
}
TEXT_FILES = ["Temporal_Anomaly_Annotation_for_Testing_Videos.txt", "Anomaly_Train.txt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default=str(config.RAW_DIR / "ucf_crime"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(args.zip)
    for name in TEXT_FILES:
        (out / name).write_bytes(outer.read(name))
    n = 0
    for sub, folders in WANTED.items():
        inner = zipfile.ZipFile(outer.open(sub))
        items = [i for i in inner.infolist() if not i.is_dir() and Path(i.filename).parent.name in folders]
        for k, info in enumerate(items, 1):
            dst = out / Path(info.filename).parent.name / Path(info.filename).name
            if dst.exists() and dst.stat().st_size == info.file_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with inner.open(info) as src, open(dst, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 22)
            n += 1
            print(f"[{sub} {k}/{len(items)}] {dst.relative_to(out)}", flush=True)
    print(f"完成：新取出 {n} 支影片 → {out}")


if __name__ == "__main__":
    main()
