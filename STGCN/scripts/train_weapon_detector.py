"""微調 YOLO26 刀槍偵測器（X1 武器準備指數用）。

    python scripts/prepare_weapon_dataset.py
    python scripts/train_weapon_detector.py                       # 預設 yolo26s、80 epochs
訓練完成後最佳權重複製到 backend/weights/weapon_yolo26s.pt；
後端設定 WEAPON_MODEL_PATH 指向它即可（app/core/cv/weapons.py，未設定時也會自動找這個檔）。
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "weapons_yolo" / "data.yaml"))
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0, help="只用部分資料（快速測試用）")
    ap.add_argument("--name", default="weapon_yolo26s")
    ap.add_argument("--out", default=str(config.BACKEND_DIR / "weights" / "weapon_yolo26s.pt"))
    args = ap.parse_args()

    from ultralytics import YOLO

    weights = config.BACKEND_DIR / "weights" / args.model
    model = YOLO(str(weights if weights.is_file() else args.model))
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, patience=args.patience,
        workers=args.workers, fraction=args.fraction, project=str(Path(ROOT_DIR) / "runs" / "weapon"),
        name=args.name, exist_ok=True, seed=0, plots=True,
        # 監視器畫面中的武器通常很小：加強縮放增強
        scale=0.6, degrees=5.0, mixup=0.1,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if best.is_file() and args.fraction >= 1.0:
        shutil.copy2(best, args.out)
        print(f"✅ 最佳權重 → {args.out}")
    metrics = YOLO(str(best)).val(data=args.data, imgsz=args.imgsz, split="val", plots=False, verbose=False)
    print(f"驗證集 mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}  "
          f"P={metrics.box.mp:.4f}  R={metrics.box.mr:.4f}")
    for i, c in enumerate(metrics.names.values()):
        print(f"  {c:<8} AP50={metrics.box.ap50[i]:.4f}")


if __name__ == "__main__":
    main()
