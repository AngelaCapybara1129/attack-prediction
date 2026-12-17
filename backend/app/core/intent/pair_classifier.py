"""即時雙人攻擊類型分類：雙人互動 ST-GCN（多個隨機種子集成）＋手工特徵梯度提升的機率融合。

融合設定由 STGCN/scripts/fusion_eval.py --save-fusion 產生（預設 STGCN/checkpoints/attack_fusion_rwf2000.joblib），
內含深度模型檔名清單、手工特徵 HGB、融合權重 α 與判定門檻（都只在驗證集上選）。RWF-2000 測試集 Macro-F1 0.803。

判定：p = α·p_深度 + (1−α)·p_手工；攻擊總機率 1 − p[normal] ≥ 門檻 → 機率最高的攻擊類別，否則 normal。
環境變數：ATTACK_FUSION_PATH 指定其他融合檔；ATTACK_MODEL=off 關閉。找不到檔案時回傳 None，系統照常以規則 + AHP 運作。
"""
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.paths import STGCN_DIR

DEFAULT_ATTACK_FUSION = STGCN_DIR / "checkpoints" / "attack_fusion_rwf2000.joblib"


class PairAttackClassifier:
    def __init__(self, models: List[Any], gbdt, classes: List[str], alpha: float, threshold: float, device,
                 path: Path, info: Dict[str, Any], seq_len: int, window_sec: float,
                 feature_names: Optional[List[str]] = None):
        self.models = models
        self.gbdt = gbdt
        self.classes = list(classes)
        self.alpha = float(alpha)
        self.threshold = float(threshold)
        self.device = device
        self.path = path
        self.info = info
        self.seq_len = int(seq_len)
        self.window_sec = float(window_sec)
        self.normal = self.classes.index("normal") if "normal" in self.classes else 0
        self.feature_names = list(feature_names) if feature_names else None

    @classmethod
    def load(cls, path: Optional[os.PathLike] = None) -> Optional["PairAttackClassifier"]:
        if os.getenv("ATTACK_MODEL", "").strip().lower() in ("off", "0", "false", "none"):
            print("[ATTACK] 已由 ATTACK_MODEL=off 關閉雙人攻擊類型模型")
            return None
        p = Path(path or os.getenv("ATTACK_FUSION_PATH") or DEFAULT_ATTACK_FUSION)
        if not p.is_file():
            print(f"[ATTACK] 找不到融合設定 {p}，不使用雙人攻擊類型模型")
            return None
        try:
            import joblib
            import torch

            from app.core.intent.nets import build_model

            cfg = joblib.load(p)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            models, seq_len, window_sec = [], 75, 5.0
            for name in cfg["models"]:
                ckpt = torch.load(str(p.parent / name), map_location=device, weights_only=True)
                mcfg = ckpt.get("config", {})
                m = build_model(mcfg).to(device)
                m.load_state_dict(ckpt["model_state"])
                m.eval()
                models.append(m)
                seq_len = int(mcfg.get("seq_len", seq_len))
                window_sec = float(mcfg.get("window_sec", window_sec))
            info = {k: cfg.get(k) for k in ("models", "gbdt_params", "val_macro_f1", "test_macro_f1", "data")}
            print(f"[ATTACK] ✅ 已載入雙人攻擊類型模型 {len(models)} 個 + 手工特徵融合（α={cfg['alpha']:.2f}，"
                  f"門檻 {cfg['threshold']:.2f}，測試 Macro-F1 {cfg.get('test_macro_f1') or 0:.3f}，device={device}）")
            gbdt = cfg["gbdt"] if cfg.get("feature_names") else None
            if gbdt is None:
                print("[ATTACK] 融合設定缺少特徵欄位順序（舊版檔案），只使用深度模型集成")
            return cls(models, gbdt, cfg["classes"], cfg["alpha"] if gbdt is not None else 1.0, cfg["threshold"],
                       device, p, info, seq_len, window_sec, cfg.get("feature_names"))
        except Exception as e:
            print(f"[ATTACK] ⚠️ 雙人攻擊類型模型載入失敗 {p}: {e}")
            return None

    def predict(self, skel: np.ndarray, xseq: np.ndarray) -> Dict[str, Any]:
        """skel (3,T,33,2)、xseq (T,9) → 攻擊類型機率與判定。"""
        import torch

        from app.core.intent.nets import to_tensor
        from app.core.intent.pair_features import sample_features

        with torch.no_grad():
            s, x = to_tensor(skel[None], self.device), to_tensor(xseq[None], self.device)
            deep = torch.stack([torch.softmax(m(s, x)["action_logits"], 1)[0] for m in self.models]).mean(0)
        p = deep.cpu().numpy()
        if self.gbdt is not None:
            feats = sample_features(skel, xseq)
            row = np.nan_to_num(np.array([[feats.get(k, 0.0) for k in self.feature_names]], dtype=np.float64))
            p = self.alpha * p + (1.0 - self.alpha) * self.gbdt.predict_proba(row)[0]
        attack_prob = float(1.0 - p[self.normal])
        att = p.copy()
        att[self.normal] = -1.0
        idx = int(att.argmax()) if attack_prob >= self.threshold else self.normal
        return {
            "action": self.classes[idx],
            "action_conf": float(p[idx]),
            "action_probs": {c: round(float(v), 4) for c, v in zip(self.classes, p)},
            "attack_prob": attack_prob,
            "is_attack": idx != self.normal,
        }

    def status(self) -> Dict[str, Any]:
        return {"loaded": True, "path": str(self.path), "classes": self.classes, "alpha": self.alpha,
                "threshold": self.threshold, "seq_len": self.seq_len, "window_sec": self.window_sec,
                "device": str(self.device), **self.info}


_clf: Optional[PairAttackClassifier] = None
_loaded = False
_lock = threading.Lock()


def get_attack_classifier(reload: bool = False) -> Optional[PairAttackClassifier]:
    global _clf, _loaded
    with _lock:
        if reload or not _loaded:
            _clf = PairAttackClassifier.load()
            _loaded = True
        return _clf


def attack_classifier_status() -> Dict[str, Any]:
    c = _clf if _loaded else None
    if c is None:
        return {"loaded": False, "path": str(Path(os.getenv("ATTACK_FUSION_PATH") or DEFAULT_ATTACK_FUSION))}
    return c.status()
