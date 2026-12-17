"""產生 Word 版報告用的靜態圖表（docs/report/figs/*.png）。

    backend\\.venv\\Scripts\\python.exe docs\\report\\make_figures.py

數字與網頁版 report.html 相同，來源為 STGCN/logs/ 下的評估報告與訓練紀錄。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9bfc7"
INK, INK2, INK3, GRID = "#16191d", "#4a5059", "#6f7681", "#e6e8eb"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "sans-serif"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#c8ccd2",
    "axes.labelcolor": INK2,
    "xtick.color": INK3,
    "ytick.color": INK3,
    "font.size": 10,
})


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


def hbar(name, rows, xmax, fmt, xlabel, size=(6.4, 3.2), ticks=None):
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    colors = [GRAY if (len(r) > 2 and r[2]) else BLUE for r in rows][::-1]
    fig, ax = plt.subplots(figsize=size)
    ax.barh(labels, vals, color=colors, height=0.6)
    for y, v in enumerate(vals):
        ax.text(v + xmax * 0.012, y, fmt(v), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, xmax * 1.12)
    if ticks is not None:
        ax.set_xticks(ticks)
    ax.set_xlabel(xlabel)
    style(ax)
    ax.tick_params(axis="y", colors=INK2, length=0)
    save(fig, name)


# 1 架構圖
def architecture():
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    boxes = {
        "cam": (1, 18, "鏡頭 / 影片\nRTSP / 模擬鏡頭"),
        "det": (15, 18, "YOLO26-pose\n偵測 + 17 關鍵點"),
        "trk": (29, 30, "ByteTrack\n追蹤"),
        "reid": (43, 30, "OSNet Re-ID\n跨鏡頭身分"),
        "kp": (29, 6, "轉換為\n33 點骨架"),
        "wpn": (43, 18, "武器偵測"),
        "fe": (57, 18, "X1–X9\n攻擊意圖指數"),
        "net": (57, 4, "ST-GCN + LSTM\n雙通道模型"),
        "ahp": (71, 25, "AHP 加權\nR = 10·Σ wX"),
        "lv": (71, 11, "表 2 規則\nL0–L4"),
        "rag": (85, 25, "RAG 相似事件\n事件資料庫"),
        "ui": (85, 11, "儀表板\n即時告警"),
    }
    w, h = 12.5, 8
    for k, (x, y, t) in boxes.items():
        fc = "#eaf2fb" if k != "net" else "#f3f4f6"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec="#9fb7d0" if k != "net" else "#b9bfc7", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.6, color=INK)

    def arrow(a, b, dashed=False):
        xa, ya, _ = boxes[a]
        xb, yb, _ = boxes[b]
        p1 = (xa + w, ya + h / 2) if xb > xa + w - 1 else (xa + w / 2, ya + (h if yb > ya else 0))
        p2 = (xb, yb + h / 2) if xb > xa + w - 1 else (xb + w / 2, yb + (0 if yb > ya else h))
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9, color="#6f7f92", lw=1,
                                     linestyle="--" if dashed else "-", shrinkA=2, shrinkB=2))
    for a, b in [("cam", "det"), ("det", "trk"), ("trk", "reid"), ("det", "kp"), ("reid", "fe"), ("kp", "fe"),
                 ("wpn", "fe"), ("fe", "ahp"), ("ahp", "lv"), ("kp", "net"), ("fe", "net"), ("lv", "rag"),
                 ("rag", "ui")]:
        arrow(a, b)
    arrow("net", "lv", dashed=True)
    save(fig, "fig01_architecture.png")


architecture()

hbar("fig03_ahp.png", [("X₁ 武器準備", .268), ("X₂ 拳擊姿態", .154), ("X₆ 距離侵略", .144), ("X₃ 追逐衝刺", .093),
                       ("X₅ 尾隨", .085), ("X₈ 歷史風險", .085), ("X₇ 群聚對峙", .071), ("X₄ 徘徊", .050),
                       ("X₉ 空間脈絡", .050)], 0.3, lambda v: f"{v:.3f}", "權重", size=(6.4, 3.3))

hbar("fig04_detection.png", [("yolo26n（8.3.0，錯誤）", 3, True), ("yolo26n（8.4.212）", 73), ("yolo26s", 75),
                             ("yolo26m", 80), ("yolo26l", 82)], 100, lambda v: f"{v}%", "偵測到至少一人的幀比例（%）",
     size=(6.4, 2.6), ticks=[0, 25, 50, 75, 100])

hbar("fig05_pose_reliable.png", [("MediaPipe", 40, True), ("YOLO26n-pose", 85), ("YOLO26s-pose", 83),
                                 ("YOLO26m-pose", 81)], 100, lambda v: f"{v}%", "可信骨架比例（%）",
     size=(5.2, 2.3), ticks=[0, 25, 50, 75, 100])

hbar("fig06_coverage.png", [("MediaPipe 原設定", 26, True), ("MediaPipe 調整後", 53, True), ("YOLO26-pose", 86)],
     100, lambda v: f"{v}%", "每支影片骨架覆蓋率（%）", size=(5.2, 2.0), ticks=[0, 25, 50, 75, 100])


# 模型 vs 規則基線
def cls_bar():
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    groups = ["M2（MediaPipe）", "M3（YOLO26-pose）"]
    model, rule = [0.677, 0.668], [0.638, 0.640]
    x = range(len(groups))
    bw = 0.32
    b1 = ax.bar([i - bw / 2 - 0.01 for i in x], model, bw, color=BLUE, label="ST-GCN + LSTM 模型")
    b2 = ax.bar([i + bw / 2 + 0.01 for i in x], rule, bw, color=ORANGE, label="規則基線（X₁–X₉ + AHP）")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                    ha="center", fontsize=9, color=INK)
    ax.set_xticks(list(x), groups, color=INK2)
    ax.set_ylim(0.5, 0.75)
    ax.set_ylabel("整段影片 Macro-F1")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.13))
    style(ax, "y")
    save(fig, "fig07_cls_compare.png")


cls_bar()


def confusion():
    items = [("M3 整段 × 雙人（YOLO26-pose）", "測試集 296 支・Macro-F1 0.668", [[82, 18], [79, 117]]),
             ("規則基線 ≥ L2（同 M3 測試集）", "測試集 296 支・Macro-F1 0.612", [[79, 21], [93, 103]]),
             ("M2 整段 × 雙人（MediaPipe）", "測試集 313 支・Macro-F1 0.677", [[84, 26], [73, 130]]),
             ("M1 逐人時間窗（彙整到影片）", "測試集 168 支・Macro-F1 0.713", [[25, 26], [11, 106]])]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.4))
    for ax, (t, sub, m) in zip(axes.flat, items):
        rows = [sum(r) for r in m]
        pct = [[v / rows[i] for v in r] for i, r in enumerate(m)]
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i][j]}\n{pct[i][j]:.0%}", ha="center", va="center", fontsize=12,
                        color="white" if pct[i][j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["預測正常", "預測攻擊"], fontsize=10)
        ax.set_yticks([0, 1], ["實際正常", "實際攻擊"], fontsize=10)
        ax.set_title(f"{t}\n{sub}", fontsize=10, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    save(fig, "fig08_confusion.png")


confusion()

M1 = [0.624, 0.574, 0.643, 0.66, 0.624, 0.654, 0.636, 0.647, 0.667, 0.627, 0.683, 0.676, 0.653, 0.656, 0.671, 0.636,
      0.652, 0.667, 0.672, 0.658, 0.644, 0.656, 0.646, 0.652, 0.661, 0.674, 0.667, 0.623, 0.666, 0.677, 0.679, 0.678,
      0.672, 0.681, 0.646, 0.65, 0.678, 0.684, 0.675, 0.704, 0.678, 0.683, 0.655, 0.686, 0.655, 0.666, 0.65, 0.663,
      0.648, 0.663, 0.673, 0.685, 0.657, 0.642, 0.638, 0.653, 0.641, 0.646, 0.661, 0.643, 0.679, 0.672, 0.665, 0.668,
      0.655, 0.677]
M2 = [0.284, 0.398, 0.532, 0.652, 0.634, 0.664, 0.667, 0.631, 0.612, 0.602, 0.616, 0.654, 0.548, 0.664, 0.582, 0.596,
      0.647, 0.642, 0.636, 0.631, 0.622, 0.631, 0.653, 0.628, 0.625, 0.658, 0.631]
M3 = [0.29, 0.282, 0.288, 0.412, 0.307, 0.28, 0.32, 0.487, 0.542, 0.469, 0.608, 0.615, 0.643, 0.372, 0.409, 0.571,
      0.374, 0.472, 0.517, 0.517, 0.347, 0.53, 0.574, 0.524, 0.447, 0.508, 0.525, 0.407, 0.515, 0.683, 0.501, 0.627,
      0.617, 0.538, 0.54, 0.498, 0.421, 0.517, 0.554, 0.614, 0.573, 0.583, 0.51, 0.546, 0.623, 0.521, 0.619, 0.6,
      0.652, 0.662]


def curves():
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for data, c, name, best in [(M1, BLUE, "M1 逐人時間窗", 40), (M2, ORANGE, "M2 整段 × 雙人（MediaPipe）", 7),
                                (M3, AQUA, "M3 整段 × 雙人（YOLO26-pose）", 30)]:
        xs = range(1, len(data) + 1)
        ax.plot(xs, data, color=c, lw=1.8, label=name)
        ax.plot([best], [data[best - 1]], "o", color=c, ms=6, mec="white", mew=1.5)
    ax.set_xlabel("訓練輪數")
    ax.set_ylabel("驗證集 Macro-F1")
    ax.set_ylim(0.2, 0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax, "y")
    save(fig, "fig09_val_curve.png")


curves()

TL = [2.288, 1.676, 1.386, 1.301, 1.268, 1.231, 1.188, 1.149, 1.129, 1.125, 1.091, 1.077, 1.074, 1.055, 1.052, 1.029,
      1.022, 1.018, 0.991, 0.986, 0.971, 0.96, 0.95, 0.947, 0.912, 0.917, 0.9, 0.878, 0.857, 0.862, 0.854, 0.831, 0.826,
      0.792, 0.781, 0.766, 0.769, 0.734, 0.717, 0.688, 0.678, 0.669, 0.646, 0.626, 0.608, 0.6, 0.573, 0.563, 0.544,
      0.519, 0.511, 0.492, 0.478, 0.469, 0.442, 0.436, 0.414, 0.414, 0.382, 0.374, 0.374, 0.367, 0.343, 0.343, 0.33,
      0.312]
VL = [2.016, 1.544, 1.358, 1.32, 1.42, 1.298, 1.358, 1.274, 1.266, 1.331, 1.23, 1.255, 1.286, 1.332, 1.202, 1.299,
      1.245, 1.226, 1.231, 1.263, 1.202, 1.197, 1.291, 1.191, 1.297, 1.352, 1.221, 1.39, 1.385, 1.377, 1.327, 1.233,
      1.307, 1.351, 1.479, 1.352, 1.413, 1.332, 1.601, 1.422, 1.378, 1.422, 1.567, 1.483, 1.653, 1.639, 1.706, 1.645,
      1.632, 1.683, 1.622, 1.797, 1.81, 1.848, 1.968, 1.929, 1.974, 1.946, 1.978, 1.949, 1.979, 1.908, 1.984, 1.989,
      2.119, 1.997]


def losses():
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    xs = range(1, len(TL) + 1)
    ax.plot(xs, TL, color=BLUE, lw=1.8, label="訓練損失")
    ax.plot(xs, VL, color=ORANGE, lw=1.8, label="驗證損失")
    ax.set_xlabel("訓練輪數")
    ax.set_ylabel("損失")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "y")
    save(fig, "fig10_m1_loss.png")


losses()

hbar("fig11_index_mae.png", [("X₂ 拳擊姿態", .1515), ("X₇ 群聚對峙", .1218), ("X₃ 追逐衝刺", .1197),
                             ("X₆ 距離侵略", .0994), ("X₈ 歷史風險", .0092), ("X₅ 尾隨", .0047),
                             ("X₉ 空間脈絡", .0043), ("X₁ 武器準備", .0016), ("X₄ 徘徊", .0011)],
     0.16, lambda v: f"{v:.4f}", "下一秒預測 MAE", size=(6.4, 3.3))
print("figures →", OUT)


# ---------------------------------------------------------------- 12/2026 新增：雙人互動模型、UCF-Crime、刀槍偵測器
import csv  # noqa: E402

LOGS = Path(__file__).resolve().parents[2] / "STGCN" / "logs"

hbar("fig12_pair_compare.png", [("規則基線（X₁–X₉ + AHP）", .640, True), ("M3 ST-GCN + LSTM", .668, True),
                                ("手工特徵 + 梯度提升", .747), ("雙人互動模型（5 種子平均）", .765),
                                ("雙人互動模型 5 個集成", .773), ("集成 + 手工特徵融合", .803)],
     1.0, lambda v: f"{v:.3f}", "RWF-2000 測試集 Macro-F1（296 支影片）", size=(6.4, 2.9), ticks=[0, .25, .5, .75, 1])


def pair_curve():
    rows = list(csv.DictReader(open(LOGS / "train_classify_20261212_205753.csv", encoding="utf-8")))
    pair = [float(r["val_action_f1"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.plot(range(1, len(M3) + 1), M3, color=GRAY, lw=1.8, label="M3 ST-GCN + LSTM（舊）")
    ax.plot(range(1, len(pair) + 1), pair, color=BLUE, lw=1.8, label="雙人互動模型（種子 1）")
    b = max(range(len(pair)), key=lambda i: pair[i])
    ax.plot([b + 1], [pair[b]], "o", color=BLUE, ms=6, mec="white", mew=1.5)
    ax.set_xlabel("訓練輪數")
    ax.set_ylabel("驗證集 Macro-F1")
    ax.set_ylim(0.2, 0.9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax, "y")
    save(fig, "fig13_pair_curve.png")


pair_curve()


def cm_plot(ax, m, labels, title):
    rows = [max(1, sum(r)) for r in m]
    pct = [[v / rows[i] for v in r] for i, r in enumerate(m)]
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    n = len(m)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{m[i][j]}\n{pct[i][j]:.0%}", ha="center", va="center", fontsize=11,
                    color="white" if pct[i][j] > 0.55 else INK)
    ax.set_xticks(range(n), [f"預測{l}" for l in labels], fontsize=9.5)
    ax.set_yticks(range(n), [f"實際{l}" for l in labels], fontsize=9.5)
    ax.set_title(title, fontsize=10, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def pair_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw={"width_ratios": [2, 3]})
    cm_plot(axes[0], [[81, 19], [35, 161]], ["正常", "打架"],
            "RWF-2000 測試集（只用 RWF 訓練）\n集成 + 手工特徵融合・Macro-F1 0.803")
    cm_plot(axes[1], [[318, 28, 62], [8, 22, 26], [35, 29, 28]], ["正常", "打架", "武器"],
            "UCF-Crime 測試集（RWF + UCF 合併訓練）\n集成 + 手工特徵融合・Macro-F1 0.474")
    save(fig, "fig14_pair_confusion.png")


pair_confusion()


def weapon_tradeoff():
    import json
    single = json.load(open(LOGS / "weapon_l4_weapon_yolo26s.json", encoding="utf-8"))["grid"]
    comb = [r for r in json.load(open(LOGS / "l4_combined.json", encoding="utf-8"))["rows"] if r["agg"] == 0.5]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    xs = [r["Testing_Normal_Videos_Anomaly"] * 100 for r in single]
    ys = [r["hit_rate"] * 100 for r in single]
    ax.scatter(xs, ys, s=26, color=BLUE, label="只看武器（25 種門檻組合）", zorder=3)
    ax.scatter([r["normal_fa"] * 100 for r in comb], [r["hit_rate"] * 100 for r in comb], s=26, marker="s",
               color=ORANGE, label="武器 + 攻擊行為 A ≥ 0.5", zorder=3)
    ax.scatter([0], [0], s=60, color=GRAY, marker="X", label="COCO 偵測器（任何門檻）", zorder=4)
    for r, txt, dx, dy in [(next(r for r in single if r["conf"] == 0.3 and r["dur"] == 1.0), "預設 0.3／1 秒", 0.5, 1.5),
                           (next(r for r in single if r["conf"] == 0.7 and r["dur"] == 3.0), "計畫書 0.7／3 秒", 0.6, 1.8)]:
        x, y = r["Testing_Normal_Videos_Anomaly"] * 100, r["hit_rate"] * 100
        ax.scatter([x], [y], s=110, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=5)
        ax.annotate(txt, (x, y), (x + dx, y + dy), fontsize=8.5, color=INK)
    ax.set_xlabel("正常影片誤觸發 L4 的比例（%）")
    ax.set_ylabel("搶劫／槍擊影片觸發 L4 的比例（%）")
    ax.set_xlim(-1, 20)
    ax.set_ylim(-2, 58)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, "both")
    save(fig, "fig15_weapon_tradeoff.png")


weapon_tradeoff()
