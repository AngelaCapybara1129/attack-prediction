// 產生 Word 版報告：docs/report/攻擊意圖預測_實作與實驗報告.docx
// 需要 npm 套件 docx（9.x）。執行：
//   NODE_PATH=<docx 安裝位置>/node_modules node docs/report/build_docx.js
// 圖片來自 docs/report/figs/（make_figures.py 產生）與 docs/report/fig_*.{png,jpg}
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, LevelFormat, Footer, PageNumber, TableOfContents,
  PageBreak,
} = require("docx");

const DIR = __dirname;
const FIG = path.join(DIR, "figs");
const OUT = path.join(DIR, "攻擊意圖預測_實作與實驗報告.docx");

const FONT = { ascii: "Calibri", hAnsi: "Calibri", eastAsia: "Microsoft JhengHei", cs: "Calibri" };
const CONTENT_W = 9638; // A4 寬 11906 − 左右邊界各 1134
const INK2 = "4A5059", ACCENT = "1D5F8A", HEAD_FILL = "ECEEF1", HL_FILL = "E6F0F6";
const BORDER = { style: BorderStyle.SINGLE, size: 4, color: "D5D9DE" };
const BORDERS = { top: BORDER, bottom: BORDER, left: BORDER, right: BORDER };

// ---------- 小工具 ----------
function runs(text, opts = {}) {
  // 支援 **粗體** 與 `程式碼`
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...opts }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, ...opts }));
    else out.push(new TextRun({ text: tok.slice(1, -1), font: { ascii: "Consolas", hAnsi: "Consolas", eastAsia: "Microsoft JhengHei" }, size: (opts.size || 22) - 2, ...opts }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...opts }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run), spacing: { after: 120, line: 320 }, ...opts.para });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const BULLET = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(text), spacing: { after: 60, line: 300 } });
const CAPTION = (text) => new Paragraph({ children: runs(text, { size: 18, color: "6F7681" }), spacing: { before: 60, after: 200 } });
const NOTE = (text) => new Paragraph({
  children: runs(text, { size: 20 }), spacing: { before: 120, after: 200, line: 300 },
  shading: { type: ShadingType.CLEAR, fill: HL_FILL, color: "auto" },
  border: { left: { style: BorderStyle.SINGLE, size: 18, color: ACCENT, space: 8 } }, indent: { left: 160 },
});

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function jpgSize(file) {
  const b = fs.readFileSync(file);
  let i = 2;
  while (i < b.length) {
    const marker = b.readUInt16BE(i);
    const len = b.readUInt16BE(i + 2);
    if (marker >= 0xffc0 && marker <= 0xffc3) return { h: b.readUInt16BE(i + 5), w: b.readUInt16BE(i + 7) };
    i += 2 + len;
  }
  throw new Error("JPEG size not found: " + file);
}
// widthCm：圖片在頁面上的寬度
function IMG(file, widthCm, alt) {
  const isJpg = /\.jpe?g$/i.test(file);
  const sz = isJpg ? jpgSize(file) : pngSize(file);
  const wPx = Math.round(widthCm / 2.54 * 96);
  const hPx = Math.round(wPx * sz.h / sz.w);
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
    children: [new ImageRun({
      type: isJpg ? "jpg" : "png", data: fs.readFileSync(file),
      transformation: { width: wPx, height: hPx },
      altText: { title: alt, description: alt, name: path.basename(file) },
    })],
  });
}

// 表格：cols = 各欄寬比例；rows[0] 為表頭；align[i] = "r" 表示靠右（數字）
function TABLE(cols, rows, opt = {}) {
  const total = cols.reduce((a, b) => a + b, 0);
  const widths = cols.map((c) => Math.floor(CONTENT_W * c / total));
  widths[widths.length - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const align = opt.align || [];
  const hl = new Set(opt.highlight || []);
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      cantSplit: true,
      children: r.map((cell, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        borders: BORDERS,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: HEAD_FILL, color: "auto" }
          : hl.has(ri) ? { type: ShadingType.CLEAR, fill: HL_FILL, color: "auto" } : undefined,
        children: [new Paragraph({
          alignment: align[ci] === "r" ? AlignmentType.RIGHT : AlignmentType.LEFT,
          spacing: { after: 0, line: 270 },
          children: runs(String(cell), ri === 0 ? { bold: true, size: 18, color: INK2 } : { size: 19 }),
        })],
      })),
    })),
  });
}
const GAP = () => new Paragraph({ children: [], spacing: { after: 80 } });

// ---------- 內容 ----------
const children = [];
const add = (...xs) => children.push(...xs);

// 封面
add(
  new Paragraph({ children: [new TextRun({ text: "國科會研究計畫 C802・實作與實驗進度報告", bold: true, color: ACCENT, size: 22 })], spacing: { before: 1800, after: 240 } }),
  new Paragraph({ heading: HeadingLevel.TITLE, spacing: { after: 0, line: 300 }, children: [new TextRun("運用物件偵測與多通道時序分析")] }),
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("進行攻擊意圖預測")] }),
  new Paragraph({ children: [new TextRun({ text: "系統實作與 RWF-2000、UCF-Crime 實驗結果（第二版）", size: 32, color: INK2 })], spacing: { after: 600 } }),
  TABLE([1, 3], [
    ["項目", "內容"],
    ["報告日期", "2026 年 12 月 17 日（第二版；第一版 12 月 1 日）"],
    ["資料集", "RWF-2000（含 Hockey、Movies Fights）3,273 支；UCF-Crime 攻擊相關 7 類 550 支（18 小時）；OD-WeaponDetection 刀槍圖片 5,078 張"],
    ["硬體", "NVIDIA GeForce RTX 4060 Ti 16 GB"],
    ["程式碼版本", "attack-prediction（Git commit 7e8494b 之後的工作目錄）"],
  ]),
  new Paragraph({ children: [new PageBreak()] }),
);

// 目錄
add(
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("目錄")], pageBreakBefore: false }),
  new TableOfContents("目錄", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 摘要
add(
  H1("摘要"),
  P("研究計畫中的系統架構已全部實作並可運作。第一版報告（12 月 1 日）發現攻擊類型模型只比純規則系統略好；第二版針對找到的瓶頸重新設計模型，並加入 UCF-Crime 資料與專用刀槍偵測器。主要結果如下："),
  TABLE([1.1, 4], [
    ["關鍵數字", "說明"],
    ["10 / 13 計畫項目完成", "偵測、追蹤、骨架、X₁ 武器偵測、AHP、L0–L4、RAG、事件資料庫、儀表板、Docker 已完成；Re-ID 未評估；攻擊類型模型（0.80）已接入即時系統；人物偵測端 IoU / mAP 尚未量測。"],
    ["人物偵測率 3% → 82%", "修正 ultralytics 8.3.0 無法正確解碼 YOLO26 的問題後，RWF-2000 畫面中偵測到人的幀比例從 3% 提升到 73–82%。"],
    ["可信骨架比例 40% → 85%", "在多人遮擋的監視畫面中，YOLO26-pose 的可信骨架比例遠高於 MediaPipe，速度快約 7 倍（13 vs 92 ms/幀）；系統已改用 YOLO26-pose，MediaPipe 保留為可切換選項。"],
    ["RWF-2000 Macro-F1 0.668 → 0.803", "手工特徵（0.747）就勝過原模型，證實瓶頸在模型設計；新的雙人互動模型（加入速度、骨骼向量與兩人關係特徵）5 個種子集成後再與手工特徵融合，測試集 Macro-F1 0.803（第 9 節）。"],
    ["UCF-Crime 三類 Macro-F1 0.474", "加入 UCF-Crime 後可分「正常／打架／武器」三類；監視器長片難度高，武器類只靠骨架幾乎無法分辨（第 10 節）。"],
    ["L4 觸發率 0% → 19%", "原本的 COCO 模型沒有「槍」類別，L4 在 UCF 搶劫／槍擊影片上從未觸發；微調刀槍偵測器（mAP50 0.957）並依實測調整門檻後，搶劫／槍擊影片觸發 19%，正常影片誤報 3.3%（第 11 節）。"],
  ]),
);

// §1
add(
  H1("1　系統實作現況"),
  P("系統依研究計畫的架構實作：鏡頭畫面經 YOLO26 偵測與 ByteTrack 追蹤後取得每個人的骨架，計算表 1 的九項攻擊意圖指數 X₁–X₉，以 AHP 權重加總為風險分數，再依表 2 規則判定 L0–L4 等級。ST-GCN + LSTM 雙通道模型負責攻擊類型與下一秒的意圖預測；告警經 RAG 檢索相似歷史事件後寫入事件資料庫，並即時推送到儀表板。"),
  IMG(path.join(FIG, "fig01_architecture.png"), 16.5, "系統架構圖"),
  CAPTION("圖 1　系統架構。虛線表示 ST-GCN + LSTM 模型已訓練，但尚未接入即時系統（見第 6、8 節）。"),
  H2("1.1　與研究計畫的對照"),
  TABLE([1.3, 3.3, 1.1], [
    ["計畫項目", "實作內容", "狀態"],
    ["YOLO26 物件偵測", "即時系統 yolo26n；ultralytics 升級至 8.4.212 修正解碼錯誤（第 4 節）", "完成"],
    ["ByteTrack 多目標追蹤", "每鏡頭獨立追蹤；Windows 封鎖 lap 套件，改以 scipy 等效實作，400 組隨機測試與暴力解一致", "完成"],
    ["MediaPipe Pose 33 點骨架", "改為 YOLO26-pose 17 點轉 33 點格式（理由見第 5 節）；MediaPipe 保留為可切換選項", "完成（調整）"],
    ["跨鏡頭 Re-ID", "OSNet（torchreid），特徵每 0.5 秒更新；尚無跨鏡頭標註資料可量化評估", "已實作，未評估"],
    ["表 1 指數 X₁–X₉", "以針孔模型換算公尺距離與速度；X₁ 改用微調的刀槍偵測器 weapon_yolo26s（第 11 節）", "完成"],
    ["AHP 權重（式 4）", "9×9 Saaty 成對比較矩陣，一致性比率 CR = 0.0085（< 0.1）", "完成"],
    ["表 2 L0–L4 規則", "分數門檻 + 持續時間規則；等級下降需持續 4 秒，避免告警閃爍。L4 武器門檻依實測由 0.7／3 秒調為 0.3／1 秒（第 11 節，可用環境變數改回）", "完成（調整）"],
    ["ST-GCN + LSTM 雙通道", "第一輪 M1–M3（第 6 節）未達標；改良的雙人互動 ST-GCN + BiGRU 達 RWF-2000 Macro-F1 0.803（第 9 節）。即時系統每台鏡頭每秒挑互動最強的兩人判斷，判為攻擊時併入風險分數（單獨最多推到 L3）", "完成"],
    ["RAG + Milvus", "14 維事件描述向量；預設本地向量庫，設定 MILVUS_URI 即改用 Milvus；告警附相似歷史事件說明", "完成"],
    ["事件資料庫", "事件狀態（未處理／已處理／需升級）、關鍵畫面與事件前回放；預設 SQLite，可切換 PostgreSQL", "完成"],
    ["儀表板", "L0 藍／L1 綠／L2 黃／L3 橘／L4 紅；即時告警、人物指數面板、事件紀錄（分頁、文字檢索）", "完成"],
    ["部署", "Docker（GPU）前後端容器；本機一鍵啟動腳本", "完成"],
    ["偵測評估 IoU / mAP / FPS", "目前使用官方預訓練權重；只量測推論速度（第 4 節），IoU / mAP 需要標註資料", "未開始"],
  ]),
);

// §2
add(
  H1("2　系統功能驗證"),
  P("為了在沒有實體攝影機與真實攻擊影像的情況下，驗證「指數 → 分級 → 告警 → 前端」整段流程，實作了模擬鏡頭：依劇本產生人物骨架與畫面，直接送入分析模組（略過偵測與骨架估計）。每個情境都有預期等級，並寫成自動化測試。"),
  IMG(path.join(DIR, "fig_simulator.jpg"), 12, "模擬鏡頭畫面"),
  CAPTION("圖 2　模擬鏡頭「衝刺貼近後揮拳」情境（第 6.6 秒）。畫面由程式繪製，不含真實人物。"),
  TABLE([1.4, 1.8, 0.8, 0.8], [
    ["情境", "觸發規則", "預期等級", "結果"],
    ["路人經過", "—", "L0", "通過"],
    ["徘徊 40 秒", "X₄ 持續 > 10 s", "L1", "通過"],
    ["尾隨", "X₅ 持續 > 5 s", "L2", "通過"],
    ["群聚對峙", "X₇ > 0.8", "L2", "通過"],
    ["衝刺揮拳", "X₂ + X₆ > 0.6", "L3", "通過"],
    ["持刀逼近", "X₁ ≥ 0.3 持續 1 s（原 0.7／3 s）", "L4", "通過"],
  ]),
  CAPTION("表 2-1　模擬情境驗證結果。後端單元測試 20 / 20 通過（含上表 6 個情境重播、AHP 一致性、指數計算）。以模擬鏡頭實際跑 25 秒的揮拳情境，攻擊者由 L1 升至 L3，產生 10 筆事件，每筆都有關鍵畫面、事件前回放與 RAG 說明。"),
  H2("2.1　AHP 權重"),
  IMG(path.join(FIG, "fig03_ahp.png"), 13, "AHP 權重長條圖"),
  CAPTION("圖 3　九項指數的 AHP 權重（Saaty 成對比較矩陣的主特徵向量；λmax = 9.098，CI = 0.0123，CR = 0.0085）。"),
);

// §3
add(
  H1("3　資料集與實驗設計"),
  P("使用 RWF-2000 監視器打架影片資料集，資料夾中另合併了 Hockey Fights 與 Movies Fights。RWF-2000 每段約 5 秒，多為 640×360 的低解析度監視畫面；Hockey 片段約 1.6 秒，Movies 約 2 秒。"),
  TABLE([2, 1, 1.2, 1.4], [
    ["來源", "訓練", "驗證 + 測試", "標籤"],
    ["RWF-2000 Fight", "1,000", "275", "肢體攻擊"],
    ["RWF-2000 NonFight", "1,000", "275", "正常"],
    ["Hockey Fights", "400", "100", "肢體攻擊"],
    ["Movies Fights", "188", "35", "肢體攻擊"],
    ["合計 3,273 支", "2,588", "685", "攻擊 1,998／正常 1,275"],
  ], { align: ["", "r", "r", ""], highlight: [5] }),
  CAPTION("表 3-1　資料集組成。"),
  BULLET("**切分**：沿用資料集的 train / val；原 val 再依來源影片 ID 對半分成驗證集與測試集。同一來源影片切出的片段一定落在同一組，避免資料洩漏。"),
  BULLET("**評估指標**：依研究計畫，攻擊類型以 Top-1 Accuracy、Macro-F1、Macro-Recall 評估；意圖預測以 MAE、RMSE 評估。攻擊與正常的數量不平衡，因此以 Macro-F1 為主要指標。"),
  BULLET("**基線**：(1) 規則基線：不用模型，只用 X₁–X₉ + AHP + 表 2 規則，影片內最高等級 ≥ Lk 即判為攻擊；(2) 持續性基線：假設「下一秒 = 現在」，用來衡量意圖預測是否真的有預測能力。"),
  BULLET("**流程驗證**：正式訓練前，先以模擬骨架產生的合成資料跑完整流程，三類分類 Macro-F1 = 0.917，確認程式正確；此結果不代表模型效果，不列入比較。"),
);

// §4
add(
  H1("4　實驗一：人物偵測"),
  P("第一次抽取骨架時，大部分 RWF-2000 影片完全偵測不到人。追查發現專案固定的 `ultralytics==8.3.0` 早於 YOLO26 發布，雖然能載入 `yolo26n.pt`，但輸出解碼錯誤：官方範例圖片 bus.jpg 中的 4 個人被判為「冰箱」。升級到 8.4.212 後恢復正常。這個問題同時影響即時系統。"),
  IMG(path.join(FIG, "fig04_detection.png"), 13, "人物偵測率長條圖"),
  CAPTION("圖 4　RWF-2000 畫面中偵測到至少一人的幀比例（隨機 20 支影片 × 3 個時間點 = 60 幀；信心門檻 0.35，輸入 640 px）。灰色為版本錯誤時的結果。"),
  P("各模型速度（ms/幀，GPU）：n 12.1、s 12.6、m 13.4、l 15.6。輸入放大到 960 px 沒有提升偵測率。離線抽取採用 yolo26l，即時系統維持 yolo26n（後續改為 yolo26n-pose，見第 5 節）。"),
);

// §5
add(
  H1("5　實驗二：骨架來源"),
  P("第一輪訓練樣本極少。診斷發現，每條人物軌跡中 MediaPipe 成功估計骨架的幀數比例，中位數只有 1%。依序做了兩項改善：先調整 MediaPipe 的參數，再改用 YOLO26-pose。"),
  H2("5.1　MediaPipe 參數調整"),
  TABLE([4, 1, 1], [
    ["設定（327 個人物裁切，高度中位數 148 px）", "偵測率", "ms / 人"],
    ["lite，信心 0.5，裁切 < 96 px 不估計（原設定）", "24%", "8.5"],
    ["lite，信心 0.3，裁切放大到 256 px（採用）", "57%", "16.9"],
    ["lite，信心 0.3，放大 + 補成正方形", "50%", "16.4"],
    ["full，信心 0.3，放大 + 補成正方形", "54%", "19.2"],
    ["heavy，信心 0.3，放大 + 補成正方形", "54%", "40.5"],
    ["heavy，信心 0.5，放大 + 補成正方形", "33%", "28.2"],
  ], { align: ["", "r", "r"], highlight: [2] }),
  CAPTION("表 5-1　MediaPipe 參數調整結果。"),
  H2("5.2　MediaPipe 與 YOLO26-pose 比較"),
  P("調整後偵測率提高，但把骨架畫出來檢查時發現新問題：兩人重疊時，MediaPipe 常把前方那人的手腳算到後方那人身上，產生橫躺或大小劇烈跳動的骨架。MediaPipe 每次只對一張裁切估計一個人，不適合多人遮擋的監視畫面；YOLO26-pose 則對整張畫面同時估計所有人的關鍵點。"),
  IMG(path.join(FIG, "fig05_pose_reliable.png"), 11, "可信骨架比例長條圖"),
  CAPTION("圖 5　可信骨架比例：肩、髖 4 點信心皆 ≥ 0.5 的人物比例（114 幀）。YOLO26-pose 速度 13 ms/幀，MediaPipe（含 YOLO26l 偵測）92 ms/幀。YOLO26-pose 偵測到的人次較少（239 vs 371），但可信骨架數量仍較多（203 vs 148）。"),
  IMG(path.join(FIG, "fig06_coverage.png"), 11, "骨架覆蓋率長條圖"),
  CAPTION("圖 6　每支影片的平均骨架覆蓋率（人物出現的幀中，取得骨架的比例）。樣本數：MediaPipe 原設定 2,903 支、調整後 267 支、YOLO26-pose 2,972 支。"),
  IMG(path.join(DIR, "fig_skeleton_compare.png"), 16.5, "MediaPipe 與 YOLO26-pose 骨架比較"),
  CAPTION("圖 7　同一支 RWF-2000 打架影片在四個時間點的骨架（只畫骨架與人物框，不含原始畫面）。上排 MediaPipe 在 t = 3.1 s、4.6 s 出現延伸到人物框外、橫跨畫面的錯誤骨架；下排 YOLO26-pose 的骨架都落在對應的人物框內。"),
  NOTE("依此結果，即時系統與離線抽取都改用 YOLO26-pose。17 個 COCO 關鍵點對應到原本的 33 點格式，手指、腳跟等點由鄰近關節推得，因此 X₁–X₉ 計算、ST-GCN 圖結構與資料格式都不需修改。設定 POSE_BACKEND=mediapipe 可切回研究計畫原本的做法。"),
);

// §6
add(
  H1("6　實驗三：攻擊類型分類"),
  P("RWF-2000 只有影片層級的「打架／非打架」標籤，因此分為正常與肢體攻擊兩類（資料中沒有持械影片）。共做了三種模型設定："),
  TABLE([1.3, 1.3, 2.1, 1.7, 1.5], [
    ["設定", "骨架", "樣本單位", "任務", "訓練 / 驗證 / 測試"],
    ["M1 逐人時間窗", "MediaPipe（調整後）", "每人 3 秒時間窗，步長 0.5 秒", "攻擊類型 + 下一秒 X、風險、等級", "4,087 / 444 / 684"],
    ["M2 整段 × 雙人", "MediaPipe（調整後）", "每支影片挑互動最強的兩人，共用座標系", "只有攻擊類型", "2,295 / 320 / 313"],
    ["M3 整段 × 雙人", "YOLO26-pose", "同 M2", "只有攻擊類型", "2,133 / 300 / 296"],
  ], { align: ["", "", "", "", "r"] }),
  CAPTION("表 6-1　模型設定。三者都是 ST-GCN（33 關節空間分割鄰接矩陣）+ LSTM 雙通道，約 240 萬參數；使用 AdamW、餘弦學習率、類別權重，驗證 Macro-F1 連續 12–20 輪未進步即停止。M2、M3 另加 dropout 0.4、weight decay 5×10⁻⁴、label smoothing 0.1，以及隨機交換兩人順序等資料擴增。"),
  H2("6.1　結果"),
  TABLE([2.6, 1.6, 0.8, 0.95, 0.95, 0.9, 0.9], [
    ["方法", "測試單位", "Top-1", "Macro-F1", "Macro-Recall", "攻擊召回", "正常召回"],
    ["M1 逐人時間窗", "時間窗（684）", "0.655", "0.635", "0.667", "0.637", "0.696"],
    ["M1 逐人時間窗", "整支影片（168）", "0.780", "0.713", "0.698", "0.906", "0.490"],
    ["M2 整段 × 雙人（MediaPipe）", "整支影片（311）", "0.682", "0.675", "0.700", "0.637", "0.764"],
    ["　規則基線 ≥ L2（同測試集）", "整支影片（313）", "0.655", "0.638", "0.649", "0.670", "0.627"],
    ["M3 整段 × 雙人（YOLO26-pose）", "整支影片（294）", "0.673", "0.669", "0.709", "0.598", "0.820"],
    ["　規則基線 ≥ L1（同測試集）", "整支影片（296）", "0.730", "0.640", "0.634", "0.929", "0.340"],
    ["　規則基線 ≥ L2（同測試集）", "整支影片（296）", "0.615", "0.612", "0.658", "0.526", "0.790"],
  ], { align: ["", "", "r", "r", "r", "r", "r"], highlight: [2] }),
  CAPTION("表 6-2　攻擊類型分類結果。M1 的整支影片結果，是把同一影片所有時間窗彙整：任一窗的攻擊機率 ≥ 0.5 即判為攻擊。M1 與 M2、M3 的測試影片集合不同（M1 只有能切出 3 秒窗的 168 支），數字不宜直接比較；M2、M3 各自與同一測試集上的規則基線比較。"),
  IMG(path.join(FIG, "fig07_cls_compare.png"), 12.5, "模型與規則基線 Macro-F1 比較"),
  CAPTION("圖 8　整段影片 Macro-F1：模型 vs 規則基線（同一測試集；規則基線取兩個門檻中 Macro-F1 較高者）。"),
  H2("6.2　混淆矩陣"),
  IMG(path.join(FIG, "fig08_confusion.png"), 14, "四組混淆矩陣"),
  CAPTION("圖 9　混淆矩陣。列為實際類別、欄為預測類別；格內為數量與該列的比例。"),
  H2("6.3　訓練過程"),
  IMG(path.join(FIG, "fig09_val_curve.png"), 15, "驗證集 Macro-F1 曲線"),
  CAPTION("圖 10　驗證集 Macro-F1 隨訓練輪數的變化；圓點為選用的最佳輪。M3 在相鄰輪次間從 0.28 跳到 0.68，最佳輪次有相當程度的偶然性。"),
  IMG(path.join(FIG, "fig10_m1_loss.png"), 15, "M1 損失曲線"),
  CAPTION("圖 11　M1 訓練損失與驗證損失。第 20 輪後訓練損失持續下降、驗證損失上升：過擬合。"),
);

// §7
add(
  H1("7　實驗四：下一秒意圖預測（M1）"),
  P("M1 同時預測下一秒的 X₁–X₉、風險分數與 L0–L4 等級。和「下一秒 = 現在」的持續性基線比較，模型只在風險分數上略優，等級與指數 MAE 都輸給基線，表示模型尚未學到意圖的發展趨勢。"),
  TABLE([1.8, 1.1, 1.1, 1.2, 1.0], [
    ["預測目標", "指標", "M1 模型", "持續性基線", "比較"],
    ["下一秒等級 L0–L4", "Accuracy", "0.811", "0.890", "低於基線"],
    ["下一秒 X₁–X₉", "MAE", "0.0570", "0.0508", "低於基線"],
    ["下一秒 X₁–X₉", "RMSE", "0.1193", "0.1222", "略優"],
    ["風險分數（0–10）", "MAE", "0.339", "0.358", "略優"],
    ["風險分數（0–10）", "RMSE", "0.447", "0.473", "略優"],
  ], { align: ["", "", "r", "r", ""] }),
  CAPTION("表 7-1　下一秒意圖預測與持續性基線比較。"),
  IMG(path.join(FIG, "fig11_index_mae.png"), 13, "各指數下一秒預測誤差"),
  CAPTION("圖 12　各指數的下一秒預測誤差（MAE）。X₂ 拳擊姿態、X₇ 群聚、X₃ 追逐、X₆ 距離侵略誤差最大，都是變化最快的動作類指數。"),
  NOTE("RWF-2000 每段只有 5 秒，扣除 3 秒時間窗後，每人最多只剩 1–2 個「預測下一秒」的樣本；影片中也沒有「從正常演變成攻擊」的過程。意圖預測需要更長、包含攻擊前兆的影片（例如 UCF-Crime 或實驗室自錄情境），這是目前資料的根本限制。"),
);

// §8
add(
  H1("8　第一輪問題分析"),
  H2("8.1　為什麼骨架變好，分類卻沒有變好"),
  BULLET("**學習不穩定**：M2、M3 的訓練損失下降有限（約 0.72 → 0.55），驗證分數在輪次間大幅跳動，模型沒有學到穩定的規律。"),
  BULLET("**缺少速度資訊**：打架最明顯的特徵是動作又快又猛，但模型只拿到各幀的關節位置，必須自行推出速度；以約 2,000 個樣本的資料量來說太難。"),
  BULLET("**兩人特徵只取平均**：目前 ST-GCN 先分別處理兩個人，最後才取平均，「誰攻擊誰」的互動關係在過程中流失。"),
  BULLET("**樣本品質**：YOLO26-pose 版本中有 502 個樣本只取得一個人的骨架，另有 131 支影片完全沒有骨架。"),
  P("文獻上以骨架為基礎的 RWF-2000 方法可達接近 90% 的準確率（如 ECCV 2020 的 SPIL，以點雲方式建模人與人的互動），表示骨架路線本身可行，關鍵在互動與速度的建模。"),
  NOTE("以上四點在第二輪逐一處理：先用手工特徵確認資料本身可分辨（第 9.1 節），再設計加入速度與雙人互動的新模型（第 9.2 節）；武器與較長的監視器影片則由 UCF-Crime 與刀槍偵測器補上（第 10、11 節）。"),
  GAP(),
);

// §9
add(
  H1("9　實驗五：雙人互動模型（第二輪）"),
  H2("9.1　手工特徵基線：資料本身能不能分"),
  P("先不用深度模型，直接從每個樣本的雙人骨架算出 93 個特徵（每人的手腕速度與加速度、手肘角度、手腕高於肩膀的比例、全身速度；兩人的骨盆距離、接近速度、手腕到對方軀幹的距離、兩人速度相關性；X₁–X₉ 的平均與最大值），再用梯度提升樹（HistGradientBoosting）分類。超參數只在驗證集上選擇。"),
  TABLE([2.6, 1.3, 1.3], [
    ["方法（同一份 YOLO26-pose 測試集，296 支）", "Macro-F1", "Top-1"],
    ["規則基線（X₁–X₉ + AHP，≥ L1）", "0.640", "0.730"],
    ["M3 ST-GCN + LSTM（第 6 節）", "0.668", "0.673"],
    ["手工特徵 + 梯度提升", "0.747", "0.780"],
  ], { align: ["", "r", "r"], highlight: [3] }),
  CAPTION("表 9-1　手工特徵基線。MediaPipe 骨架上的同一方法為 0.750。"),
  P("簡單的特徵就比原本的深度模型高 0.08，表示**骨架資料裡有足夠的訊號，瓶頸在模型設計**。排列重要度最高的特徵依序為：手腕加速度、X₇、手腕速度、X₂、手肘角度、全身速度變異，大多是「速度」類資訊，正好是原模型沒有直接提供的輸入。"),
  H2("9.2　模型設計"),
  TABLE([1.2, 2.2, 2.6], [
    ["項目", "原模型 M3", "雙人互動模型"],
    ["輸入特徵", "關節位置（x, y, z）", "模型內部由座標算出：位置 + 速度 + 骨骼向量，共 6 通道"],
    ["兩人融合", "兩人特徵直接平均", "逐時間步取 [較大值、平均、差的絕對值]，與人物順序無關"],
    ["雙人關係", "無", "逐幀加入 8 項：骨盆距離、接近速度、手腕到對方軀幹距離、兩人手腕速度、是否同時在畫面中等"],
    ["時序模型", "LSTM，取最後一步", "雙向 GRU，對時間取平均 + 最大值"],
    ["參數量", "約 240 萬", "約 70 萬（較適合約 2,000 筆訓練資料）"],
  ]),
  CAPTION("表 9-2　模型差異。程式：backend/app/core/intent/pair_net.py。"),
  H2("9.3　結果"),
  TABLE([2.2, 1.1, 1.1, 1.1, 1.7], [
    ["模型", "驗證 F1", "測試 F1", "測試 Top-1", "測試混淆矩陣 [正常；打架]"],
    ["種子 1", "0.811", "0.729", "0.753", "[67, 33]；[40, 156]"],
    ["種子 2", "0.814", "0.813", "0.831", "[77, 23]；[27, 169]"],
    ["種子 3", "0.808", "0.773", "0.791", "[76, 24]；[38, 158]"],
    ["種子 4", "0.818", "0.741", "0.780", "[58, 42]；[23, 173]"],
    ["種子 5", "0.801", "0.770", "0.804", "[62, 38]；[20, 176]"],
    ["5 個集成（機率平均）", "0.826", "0.773", "0.797", "[70, 30]；[30, 166]"],
    ["手工特徵 + 梯度提升", "0.775", "0.747", "0.780", "[62, 38]；[27, 169]"],
    ["集成 + 手工特徵融合", "0.834", "0.803", "0.818", "[81, 19]；[35, 161]"],
  ], { align: ["", "r", "r", "r", ""], highlight: [8] }),
  CAPTION("表 9-3　雙人互動模型（RWF-2000 測試集 296 支）。融合為 p = 0.8·p_深度 + 0.2·p_手工，判定門檻 0.60；兩者都只在驗證集上選，測試集只用來報告。"),
  IMG(path.join(FIG, "fig12_pair_compare.png"), 13, "各方法 Macro-F1 比較"),
  CAPTION("圖 13　RWF-2000 測試集 Macro-F1。灰色為第一輪的方法。"),
  IMG(path.join(FIG, "fig13_pair_curve.png"), 15, "驗證集 Macro-F1 曲線比較"),
  CAPTION("圖 14　驗證集 Macro-F1 曲線。新模型從第 1 輪就在 0.73 以上，且不再大幅跳動；M3 在 0.28–0.68 之間震盪。"),
  NOTE("同一個模型只換隨機種子，測試 F1 就在 0.729–0.813 之間變動；測試集只有 296 支影片，單一模型的分數不穩定。因此報告採用 5 個種子的集成，並且不從中挑選測試分數最高的模型。"),
);

// §10
add(
  H1("10　實驗六：加入 UCF-Crime"),
  P("UCF-Crime 是 1,900 支、共 128 小時的真實監視器影片。只取與攻擊相關的 7 個資料夾，並對應到三類："),
  TABLE([2.6, 0.8, 0.9, 1.0], [
    ["UCF-Crime 資料夾", "影片數", "總長度", "類別"],
    ["Abuse、Assault、Fighting", "150", "5.4 小時", "打架"],
    ["Robbery、Shooting", "200", "5.3 小時", "武器"],
    ["Testing_Normal_Videos_Anomaly、Normal_Videos_for_Event_Recognition", "200", "7.4 小時", "正常"],
  ], { align: ["", "r", "r", ""] }),
  CAPTION("表 10-1　使用的 UCF-Crime 子集。其餘類別（縱火、竊盜、車禍等）與肢體攻擊無關，不使用。"),
  P("UCF-Crime 與 RWF-2000 最大的差異是影片長、標籤粗：一支數分鐘的「打架」影片，真正打架可能只有幾秒。處理方式："),
  BULLET("**有逐段標註的影片**（官方測試集）：5 秒視窗有一半以上落在標註的異常時段 → 攻擊；完全不重疊 → 正常；只重疊一點的視窗不使用。這些影片固定放在測試集。"),
  BULLET("**只有影片層級標籤的長影片**（訓練用）：每支只取兩人手腕動作最劇烈的 3 個視窗作為攻擊樣本，不把整支影片都標成攻擊。"),
  BULLET("**正常影片**照一般方式切分，讓訓練集也有監視器的正常畫面。"),
  TABLE([2.2, 1, 1, 1], [
    ["來源（正常／打架／武器）", "訓練", "驗證", "測試"],
    ["RWF-2000", "716 / 1,417 / 0", "113 / 187 / 0", "100 / 196 / 0"],
    ["UCF-Crime", "685 / 268 / 346", "225 / 138 / 155", "408 / 56 / 92"],
    ["合計", "3,432", "818", "852"],
  ], { align: ["", "r", "r", "r"] }),
  CAPTION("表 10-2　合併後的樣本數（每個樣本為一個 5 秒視窗 × 互動最強的兩人）。RWF-2000 測試集與第 9 節完全相同。"),
  TABLE([2.4, 1.3, 1.3], [
    ["方法（RWF + UCF 合併訓練）", "UCF 測試 Macro-F1", "RWF 測試 Macro-F1"],
    ["雙人互動模型 5 個集成", "0.461", "0.719"],
    ["手工特徵 + 梯度提升", "0.426", "0.755"],
    ["集成 + 手工特徵融合", "0.474", "0.766"],
    ["（參考）只用 RWF 訓練的融合模型", "—", "0.803"],
  ], { align: ["", "r", "r"], highlight: [3] }),
  CAPTION("表 10-3　合併訓練結果。RWF 欄為三類 Macro-F1；若把「武器」預測也視為攻擊、改算兩類，融合模型為 0.775。"),
  IMG(path.join(FIG, "fig14_pair_confusion.png"), 16.5, "RWF 與 UCF 測試集混淆矩陣"),
  CAPTION("圖 15　混淆矩陣（列為實際、欄為預測）。左：只用 RWF 訓練的最終模型；右：合併訓練後在 UCF-Crime 測試集上的結果。"),
  P("UCF-Crime 的武器類只有 30% 被正確辨識，38% 被判為正常。搶劫與槍擊影片中，武器常小到看不見，或根本沒有拍到；單靠骨架動作分辨「有沒有拿武器」本來就很困難，這也是需要專用武器偵測器（第 11 節）的原因。加入 UCF 後，RWF 測試集分數從 0.803 降到 0.775（兩類），多出武器類讓題目變難，監視器長片的雜訊也有影響。"),
);

// §11
add(
  H1("11　實驗七：刀槍偵測器與 L4"),
  P("表 2 的 L4 條件是「X₁ 武器準備 ≥ 0.7 持續 3 秒」，而 X₁ 完全取決於武器偵測器。原本使用 COCO 預訓練的 yolo26n（刀、剪刀、球棒三類），這個模型**沒有「槍」類別**。在 UCF-Crime 的搶劫與槍擊影片上實測，任何門檻下 L4 都沒有被觸發。"),
  H2("11.1　微調刀槍偵測器"),
  TABLE([2.6, 1.2, 1.2], [
    ["資料", "訓練", "驗證"],
    ["OD-WeaponDetection 手槍（3,000 張，3,463 把）＋刀（2,078 張，2,155 把）", "4,291 張", "787 張"],
    ["UCF-Crime 正常監視器畫面（負樣本，無武器）", "704 張", "96 張"],
  ], { align: ["", "r", "r"] }),
  CAPTION("表 11-1　刀槍偵測器訓練資料。OD-WeaponDetection 為 CC BY-SA 4.0 授權（Olmos et al., 2018；Castillo et al., 2019）。負樣本只取自 Normal_Videos_for_Event_Recognition，Testing_Normal_Videos_Anomaly 保留給誤報評估。"),
  P("以 yolo26s 為起點微調 80 輪（1.5 小時），驗證集 mAP50 = **0.957**（刀 0.985、手槍 0.929），mAP50-95 = 0.707，精確率 0.948、召回率 0.915。系統偵測到 backend/weights/weapon_yolo26s.pt 時會自動使用。"),
  H2("11.2　UCF-Crime 實測與門檻調整"),
  P("驗證集是刀槍照片，武器通常很大；監視器畫面中的槍往往只有十幾個像素。因此另外在 UCF-Crime 影片上模擬 L4 規則（每秒取 5 幀），計算搶劫與槍擊影片的觸發比例（命中率），以及正常影片與打架影片的觸發比例（誤報）。"),
  TABLE([2.4, 0.9, 0.9, 1.1, 1.1], [
    ["偵測器與 L4 門檻", "搶劫", "槍擊", "正常（誤報）", "打架（誤報）"],
    ["COCO yolo26n（任何門檻）", "0%", "0%", "0%", "0%"],
    ["刀槍偵測器＋計畫書門檻 0.7／3 秒", "0.7%", "0%", "0%", "0%"],
    ["刀槍偵測器＋0.5／0.5 秒", "14.7%", "8.0%", "2.7%", "12.0%"],
    ["刀槍偵測器＋0.3／1 秒（採用）", "24.0%", "14.0%", "3.3%", "24.0%"],
    ["刀槍偵測器＋0.3／0 秒（最寬鬆）", "58.7%", "46.0%", "18.0%", "56.0%"],
  ], { align: ["", "r", "r", "r", "r"], highlight: [4] }),
  CAPTION("表 11-2　影片層級 L4 觸發率（搶劫 150、槍擊 50、正常 150、打架 50 支）。「0.3／1 秒」表示武器信心 ≥ 0.3 且持續 ≥ 1 秒（容許 0.6 秒的偵測閃爍）。"),
  IMG(path.join(FIG, "fig15_weapon_tradeoff.png"), 13.5, "L4 命中率與誤報率取捨"),
  CAPTION("圖 16　各門檻組合的命中率與正常影片誤報率。藍點為只看武器，橘點為加上攻擊行為條件。"),
  P("在正常影片誤報不超過 3.5% 的組合中，0.3／1 秒的命中率最高，因此設為預設值；可用環境變數 L4_WEAPON_CONF、L4_WEAPON_SEC 改回計畫書原始值。另外測試了三種替代做法，都沒有更好："),
  BULLET("**輸入放大到 1280**：命中率提高，但打架與正常影片的誤報同時增加。"),
  BULLET("**先偵測人物、裁切放大後再偵測武器**：正常影片誤報 50–90%，手與手機大量被誤判為武器（訓練照片多為手持武器的近拍）。"),
  BULLET("**武器＋攻擊行為**（武器區段前後 2 秒內，畫面中有人 X₂、X₃、X₆、X₇ 最大值 ≥ a）：同樣誤報率下命中率較低。搶劫者多半不需要扭打，槍擊也常在遠距離發生，行為條件反而濾掉真正的案例（圖 16 橘點）。"),
  NOTE("限制：門檻是在同一批 UCF 影片上選擇並報告，沒有另外的保留集，數字可能略為樂觀。很多搶劫影片根本看不到武器，命中率的上限本來就不高；打架影片的「誤報」中也可能包含真的出現棍棒或刀的片段。要大幅提升，需要監視器視角的武器標註資料。"),
);

// §12
add(
  H1("12　下一步"),
  TABLE([3, 3, 1], [
    ["項目", "目的", "狀態"],
    ["手工特徵基線；模型加入速度與雙人互動", "針對第一輪瓶頸", "已完成（第 9 節）"],
    ["以武器資料集微調 YOLO（X₁）", "讓 L4 能被觸發", "已完成（第 11 節）"],
    ["加入 UCF-Crime 長影片", "較真實的監視器資料、武器類", "已完成（第 10 節）"],
    ["即時系統支援雙人輸入，接入雙人互動模型", "讓 0.80 的分類模型實際用在告警上", "已完成（逐筆推論與離線評估一致，0.803）"],
    ["UBI-Fights／CCTV-Fights（逐幀標註的打架開始時間）", "產生「攻擊前 N 秒」樣本，訓練真正的意圖預測", "CCTV-Fights 申請中"],
    ["NTU RGB+D 120 雙人互動動作", "細分揮拳、踢、推、持刀、持槍", "申請中"],
    ["監視器視角的武器資料（SCVD 或自錄）", "提升 L4 命中率", "待取得"],
    ["偵測端 IoU / mAP 評估", "完成研究計畫列出的偵測評估指標", "需標註資料"],
  ]),
  GAP(),
  P("資料來源：數字取自 STGCN/logs/ 下的評估報告與訓練紀錄（eval_*_test.json、feature_baseline_*.json、fusion_eval.json、fusion_eval_rwf_ucf.json、weapon_l4_*.json、l4_combined.json、train_*.csv）與 STGCN/runs/weapon/ 的偵測器訓練紀錄。圖 7 只繪製骨架座標，報告中不含任何資料集的原始影像。", { run: { size: 18, color: "6F7681" } }),
);


// ---------- 文件 ----------
const doc = new Document({
  creator: "attack-prediction",
  title: "攻擊意圖預測 實作與實驗報告",
  styles: {
    default: { document: { run: { font: FONT, size: 22, color: "16191D" }, paragraph: { spacing: { line: 320 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 44, bold: true, color: "16191D" }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: "16191D" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: ACCENT }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 440, hanging: 260 } } } }] }],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1247, bottom: 1247, left: 1134, right: 1134 } } },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "6F7681" })] })] }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("written", OUT, buf.length, "bytes");
});
