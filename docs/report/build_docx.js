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
  new Paragraph({ children: [new TextRun({ text: "系統實作與 RWF-2000 實驗結果", size: 32, color: INK2 })], spacing: { after: 600 } }),
  TABLE([1, 3], [
    ["項目", "內容"],
    ["報告日期", "2026 年 12 月 1 日"],
    ["資料集", "RWF-2000（含 Hockey Fights、Movies Fights），共 3,273 支影片"],
    ["硬體", "NVIDIA GeForce RTX 4060 Ti 16 GB"],
    ["程式碼版本", "attack-prediction（Git commit a634cdd）"],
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
  P("研究計畫中的系統架構已全部實作並可運作；攻擊類型分類模型已完成三輪 RWF-2000 訓練，目前整段影片的 Macro-F1 約 0.67–0.71，只比純規則系統略高，尚未達到可上線的水準。主要發現如下："),
  TABLE([1.1, 4], [
    ["關鍵數字", "說明"],
    ["9 / 13 計畫項目完成", "偵測、追蹤、骨架、AHP、L0–L4、RAG、事件資料庫、儀表板、Docker 已完成；Re-ID、X₁ 武器指數、雙通道模型已實作但未達標或未評估；偵測端 IoU / mAP 尚未量測。"],
    ["人物偵測率 3% → 82%", "修正 ultralytics 8.3.0 無法正確解碼 YOLO26 的問題後，RWF-2000 畫面中偵測到人的幀比例從 3% 提升到 73–82%。"],
    ["可信骨架比例 40% → 85%", "在多人遮擋的監視畫面中，YOLO26-pose 的可信骨架比例遠高於 MediaPipe，速度快約 7 倍（13 vs 92 ms/幀）；系統已改用 YOLO26-pose，MediaPipe 保留為可切換選項。"],
    ["雙人模型 Macro-F1 0.67", "骨架品質改善後，分類效果沒有同步提升；訓練曲線顯示模型學習不穩定，判斷瓶頸在模型設計（缺少速度特徵、兩人特徵只取平均），下一步將針對此修正。"],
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
    ["表 1 指數 X₁–X₉", "以針孔模型換算公尺距離與速度；X₁ 目前以 COCO 的刀、剪刀、球棒類別近似", "完成，X₁ 待專用模型"],
    ["AHP 權重（式 4）", "9×9 Saaty 成對比較矩陣，一致性比率 CR = 0.0085（< 0.1）", "完成"],
    ["表 2 L0–L4 規則", "分數門檻 + 持續時間規則；等級下降需持續 4 秒，避免告警閃爍", "完成"],
    ["ST-GCN + LSTM 雙通道", "已完成三種設定的 RWF-2000 訓練（第 6 節）；效果未達上線標準，系統仍以規則 + AHP 運作", "已訓練，未上線"],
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
    ["持刀逼近", "X₁ ≥ 0.7 持續 3 s", "L4", "通過"],
  ]),
  CAPTION("表 2-1　模擬情境驗證結果。後端單元測試 19 / 19 通過（含上表 6 個情境重播、AHP 一致性、指數計算）。以模擬鏡頭實際跑 25 秒的揮拳情境，攻擊者由 L1 升至 L3，產生 10 筆事件，每筆都有關鍵畫面、事件前回放與 RAG 說明。"),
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
  H1("8　問題分析與下一步"),
  H2("8.1　為什麼骨架變好，分類卻沒有變好"),
  BULLET("**學習不穩定**：M2、M3 的訓練損失下降有限（約 0.72 → 0.55），驗證分數在輪次間大幅跳動，模型沒有學到穩定的規律。"),
  BULLET("**缺少速度資訊**：打架最明顯的特徵是動作又快又猛，但模型只拿到各幀的關節位置，必須自行推出速度；以約 2,000 個樣本的資料量來說太難。"),
  BULLET("**兩人特徵只取平均**：目前 ST-GCN 先分別處理兩個人，最後才取平均，「誰攻擊誰」的互動關係在過程中流失。"),
  BULLET("**樣本品質**：YOLO26-pose 版本中有 502 個樣本只取得一個人的骨架，另有 131 支影片完全沒有骨架。"),
  P("文獻上以骨架為基礎的 RWF-2000 方法可達接近 90% 的準確率（如 ECCV 2020 的 SPIL，以點雲方式建模人與人的互動），表示骨架路線本身可行，關鍵在互動與速度的建模。"),
  H2("8.2　預計工作"),
  TABLE([3, 3, 1], [
    ["項目", "目的", "預估"],
    ["手工特徵 + 傳統分類器對照（關節速度、兩人距離與接近速度等）", "快速確認骨架資料本身的可分辨程度，作為論文比較基準", "1 小時"],
    ["模型輸入加入關節速度；兩人特徵改為交互而非平均", "直接針對上述瓶頸，預期提升最大", "半天"],
    ["即時系統支援雙人輸入", "模型達標後接入：即時挑出最可能衝突的兩人送入模型", "半天"],
    ["以武器資料集微調 YOLO（X₁）", "取代目前以 COCO 刀具類別近似的做法，支援持械攻擊類型", "依資料取得"],
    ["取得較長的攻擊前兆影片（UCF-Crime 或自錄）", "讓「下一秒意圖預測」有可學習的資料", "依資料取得"],
    ["偵測端 IoU / mAP 評估", "完成研究計畫列出的偵測評估指標", "需標註資料"],
  ]),
  GAP(),
  P("資料來源：數字取自 STGCN/logs/ 下的評估報告與訓練紀錄（eval_rwf2000_test.json、eval_clips_test.json、eval_clips_yolopose_test.json、train_*.csv），以及偵測與骨架比較實驗的輸出。圖 7 只繪製骨架座標，不含資料集原始影像。", { run: { size: 18, color: "6F7681" } }),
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
