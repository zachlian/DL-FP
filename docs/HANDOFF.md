# 交接：Phase 6（簡報、影片、繳交）

給接手的隊友。實驗與分析（Phase 0–5）全部完成，剩下簡報、影片、繳交與 peer review。
**做簡報不需要 GPU、資料集或重跑任何東西**：所有數字在 `results/*.md`，所有圖在 `outputs/figures/`（已進 git）。

**截止：2026/12/28（一）23:59**。詳細進度與每個發現的來龍去脈在 `PLAN.md`（Progress log）。

> **12/15 更新：兩個補救實驗跑完了（縮小輸入、AC-S 微調）。** 要看的只有：
> 1. 本文件第 4 節最後的「補救實驗」（可直接寫進簡報的重點）
> 2. `results/downscale_remedy.md`、`results/ac_vs_dav2s.md`（完整表格，文末有 Conclusion）
> 3. 圖 `outputs/figures/downscale_remedy.png`（簡報用 `.pdf` 較清楚）
>
> **顯著性檢定也放進來了**：`results/significance.md`（先看開頭的「重點」表；腳本 `scripts/make_significance.py`）。
> 和你原本的版本相比，數字沒變，只更正了三格文字：ETH3D 的 δ1（DA V2-L 顯著優於 Marigold）、A2 補上 NYUv2 模糊、
> B2（KITTI 乾淨影像差 0.010、noise s5 差 0.023，不是「都在 0.006 以內」）。重跑腳本會保留「重點」表。
> 第 4 節的舊結論已依檢定結果改寫，**請以新版為準**。
>
> 大綱（第 3 節）、注意事項（第 5 節）、原創性表（第 6 節）也一併更新了。

## 1. 繳交規則（`2026-DL-final-project.pdf`，檔案只在本機、不在 git）

- `FP_groupXX.pptx`、`FP_groupXX.zip`（程式碼 + `README.md`，**不含資料集**）、`FP_groupXX.txt`（公開 YouTube 連結）
- 影片 ≤ 10 分鐘。檔名必須完全正確（否則 −5）。**組別號碼還不知道**，要確認後替換 XX
- Peer review 必做（漏做或敷衍 −5）
- 評分：90 % 教授/助教 + 10 % peer review（題型專屬 30 %、原創性 25 %、設定與結果 25 %、動機 10 %、分析 10 %）
- 所有題型共同要求：動機；原創性表（沿用 / 修改 / 新增）+ 宣告外部程式碼與預訓練模型；資料集 / 切分 / 超參數 / 硬體 / 時間 / seed；結果 + **與 proposal 的差異**；失敗案例 / 限制 / 未來工作；**AI 使用宣告**
- 題型 3 要求：為何選這 3 篇 + 統一的載入 / 前處理 / 評估；與官方實作的差異；reported vs reproduced 與差距解釋；準確度 / 速度 / 記憶體 / 參數量 / robustness；每個方法相同的調參預算；至少一個原論文沒有的評估；「什麼情況用哪個方法」；不能只有並排表格

## 2. 檔案地圖

| 內容 | 檔案 |
|---|---|
| 計畫、進度、每個發現（最完整） | `PLAN.md` |
| 與 proposal 的差異、與官方實作的差異 | `docs/deviations.md`（第 1–5 節） |
| AI 使用紀錄（簡報要放） | `docs/ai_usage.md`（你自己用 AI 做簡報也要加一行） |
| 重現結果（reported vs reproduced + 差距解釋） | `docs/reproduction.md`、`results/reproduction.md` |
| 主表：準確度、速度、VRAM、參數量 | `results/benchmark.md`、圖 `speed_accuracy.png` |
| Robustness（5 種劣化 × 3 強度） | `results/robustness.md`、圖 `robustness_abs_rel.png`、`robustness_delta1.png` |
| 延伸分析 A1 / A2 / B2 | `results/analysis.md`、圖 `a1_decomposition.png`、`a2_focal_scale.png`、`b2_metric.png` |
| 解析度檢驗（Marigold） | `results/resolution_check.md` |
| **顯著性檢定**（12/15 新增）：哪些差距可以講、哪些要改說法 | `results/significance.md` |
| **補救實驗 1**：輸入縮成 0.5 倍（12/15 新增） | `results/downscale_remedy.md`、圖 `downscale_remedy.png` |
| **補救實驗 2**：DepthAnything-AC-S vs DA V2-S（12/15 新增） | `results/ac_vs_dav2s.md` |
| 質性圖：深度圖並排 + 誤差熱圖 | `qual_clean_nyuv2.png`、`qual_clean_kitti.png` |
| 質性圖：同一張圖在各劣化下 | `qual_corruptions_nyuv2.png`、`qual_corruptions_kitti.png` |
| 失敗案例 | `qual_worst_nyuv2.png`、`qual_worst_kitti.png`、`qual_failure_eth3d.png` |
| 資料檢查、劣化範例 | `outputs/check_data/*.jpg` |
| 硬體實測（時間 / VRAM） | `results/smoke_test.csv` |
| 環境安裝與所有執行指令 | `README.md` |

圖都在 `outputs/figures/`，每張都有 `.png`（200 dpi）和 `.pdf`（向量，放投影片較清楚）。

## 3. 建議簡報大綱（約 10 分鐘）

| # | 投影片 | 時間 | 來源 / 重點 |
|---|---|---|---|
| 1 | 標題、組員 | 0:15 | |
| 2 | 動機與研究問題 | 0:45 | proposal 第 2 頁的 4 個研究問題；各論文評估設定不一致 |
| 3 | 三篇論文與選擇理由 | 0:45 | 判別式 ViT / 擴散生成式 / metric + 焦距，三種設計路線；proposal 第 3–4 頁（**Depth Pro 參數量改 952 M，不是 ~500 M**） |
| 4 | 統一評估流程 | 0:45 | `PLAN.md` 末段 Evaluation protocol 表；同一套 crop / mask / 對齊 / 指標；每個模型用官方預設，不調參（等調參預算 = 0） |
| 5 | 實驗設定 | 0:30 | 資料集 NYUv2 654 / KITTI 652 / ETH3D 454；RTX 3060 Ti 8 GB、fp16、batch 1；Marigold 論文設定 seed 1234、其他 Marigold 設定 seed 0，劣化 seed 依影像固定；總 GPU 時間約 53 h |
| 6 | Reproduced vs reported | 0:45 | Marigold 完全吻合；DA V2 KITTI +0.006 = crop 差異；Depth Pro ETH3D δ1 0.334 vs 0.415 → A2 |
| 7 | 主表 + 速度–準確度圖 | 1:00 | `benchmark.md`、`speed_accuracy.png` |
| 8 | 質性比較 | 0:30 | `qual_clean_*.png` |
| 9 | Robustness 總表 + 曲線 | 1:00 | `robustness.md` 第 1 節、`robustness_abs_rel.png`、`qual_corruptions_*.png` |
| 10 | A1 誤差拆解 | 0:45 | `a1_decomposition.png` |
| 11 | A2 焦距分析 | 0:45 | `a2_focal_scale.png` + `analysis.md` A2 表 |
| 12 | B2 跨模型 metric 對齊（負面結果） | 0:30 | `b2_metric.png` |
| 12b | 補救實驗：縮小輸入、AC-S 微調 | 0:45 | `downscale_remedy.png` + `ac_vs_dav2s.md` 第 1 節；時間要從別頁挪（例如 7、9 各減一些） |
| 13 | 失敗案例與限制 | 0:45 | `qual_worst_*.png`、`qual_failure_eth3d.png`、第 5 節的限制 |
| 14 | 什麼情況用哪個模型 | 0:30 | 第 4 節最後 |
| 15 | 與 proposal 的差異、原創性表、AI 使用宣告 | 0:30 | `deviations.md`、第 6 節、`ai_usage.md` |

## 4. 重點結論（直接可用；數字都出自 `results/`）

**準確度（各模型在自己論文的對齊方式下，AbsRel）**
- NYUv2：DA V2-L 0.043 與 Depth Pro 0.044 **打平**（差距不顯著）
- KITTI：Depth Pro 0.074 **略優**於 DA V2-L 0.080，但跨 drive 不穩定（場景 CI 含 0）
- ETH3D：DA V2-L 0.052、Depth Pro 0.057、Marigold 0.061，AbsRel 差距**不顯著**（只有 13 個場景）；δ1 上 DA V2-L 顯著優於 Marigold（0.983 vs 0.961）
- Marigold 在 NYUv2、KITTI 都顯著較差
- 相對深度模型只在自己的輸出空間對齊才有意義：DA V2 改用 depth 空間對齊，AbsRel 變成 0.17–0.24（`benchmark.md` 2a）
- 直接輸出 metric：NYU 上 Depth Pro δ1 0.935 顯著最好；KITTI 上 DA V2 metric outdoor 0.849 與 Depth Pro 0.826 **差不多**（場景 CI 含 0）；ETH3D 上所有 metric 模型都失敗（δ1 ≤ 0.36）
- 速度：DA V2-S 每張 0.05 s … Marigold 論文設定每張 32–42 s；Marigold 1 步在 NYU/ETH3D 幾乎追上論文設定（0.058 vs 0.055），KITTI 不行（0.131 vs 0.099）

**重現**：Marigold NYU 0.055 / 0.964、KITTI 0.099 / 0.915，與論文完全吻合；DA V2-L NYU 0.043（論文 0.045），KITTI 0.080（論文 0.074，差距來自 crop，用 Garg crop 是 0.069）；Depth Pro ETH3D δ1 0.334（論文 41.5）

**Robustness（RoboDepth 指標）**
- 整體 DA V2-L 最穩（mRR NYU 0.989 / KITTI 0.972），Depth Pro 次之（0.976 / 0.956），Marigold 4-step 最差（0.957 / 0.946）；與 DA V2-L 的差距都顯著
- 每個模型有自己的弱點：DA V2-L 怕雜訊、Depth Pro 怕失焦模糊、Marigold 怕低光
- 排名會變：乾淨 KITTI 上兩者接近（Depth Pro 略優），但模糊（s1 起）和 JPEG s5 下 DA V2-L 顯著較好；反過來，雜訊 s5 下 Depth Pro 在兩個資料集都顯著較好

**A1 誤差拆解**（raw → LS 對齊 → 最佳單調映射）
- 對齊後剩下的誤差 67–84 % 是局部結構誤差，任何整體深度映射都修不掉
- 相對模型受劣化增加的誤差主要是局部結構（DA V2-L 74–100 %）；Marigold 在 KITTI 還會扭曲整條深度曲線
- Depth Pro 增加的誤差主要是 metric 尺度（例如 NYU noise s5 78 %）；結構本身還算穩，**例外是失焦模糊**，會破壞結構

**A2 焦距**
- Depth Pro 的焦距估計受劣化影響很大：KITTI f_pred/f_gt 乾淨 1.10 → noise s5 1.46
- 給真實焦距能消掉大半 metric 退化（KITTI JPEG s5 0.285 → 0.156、fog s5 0.249 → 0.134），但不是全部：NYU 的低光 / 霧化焦距正確、誤差照樣加倍（給真實焦距沒有顯著改善）；KITTI noise s5 也不顯著，模糊 s5 反而顯著變差（0.198 → 0.226）
- NYU 焦距幾乎全對：NYUv2 只當測試集，但訓練資料有 ScanNet、ARKitScenes、DIML 等室內 RGB-D（論文 v2 **Table 15**，已逐字確認）
- ETH3D 的失敗不是焦距：尺度誤差依場景（室內 ~1、室外 facade ×4.1），同場景內跟焦距估計無關（相關 −0.06）

**B2（負面結果，要誠實講）**：把 DA V2 對齊到 Depth Pro（不用 GT）只跟 Depth Pro 本身一樣好，離 GT 對齊很遠。metric 誤差是整體尺度問題，結構再好也補不回來。已知相機內參時，直接給 Depth Pro 真實焦距最有效

**解析度檢驗（因果驗證 Phase 4 的假設，`results/resolution_check.md`）**：Marigold 在 KITTI 改用原始解析度 1216 px（不降採樣到 768），高頻劣化的損失約加倍：雜訊 +22 → +48 %、JPEG +11 → +30 %、模糊 +25 → +42 %（平均三個強度），接近 NYU 的 +58 / +57 / +55 %；低頻的霧化當對照組幾乎不變（+20 → +16 %）。→ Phase 4 看到 Marigold 在 KITTI 比較 robust，主要是因為 1216 → 768 降採樣把高頻雜訊平均掉，不是資料集本身。附帶結果：原始解析度乾淨影像反而更準（AbsRel 0.101 vs 0.119），所以是「準確 vs robust」的取捨（且慢約 2.2 倍：每張 0.59 s vs 0.27 s）

**補救實驗 1：輸入先縮成 0.5 倍再給模型（`results/downscale_remedy.md`，12/15）**
- 對 DA V2-L 的高斯雜訊有效：s5 AbsRel NYU 0.093 → 0.071、KITTI 0.152 → 0.125，挽回 44 % / 37 % 的損失，不用重新訓練
- 不是通用解法：JPEG 完全沒改善；Depth Pro 的雜訊只在 NYU 小幅改善（0.084 → 0.078），在 KITTI 八種劣化都沒改善
- 代價：乾淨 KITTI 變差（DA V2-L +0.003、Depth Pro +0.005），乾淨 NYU 幾乎不變 → 只在確定輸入有雜訊時使用
- 原因不明、要照實講：霧是對照組，但 Depth Pro 在 NYU 的霧也改善（挽回 22–26 %）

**補救實驗 2：針對劣化微調有沒有用（`results/ac_vs_dav2s.md`，12/15）**
- DepthAnything-AC-S（由 DA V2-S 微調、架構相同）幾乎沒有進步：15 種劣化平均 AbsRel NYU 0.070 → 0.069、KITTI 0.113 → 0.112；mRR 差 NYU +0.0012（顯著但極小）、KITTI +0.0017（不顯著）；乾淨影像還略差
- 換大模型有用得多：noise s5 在 NYU 是 AC-S 0.122、DA V2-L 0.093（參數 25 M → 335 M）

**什麼情況用哪個模型（建議）**
- 只要相對深度、要快、要穩：DA V2（S 版 0.05 s，L 版整體最 robust，準確度與 Depth Pro 相當）
- 需要公尺單位、沒有 GT：Depth Pro；有相機內參就把焦距餵給它；注意室外大場景（ETH3D）尺度會錯很多、怕模糊
- 影像乾淨、要細節、不在乎速度：Marigold（論文設定最慢）；低光或雜訊環境避免使用

## 5. 簡報裡要注意的地方

- 硬體是 8 GB 不是 proposal 寫的 12 GB → fp16、batch 1（`deviations.md` 第 1 節）
- Robustness 的 Marigold 用 v1-1 4 步，不是論文設定（論文設定每張 30–40 s，跑不完）
- 我們的劣化是在模型輸入解析度上做，和 RoboDepth 的 640×192 不同，數字不能直接和 RoboDepth 表格比
- DA V2 論文的 ETH3D 數字用的是不同的評估流程，不能直接比
- A1 的「單調映射」層是我們自己加的分析（isotonic regression），是原創部分，可以強調
- 顯著性以場景 bootstrap 的 CI 為準（同場景影像高度相關）；顯著不等於重要，例如 B2 在 NYUv2 只差約 0.003；不要從表格裡挑新的顯著結果
- AC-S 訓練時看過低光（含感測器雜訊）和霧；**沒有**用單獨的高斯雜訊、JPEG、失焦模糊（依官方程式碼）。所以只有低光和霧要註明「訓練時看過」
- AC-S 公開權重的 encoder 和 DA V2-S 完全相同，只有 decoder 不同，因此不能推論成「微調整個網路也沒用」
- 補救實驗的顯著性用場景 bootstrap（10,000 次），沒有做多重比較校正；縮圖只測了 0.5 倍和 s3、s5
- 不要引用子集的數字（例如只看 KITTI 前 40 張，焦距的結論會相反）
- Training time / data efficiency：zero-shot 推論，不適用，要明講

## 6. 原創性表（草稿）

| 類別 | 項目 |
|---|---|
| 沿用（外部程式碼 / 模型） | 三個模型的官方程式碼與預訓練權重（`third_party/` 子模組；Marigold 透過 `diffusers`）；Marigold 的評估資料切分、crop、mask；DepthAnything-AC 的公開權重（cc-by-nc-4.0）；`imagecorruptions` 套件與 RoboDepth 的低光函式；RoboDepth 的 DEE / mRR / mCE 定義 |
| 修改 | Marigold 的對齊與指標改寫成 NumPy（已驗證與官方一致）；劣化改在模型輸入解析度上做、依影像固定 seed；Depth Pro 傳入焦距的 bug 修正 |
| 新增 | 統一的模型介面與評估流程（`src/`、`scripts/run_eval.py`）；所有 sweep 與報表腳本；robustness 實驗設計；A1 誤差拆解（含單調映射層與深度區間）；A2 焦距分析；B2 跨模型對齊；解析度檢驗；縮小輸入的補救實驗；AC-S vs DA V2-S 同架構對照；場景 bootstrap 顯著性；質性圖 |

## 7. 待辦清單

- [ ] 確認組別號碼
- [ ] 簡報 `FP_groupXX.pptx`（語言、模板由你們決定；proposal 是中文）
- [ ] 錄影 ≤ 10 分鐘、上傳 YouTube 設為公開、連結寫進 `FP_groupXX.txt`
- [ ] `docs/ai_usage.md` 補上做簡報時的 AI 使用（如果有）
- [ ] 打包 `FP_groupXX.zip`：程式碼 + README，不含 `data/`、`weights/`、`outputs/preds/`。最簡單：在 repo 根目錄執行
      `git archive --format=zip -o FP_groupXX.zip HEAD`（只包 git 追蹤的檔案；`third_party/` 子模組不會包進去，README 有 `git clone --recursive` 說明）。
      `results/runs/` 和 `results/analysis/` 的逐張 CSV 約 170 MB，若 zip 有大小限制可以排除
- [ ] 檢查三個檔名、zip 內容、影片連結可以公開觀看
- [ ] Peer review

## 8. 如果真的需要重跑

需要資料集（`data/`，約 48 GB，不在 git）與 conda 環境（`README.md`）。全部重跑約 53 GPU 小時（README 列了各階段指令與時間）。
存下的劣化預測（`outputs/preds/*_savepred/`，26.8 GB）只在原本那台電腦上；簡報用不到。
