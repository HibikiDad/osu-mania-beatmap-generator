<div align="center">

# 🎹 OSU! mania Beatmap Generator

**基於 DDPM 條件擴散模型，依歌曲音訊自動生成 osu!mania 4K 譜面**

**繁體中文** | [English](README.en.md)

</div>

---

## 📖 專案簡介

本專案是國立清華大學「音樂資訊檢索（MIR）」課程的期末專題（**TEAM 20**）。

我們把「自動生成節奏遊戲譜面」視為一個**條件式生成問題**：給定一首歌曲的音訊，
模型要產生與音樂律動相符的 osu!mania 4 軌（4K）譜面。核心作法是訓練一個
**條件式擴散模型（Conditional DDPM）**——以 [MERT](https://huggingface.co/m-a-p/MERT-v1-95M)
抽出的音樂特徵作為條件，透過 U-Net 從純雜訊逐步去噪，生成代表譜面的矩陣，最後輸出可直接遊玩的 `.osu` 檔。

---

## 🧠 運作原理

整體管線如下：

```mermaid
flowchart LR
    A["🎵 歌曲音訊<br/>(.mp3 / .ogg)"] --> B["切成 8 拍片段<br/>(每拍 12 格 = 96 列)"]
    B --> C["MERT 抽特徵<br/>[128, 768]"]
    C --> D["Conditional U-Net<br/>(DDPM 反向去噪)"]
    D --> E["譜面矩陣<br/>[96, 4]"]
    E --> F["拼接所有片段"]
    F --> G["📄 輸出 .osu 檔"]
```

### 譜面的矩陣表示

我們把譜面離散化成一個 `[時間, 軌道]` 的整數矩陣：

- **時間軸**：每一拍切成 **12 格**（解析度 1/12 拍），一個訓練片段固定為 **8 拍 = 96 列**。
- **軌道軸**：4K 共 **4 軌**。
- **每格數值**：
  - `0`：空白
  - `1`：單點按鍵（或長條的起點）
  - `2`：長條（hold）的持續部分

訓練時矩陣會 one-hot 成 `[3, 96, 4]` 並映射到 `[-1, 1]`，作為擴散模型的影像輸入。

### 模型架構重點

- **條件式擴散（DDPM）**：`T = 1000` 步、線性 beta 排程（`1e-4 → 0.02`），訓練目標是預測加入的雜訊（MSE loss）。
- **非對稱 U-Net**：下採樣／上採樣只壓縮與還原**時間軸**，刻意**保留 4 軌道軸的解析度**，避免軌道資訊被混在一起。
- **Cross-Attention 注入音樂條件**：在 Bottleneck 與上採樣後段各放一層 Cross-Attention，
  以譜面特徵為 `Query`、MERT 音樂特徵為 `Key / Value`，讓生成的譜面對齊音樂律動。

---

## 📁 專案結構

```
MIR_期末報告/
├── osu_DDPM.ipynb            # ⭐ 操作入口：依序執行 4 個 cell 即可跑完整條管線
├── Code/
│   ├── DDPM_Config.py        # DDPM 超參數、beta 排程、前向加噪 q_noise_x0()
│   ├── Preprocessing.py      # .osu 解析、切片、MERT 特徵抽取
│   ├── Model.py              # ResBlock / CrossAttentionBlock / 條件式 U-Net
│   ├── Train.py              # Dataset 定義與訓練迴圈 train_ddpm()
│   └── Inference.py          # 反向採樣、生成完整譜面、輸出 .osu、pygame 預覽
├── Dataset/
│   ├── Raw_Beatmaps_Dataset/      # 原始 osu! 譜面（.osu + 音檔）
│   └── Processed_Dataset/         # 前處理輸出
│       ├── audio_slices/          #   8 拍音訊片段 (.wav)
│       ├── matrix_slices/         #   8 拍譜面矩陣 (.npy)
│       └── mert_features/         #   MERT 特徵 (.npy)
├── Models/                   # 已附預訓練權重 DDPM_Beatmap_Cond_Model_01.pth；自行訓練也輸出於此
└── Output_Files/             # 推論輸出的矩陣 (.npy) 與譜面 (.osu)，執行後自動產生
```

---

## ⚙️ 環境需求與安裝

- **Python** 3.10+（開發環境為 3.12）
- **GPU / CUDA**：強烈建議（MERT 抽特徵與擴散反向採樣相當吃算力）
- **[ffmpeg](https://ffmpeg.org/)**：`pydub` 讀寫音訊所需，需安裝並加入 PATH

### 安裝相依套件

```bash
# 建議使用獨立的 conda 環境（原作者環境名為 MIR_Final_Project）
conda create -n osu_ddpm python=3.12
conda activate osu_ddpm

# PyTorch（請依你的 CUDA 版本選擇對應指令，見 https://pytorch.org/）
pip install torch

# 其餘相依套件
pip install numpy librosa pydub tqdm transformers madmom pygame scipy
pip install ipykernel ipywidgets   # 在 VS Code / IDE 執行 osu_DDPM.ipynb 所需
```

建議的 `requirements.txt` 內容：

```text
torch
numpy
librosa
pydub
tqdm
transformers
madmom
pygame
scipy
ipykernel
ipywidgets
```

> 在 VS Code 等 IDE 裡執行 notebook 只需 `ipykernel`；`ipywidgets` 是讓 tqdm 進度條正常顯示用的（選配）。若想改用瀏覽器版 Jupyter，再額外安裝 `jupyterlab` 或 `notebook` 即可。

> **安裝小提醒**
> - `madmom` 相依較舊，安裝時可能需要先有 `Cython` 與 C 編譯器；若用較新 Python 版本出現編譯問題，請參考其官方說明。
> - MERT 模型透過 `transformers` 載入時需 `trust_remote_code=True`（程式內已設定），首次執行會自動從 Hugging Face 下載權重。
> - 載入 MERT 時可能出現 `nnAudio` 缺套件的警告——那是 CQT 特徵用的，本專案只取 `last_hidden_state`，**可安全忽略**。

---

## 🚀 使用方式

整個流程都在 [`osu_DDPM.ipynb`](osu_DDPM.ipynb) 中操作。notebook 採「**改參數即可執行**」的設計——
每個 cell 最上方都是一組參數，**你只需要修改這些參數、再執行該 cell，不必更動任何程式碼**。

本專案提供**兩條使用路徑**：

- **方式 A — 直接用內附的預訓練模型推論**：repo 已附上訓練好的權重，丟一首歌就能生成譜面，最快上手（= 執行 Cell 1 + Cell 4）。
- **方式 B — 從頭訓練自己的模型**：完整跑過資料前處理與訓練，再回到方式 A 推論（= 依序執行 Cell 1 → 2 → 3 → 4）。

---

### 方式 A：直接用內附的預訓練模型推論（推薦快速上手）

本 repo 已附上訓練好的權重 [`Models/DDPM_Beatmap_Cond_Model_01.pth`](Models/DDPM_Beatmap_Cond_Model_01.pth)，
因此**可以略過資料前處理與訓練**，直接對任一首歌生成譜面（首次執行仍會自動下載 MERT 權重）。

**操作步驟**：

1. 執行 **Cell 1**（全域設定，通常保持預設即可）。
2. 在 **Cell 4** 設定下列參數，主要是把 `TEST_AUDIO_PATH` 換成你的歌曲、填上 `BPM` 與 `OFFSET_MS`。
3. 執行 **Cell 4**，即會在 `Output_Files/` 產生 `.osu` 譜面（並依設定彈出 pygame 預覽）。

| 參數 | 所在 Cell | 預設值 | 說明 |
| --- | --- | --- | --- |
| `TEST_AUDIO_PATH` | 4 | （範例路徑）| **要生成譜面的歌曲音訊**（`.mp3`/`.ogg` 等），改成自己的檔案路徑 |
| `BPM` | 4 | `138` | 歌曲 BPM；設 `None` 會自動偵測（精度低，不建議）|
| `OFFSET_MS` | 4 | `1400` | 第一拍出現的時間（毫秒）；設 `None` 會自動偵測（不建議）|
| `VISUALIZE` | 4 | `True` | 是否用 pygame 即時預覽生成的譜面 |
| `TRAINED_MODEL_PATH` | 4 | `./Models/DDPM_Beatmap_Cond_Model_01.pth` | 使用的擴散模型權重；預設已指向內附模型 |
| `GENERATED_BEATMAP_SAVE_PATH` | 4 | `./Output_Files` | 生成的矩陣與 `.osu` 輸出資料夾 |
| `MERT_MODEL_NAME` | 1 | `m-a-p/MERT-v1-95M` | 抽特徵用的 MERT 模型，一般免改 |
| `MERT_TARGET_SEQ_LEN` | 1 | `128` | MERT 特徵的序列長度，須與訓練時一致 |

#### 關於 BPM 與 Offset

譜面切片需要正確的 BPM 與起始 offset 才能對齊音樂，**強烈建議手動指定**。若手邊有同一首歌的既有 `.osu`，
可用 notebook 內的 `get_bpm_and_offset()` 小工具直接從該 `.osu` 讀出數值；
若把兩者皆設為 `None`，程式會自動偵測（madmom RNN/DBN），但**精度明顯較低，不建議用於正式生成**。

---

### 方式 B：從頭訓練自己的模型

若想用自己的資料集重新訓練，依序設定並執行 Cell 2、Cell 3，完成後再回到 **方式 A**（Cell 4）推論即可。

**階段一・資料前處理（Cell 2）**：掃描原始譜面、切成 8 拍片段，並以 MERT 抽取音樂特徵，輸出到
`Processed_Dataset/` 下的 `matrix_slices/`、`audio_slices/`、`mert_features/`。

| 參數 | 預設值 | 說明 |
| --- | --- | --- |
| `RAW_DATASET_FOLDER` | `./Dataset/Raw_Beatmaps_Dataset` | 原始 osu! 譜面資料夾 |
| `PROCESSED_DATASET_FOLDER` | `./Dataset/Processed_Dataset` | 前處理結果的輸出資料夾 |

**階段二・訓練擴散模型（Cell 3）**：用前處理結果訓練模型，權重存到 `Models/`。

| 參數 | 預設值 | 說明 |
| --- | --- | --- |
| `TRAIN_DATASET_FOLDER` | `./Dataset/Processed_Dataset` | 訓練資料夾（即階段一的輸出）|
| `EPOCHS` | `50` | 訓練回合數 |
| `BATCH_SIZE` | `16` | 批次大小 |
| `LEARNING_RATE` | `1e-4` | 學習率 |
| `MODEL_NAME` | `DDPM_Beatmap_Cond_Model_01` | 輸出權重的檔名（不含副檔名）|
| `MODEL_SAVE_PATH` | `./Models` | 權重輸出資料夾 |

訓練完成後，回到 **方式 A**，把 Cell 4 的 `TRAINED_MODEL_PATH` 指向你剛產出的 `.pth` 再執行即可。

---

## 📊 資料集

### 譜面資料夾的來源與內容

`Dataset/Raw_Beatmaps_Dataset/` 裡的每個子資料夾，都是**用 osu! 遊戲載入（匯入）譜面後得到的譜面資料夾**——
osu! 的譜面原本以壓縮包 `.osz` 形式發佈，遊戲匯入時會自動解壓縮成一個資料夾。一個典型的譜面資料夾通常包含：

- **音訊檔**（如 `audio.ogg`、`.mp3`）：歌曲本體，前處理時會用來切出音訊片段。
- **一個或多個 `.osu` 檔**：純文字的譜面定義（含 BPM、offset、note 等），同一首歌的不同難度各一個檔。
- **其他附屬檔案**：背景圖（`.jpg`/`.png`）、影片（`.mp4`）、打擊音效樣本（`hitsound`）、storyboard 等。

本專案只讀取其中的 `.osu`（解析譜面）與其 `[General]` 區段指定的音訊檔；其餘檔案會被忽略。
因此若要自備資料，直接把遊戲匯入後的譜面資料夾放進 `Raw_Beatmaps_Dataset/` 即可。

### 篩選條件與規模

訓練資料來自 osu! 社群譜面，篩選條件為：

- 僅取 **4K（4 軌）mania** 譜面
- 僅取 **不變速（單一 BPM）** 的譜面
- 難度約 **1.7 ~ 2.5★**

實際前處理結果：掃描 **1235** 張譜面 → 跳過 **528** 張（非 4K 或變速）→ 留下 **707** 張有效譜面
→ 切出 **31260** 個 8 拍訓練片段。

訓練 50 個 epoch，平均 loss 由 `0.0651` 收斂到 `0.0067`。推論範例（《Bad Apple!!》、BPM 138、offset 1400ms）可生成 `(6048, 4)` 的完整譜面矩陣並輸出 `.osu`。

---

## ⚠️ 限制與注意事項

- 目前**僅支援 4K、不變速**的譜面生成。
- BPM / offset 自動偵測（madmom）**精度有限**，正式使用請手動提供。
- 生成品質受訓練資料難度範圍（1.7~2.5★）限制，難以產出極高難度的細膩譜面。
- 反向採樣為逐步去噪（T=1000），生成整首歌需要數分鐘，建議使用 GPU。

---

## 👥 團隊與致謝

**TEAM 20** — 國立清華大學 音樂資訊檢索（MIR）課程期末專題

| 學號 | 姓名 |
| --- | --- |
| 114062634 | 唐利樺 |
| 114061537 | 魏僑邑 |
| 114064528 | 呂芳廷 |

致謝與引用：

- **MERT** — [m-a-p/MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M)（音樂表徵模型）
- **DDPM** — Ho et al., *Denoising Diffusion Probabilistic Models*, 2020
- **osu!** — [osu! 官方網站](https://osu.ppy.sh/) 與 `.osu` 檔案格式
