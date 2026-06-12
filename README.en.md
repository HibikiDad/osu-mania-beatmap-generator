<div align="center">

# 🎹 OSU! mania Beatmap Generator

**Automatically generate osu!mania 4K beatmaps from song audio using a conditional DDPM**

[繁體中文](README.md) | **English**

</div>

---

## 📖 Overview

This project is the final project (**TEAM 20**) for the *Music Information Retrieval (MIR)* course at National Tsing Hua University.

We frame **automatic rhythm-game charting** as a **conditional generation problem**: given a song's audio,
the model produces an osu!mania 4-key (4K) beatmap that matches the music. The core idea is a
**conditional diffusion model (Conditional DDPM)** — using musical features extracted by
[MERT](https://huggingface.co/m-a-p/MERT-v1-95M) as the condition, a U-Net iteratively denoises pure
noise into a matrix representing the chart, which is finally exported as a playable `.osu` file.

---

## 🧠 How It Works

The full pipeline:

```mermaid
flowchart LR
    A["🎵 Song audio<br/>(.mp3 / .ogg)"] --> B["Slice into 8-beat chunks<br/>(12 rows/beat = 96 rows)"]
    B --> C["MERT features<br/>[128, 768]"]
    C --> D["Conditional U-Net<br/>(DDPM reverse sampling)"]
    D --> E["Beatmap matrix<br/>[96, 4]"]
    E --> F["Concatenate all chunks"]
    F --> G["📄 Export .osu file"]
```

### Matrix representation of a chart

A beatmap is discretized into an integer matrix of shape `[time, lane]`:

- **Time axis**: each beat is divided into **12 rows** (1/12-beat resolution); one training chunk is fixed at **8 beats = 96 rows**.
- **Lane axis**: 4K means **4 lanes**.
- **Cell values**:
  - `0`: empty
  - `1`: a tap note (or the head of a hold note)
  - `2`: the sustained body of a hold note

During training the matrix is one-hot encoded to `[3, 96, 4]` and mapped to `[-1, 1]` as the image input to the diffusion model.

### Model highlights

- **Conditional diffusion (DDPM)**: `T = 1000` steps, linear beta schedule (`1e-4 → 0.02`), trained to predict the added noise (MSE loss).
- **Asymmetric U-Net**: down/up-sampling only compresses and restores the **time axis**, deliberately **preserving the resolution of the 4 lanes** so lane information is not blurred together.
- **Cross-Attention for musical conditioning**: one Cross-Attention layer at the bottleneck and one in the late upsampling stage, with the chart features as `Query` and MERT features as `Key / Value`, aligning the generated chart with the music.

---

## 📁 Project Structure

```
MIR_期末報告/
├── osu_DDPM.ipynb            # ⭐ Entry point: run the 4 cells in order for the full pipeline
├── Code/
│   ├── DDPM_Config.py        # DDPM hyperparameters, beta schedule, forward noising q_noise_x0()
│   ├── Preprocessing.py      # .osu parsing, slicing, MERT feature extraction
│   ├── Model.py              # ResBlock / CrossAttentionBlock / Conditional U-Net
│   ├── Train.py              # Dataset definition and training loop train_ddpm()
│   └── Inference.py          # Reverse sampling, full-song generation, .osu export, pygame preview
├── Dataset/
│   ├── Raw_Beatmaps_Dataset/      # Raw osu! beatmaps (.osu + audio)
│   └── Processed_Dataset/         # Preprocessing outputs
│       ├── audio_slices/          #   8-beat audio chunks (.wav)
│       ├── matrix_slices/         #   8-beat chart matrices (.npy)
│       └── mert_features/         #   MERT features (.npy)
├── Models/                   # Ships the pre-trained DDPM_Beatmap_Cond_Model_01.pth; your own training also lands here
└── Output_Files/             # Generated matrices (.npy) and charts (.osu), created at runtime
```

---

## ⚙️ Requirements & Installation

- **Python** 3.10+ (developed on 3.12)
- **GPU / CUDA**: strongly recommended (MERT feature extraction and diffusion sampling are compute-heavy)
- **[ffmpeg](https://ffmpeg.org/)**: required by `pydub` for audio I/O; install it and add it to PATH

### Install dependencies

```bash
# A dedicated conda env is recommended (the original env was named MIR_Final_Project)
conda create -n osu_ddpm python=3.12
conda activate osu_ddpm

# PyTorch (pick the command matching your CUDA version, see https://pytorch.org/)
pip install torch

# Remaining dependencies
pip install numpy librosa pydub tqdm transformers madmom pygame scipy
pip install ipykernel ipywidgets   # needed to run osu_DDPM.ipynb in VS Code / an IDE
```

Suggested `requirements.txt`:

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

> Running the notebook in an IDE like VS Code only needs `ipykernel`; `ipywidgets` is optional and just makes tqdm progress bars render properly. If you prefer the browser-based Jupyter, additionally install `jupyterlab` or `notebook`.

> **Installation notes**
> - `madmom` has older dependencies and may require `Cython` and a C compiler at install time; if you hit build issues on newer Python versions, check its official docs.
> - MERT is loaded via `transformers` with `trust_remote_code=True` (already set in the code); weights download from Hugging Face on first run.
> - You may see an `nnAudio` missing-package warning when loading MERT — that is for CQT features; this project only uses `last_hidden_state`, so it is **safe to ignore**.

---

## 🚀 Usage

Everything is driven from [`osu_DDPM.ipynb`](osu_DDPM.ipynb). The notebook is **parameter-driven**:
each cell starts with a small block of parameters, and **you only edit those parameters and run the cell — no code changes required**.

There are **two ways** to use this project:

- **Path A — Inference with the bundled pre-trained model**: weights ship with the repo, so you can generate a chart from any song right away (= run Cell 1 + Cell 4). Fastest way to get started.
- **Path B — Train your own model from scratch**: run the full preprocessing and training pipeline, then return to Path A (= run Cell 1 → 2 → 3 → 4).

---

### Path A: Inference with the bundled pre-trained model (recommended quick start)

This repo ships a trained checkpoint at [`Models/DDPM_Beatmap_Cond_Model_01.pth`](Models/DDPM_Beatmap_Cond_Model_01.pth),
so you can **skip preprocessing and training** and generate a chart for any song directly (MERT weights are still downloaded automatically on first run).

**Steps:**

1. Run **Cell 1** (global settings; usually leave at defaults).
2. In **Cell 4**, set the parameters below — mainly point `TEST_AUDIO_PATH` at your song and fill in `BPM` and `OFFSET_MS`.
3. Run **Cell 4**. A `.osu` chart appears under `Output_Files/` (and a pygame preview pops up if enabled).

| Parameter | Cell | Default | Description |
| --- | --- | --- | --- |
| `TEST_AUDIO_PATH` | 4 | (example path) | **Song audio to chart** (`.mp3`/`.ogg`, etc.); change it to your own file |
| `BPM` | 4 | `138` | Song BPM; set to `None` for auto-detection (low accuracy, not recommended) |
| `OFFSET_MS` | 4 | `1400` | Time of the first beat (ms); set to `None` for auto-detection (not recommended) |
| `VISUALIZE` | 4 | `True` | Whether to preview the generated chart with pygame |
| `TRAINED_MODEL_PATH` | 4 | `./Models/DDPM_Beatmap_Cond_Model_01.pth` | Diffusion weights to use; defaults to the bundled model |
| `GENERATED_BEATMAP_SAVE_PATH` | 4 | `./Output_Files` | Output folder for the matrix and `.osu` |
| `MERT_MODEL_NAME` | 1 | `m-a-p/MERT-v1-95M` | MERT model used for features; normally unchanged |
| `MERT_TARGET_SEQ_LEN` | 1 | `128` | MERT feature sequence length; must match training |

#### About BPM & Offset

Slicing requires a correct BPM and starting offset to stay aligned with the music, so **manual values are strongly recommended**.
If you have an existing `.osu` for the same song, use the `get_bpm_and_offset()` helper in the notebook to read the values straight from that `.osu`.
If both are set to `None`, the code auto-detects them (madmom RNN/DBN), but its **accuracy is noticeably lower and not recommended for production**.

---

### Path B: Train your own model from scratch

To retrain on your own dataset, set and run Cell 2 then Cell 3, and finally return to **Path A** (Cell 4) for inference.

**Stage 1 · Data preprocessing (Cell 2):** scans raw beatmaps, slices them into 8-beat chunks, and extracts MERT features
into `matrix_slices/`, `audio_slices/`, and `mert_features/` under `Processed_Dataset/`.

| Parameter | Default | Description |
| --- | --- | --- |
| `RAW_DATASET_FOLDER` | `./Dataset/Raw_Beatmaps_Dataset` | Folder of raw osu! beatmaps |
| `PROCESSED_DATASET_FOLDER` | `./Dataset/Processed_Dataset` | Output folder for the preprocessed data |

**Stage 2 · Train the diffusion model (Cell 3):** trains on the preprocessed data and saves weights to `Models/`.

| Parameter | Default | Description |
| --- | --- | --- |
| `TRAIN_DATASET_FOLDER` | `./Dataset/Processed_Dataset` | Training folder (the output of Stage 1) |
| `EPOCHS` | `50` | Number of training epochs |
| `BATCH_SIZE` | `16` | Batch size |
| `LEARNING_RATE` | `1e-4` | Learning rate |
| `MODEL_NAME` | `DDPM_Beatmap_Cond_Model_01` | Output weight filename (without extension) |
| `MODEL_SAVE_PATH` | `./Models` | Output folder for the weights |

Once training finishes, return to **Path A** and point Cell 4's `TRAINED_MODEL_PATH` at your freshly produced `.pth` to generate charts.

---

## 📊 Dataset

### Where the beatmap folders come from

Each subfolder under `Dataset/Raw_Beatmaps_Dataset/` is a **beatmap folder obtained after importing a beatmap into the osu! game**.
osu! beatmaps are distributed as compressed `.osz` packages, which the game automatically decompresses into a folder on import. A typical beatmap folder usually contains:

- **An audio file** (e.g. `audio.ogg`, `.mp3`): the song itself, used to slice audio chunks during preprocessing.
- **One or more `.osu` files**: plain-text chart definitions (BPM, offset, notes, etc.), one file per difficulty of the same song.
- **Other assets**: background image (`.jpg`/`.png`), video (`.mp4`), hitsound samples, storyboard, etc.

This project only reads the `.osu` files (to parse the chart) and the audio file referenced in their `[General]` section; everything else is ignored.
So to use your own data, just drop game-imported beatmap folders into `Raw_Beatmaps_Dataset/`.

### Filtering criteria and scale

Training data comes from community osu! beatmaps, filtered by:

- **4K (4-lane) mania** charts only
- **Constant tempo (single BPM)** charts only
- Difficulty around **1.7 – 2.5★**

Actual preprocessing result: scanned **1235** beatmaps → skipped **528** (non-4K or variable tempo) →
kept **707** valid charts → produced **31260** 8-beat training chunks.

Trained for 50 epochs, with average loss converging from `0.0651` to `0.0067`. In the inference example
(*Bad Apple!!*, BPM 138, offset 1400ms) the model generates a full `(6048, 4)` beatmap matrix and exports a `.osu`.

---

## ⚠️ Limitations & Notes

- Currently supports **4K, constant-tempo** charts only.
- Automatic BPM / offset detection (madmom) has **limited accuracy**; provide them manually for serious use.
- Generation quality is bounded by the training difficulty range (1.7–2.5★); very high-difficulty intricate charts are hard to produce.
- Reverse sampling is step-by-step denoising (T=1000), so a full song takes several minutes — a GPU is recommended.

---

## 👥 Team & Acknowledgements

**TEAM 20** — Music Information Retrieval (MIR) final project, National Tsing Hua University

| Student ID | Name |
| --- | --- |
| 114062634 | 唐利樺 |
| 114061537 | 魏僑邑 |
| 114064528 | 呂芳廷 |

Acknowledgements & references:

- **MERT** — [m-a-p/MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) (music representation model)
- **DDPM** — Ho et al., *Denoising Diffusion Probabilistic Models*, 2020
- **osu!** — [osu! official site](https://osu.ppy.sh/) and the `.osu` file format
