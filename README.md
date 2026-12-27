<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:6366F1,100:22D3EE&height=200&section=header&text=TransformerMIL&fontSize=56&fontColor=ffffff&fontAlignY=36&desc=Breast%20Cancer%20Detection%20from%20Histopathology%20Images&descSize=18&descAlignY=58" alt="TransformerMIL: Breast Cancer Detection from Histopathology Images" width="100%" />

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&size=18&duration=2800&pause=900&color=6366F1&center=true&vCenter=true&width=720&lines=StainGAN+stain+normalization;Phikon+%2B+CTransPath+dual-stream+features;Cross-attention+fusion+%2B+Transformer+MIL;Five-model+ensemble+with+attention+heatmaps" alt="StainGAN, dual-stream features, Transformer MIL, ensemble and attention heatmaps" />

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

![Last commit](https://img.shields.io/github/last-commit/sunil-kulkarni/Capstone?style=flat-square&color=6366F1)
![Repo size](https://img.shields.io/github/repo-size/sunil-kulkarni/Capstone?style=flat-square&color=22D3EE)
![Scope](https://img.shields.io/badge/scope-research%20only-F59E0B?style=flat-square)

**An end-to-end research application that classifies H&E-stained breast histopathology images as<br/>Benign, Malignant or Normal, and shows where the model attended.**

[Demo](#application-preview) · [Features](#key-features) · [Architecture](#architecture) · [Pipeline](#processing-pipeline) · [Setup](#setup) · [Limitations](#research-scope-and-limitations)

</div>

---

## Application Preview

<div align="center">

<img src="https://github.com/user-attachments/assets/ed896fb3-31de-4d92-9ba4-6bb393d191d7" alt="Application dashboard showing image upload and classification results" width="100%" />

<sub><b>Figure 1.</b> Analysis dashboard: image upload, predicted class and per-class confidence.</sub>

<br/><br/>

<img src="https://github.com/user-attachments/assets/e615b0bd-320a-4f31-99ed-cc8a8fef22aa" alt="MIL attention heatmap overlaid on a histopathology image" width="80%" />

<sub><b>Figure 2.</b> MIL attention heatmap. Warmer regions received more attention from the ensemble.</sub>

</div>

---

## Key Features

| Feature | What it does |
| :--- | :--- |
| 🎨 **Stain normalization** | A custom StainGAN reduces colour variation between stained images. |
| 🔬 **Image enhancement** | Unsharp-mask sharpening, then CLAHE on the lightness channel. |
| 🧩 **Overlapping patches** | 256×256 patches with a stride of 128 (50% overlap). |
| 🧠 **Dual-stream features** | Phikon and CTransPath (Swin Transformer) encode every patch. |
| 🔗 **Cross-attention fusion** | Phikon features query CTransPath features. |
| 🗳️ **Five-model ensemble** | Class probabilities from five Transformer MIL models are averaged. |
| 🔥 **Attention heatmaps** | Patch attention is averaged, interpolated and overlaid on the image. |
| ⚡ **Web application** | FastAPI backend with a browser interface; models load concurrently at startup and patches are processed in batches. |

---

## Architecture

```mermaid
flowchart TD
    A(["H&E image upload"]) --> B

    subgraph PRE["1 · Preprocessing"]
        B["StainGAN normalization"] --> C["Sharpening + CLAHE"] --> D["256×256 patches<br/>stride 128"]
    end

    subgraph FEAT["2 · Dual-stream feature extraction"]
        E["Phikon<br/>768-d"]
        F["CTransPath<br/>768-d"]
    end

    D --> E
    D --> F

    subgraph MIL["3 · Transformer MIL (× 5 models)"]
        G["Cross-attention fusion<br/>Q: Phikon · K,V: CTransPath"]
        H["Projection to 128-d"]
        I["2-layer Transformer encoder"]
        J["Gated attention pooling"]
        K["3-class classifier"]
        G --> H --> I --> J --> K
    end

    E --> G
    F --> G

    subgraph OUT["4 · Ensemble output"]
        L["Mean class probabilities"]
        M["Mean attention → heatmap"]
    end

    K --> L
    J --> M
    L --> N(["Benign · Malignant · Normal"])
    M --> O(["Attention overlay"])

    classDef io fill:#6366F1,stroke:#4338CA,color:#ffffff
    class A,N,O io
```

---

## Processing Pipeline

| Stage | Operation | Output |
| :---: | :--- | :--- |
| 1 | StainGAN translates the uploaded image to the target stain appearance | Normalized RGB image |
| 2 | Sharpening and CLAHE enhance local structure and contrast | Enhanced image |
| 3 | The image is tiled into overlapping patches | Bag of *N* patches |
| 4 | Phikon and CTransPath features are concatenated per patch | *N* × 1536 tensor |
| 5 | Each MIL model fuses, encodes and attention-pools the bag | 3 probabilities + *N* attention weights |
| 6 | Outputs of the five models are averaged | Prediction and confidence scores |
| 7 | Attention grid is resized with bicubic interpolation and colour-mapped | Heatmap overlay |

> A 2048×1536 image yields a bag of **165 patches**.

### Why Multiple Instance Learning?

Labels are given per image, not per patch. MIL treats each image as a *bag* of patches and learns which patches matter for the image-level label, so no patch-level annotation is needed.

<details>
<summary><b>Training configuration</b></summary>

<br/>

| Setting | Value |
| :--- | :--- |
| Cross-validation | 5-fold; one model saved per fold (lowest validation loss) |
| Label mapping | Benign → Benign · InSitu + Invasive → Malignant · Normal → Normal |
| Optimizer | AdamW (learning rate 5e-5, weight decay 0.01) |
| Scheduler | Cosine annealing, 60 epochs |
| Loss | Weighted cross-entropy with label smoothing 0.05 |
| Regularization | Dropout 0.3, feature noise, random sampling of up to 256 patches |

</details>

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| Deep learning | PyTorch, torchvision, timm, Hugging Face Transformers |
| Models | StainGAN, Phikon, CTransPath, Transformer MIL |
| Image processing | OpenCV, Pillow, NumPy |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, JavaScript, Tailwind CSS |

---

## Project Structure

> This public repository is a documentation-only portfolio showcase. The implementation, model checkpoints and datasets are maintained separately. The layout below describes the implementation.

```text
Capstone/
├── Histopath/
│   ├── app.py                  # FastAPI server and inference pipeline
│   ├── capstone_ensemble/      # Five MIL checkpoints (brain_0 to brain_4)
│   ├── models/                 # StainGAN generator checkpoint
│   └── static/
│       └── index.html          # Browser interface
├── g_capstone.ipynb            # Stain normalization, embeddings, training
└── requirements.txt
```

---

## Setup

> These steps require access to the separately maintained implementation and checkpoints. A CUDA-capable GPU is recommended.

**Prerequisite:** Python 3.10+

### 1. Download the dataset

[BACH Breast Cancer Histology Images (Kaggle)](https://www.kaggle.com/datasets/truthisneverlinear/bach-breast-cancer-histology-images)

### 2. Clone the repository

```bash
git clone https://github.com/sunil-kulkarni/Capstone.git
cd Capstone
```

### 3. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Cache the pretrained encoders (first run only)

The application loads Phikon and CTransPath in offline mode, so download them once beforehand:

```bash
python -c "from huggingface_hub import snapshot_download, hf_hub_download; snapshot_download('owkin/phikon'); hf_hub_download('jamesdolezal/CTransPath', 'ctranspath.pth')"
```

### 5. Run the application

```bash
cd Histopath
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` in a browser.

---

## Research Scope and Limitations

- Developed around the BACH dataset; it has not been clinically validated.
- Works on individual histology images, not gigapixel whole-slide images.
- Generalization to other scanners, laboratories and staining protocols is not established.
- Attention heatmaps show where the model attended. They are not tumour segmentations or proof of causal reasoning.
- Input images must be at least 256×256 pixels.

> [!CAUTION]
> **Clinical disclaimer:** This project is for research and educational purposes only. It is not a medical device and must not be used for diagnosis, treatment or any clinical decision. Consult a qualified pathologist for medical interpretation.

---

<div align="center">

**TransformerMIL** · Computational pathology research project

[Back to top](#application-preview)

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:6366F1,100:22D3EE&height=100&section=footer" alt="" width="100%" />

</div>
