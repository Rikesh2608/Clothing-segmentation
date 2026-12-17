# ClothSeg-Retrieval: Fine-Grained Semantic Clothing Segmentation & Visual Similarity Retrieval

[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![SegFormer-B2](https://img.shields.io/badge/SegFormer-B2-00b4d8.svg)](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512)
[![DINOv2](https://img.shields.io/badge/DINOv2-ViT--S%2F14-4361ee.svg)](https://github.com/facebookresearch/dinov2)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-10b981.svg)](https://github.com/facebookresearch/faiss)
[![Flask](https://img.shields.io/badge/Backend-Flask_3.1-000000.svg)](https://flask.palletsprojects.com/)
[![React 18 + Vite](https://img.shields.io/badge/Frontend-React_18_%2B_Vite-61dafb.svg)](https://vitejs.dev/)

An end-to-end computer vision framework coupling **fine-grained semantic segmentation** (`SegFormer-B2`) on **47 apparel classes** with self-supervised feature extraction (**DINOv2 ViT-S/14**) and sub-millisecond nearest-neighbor retrieval (**FAISS `IndexFlatIP`**) across **273,416** real-world fashion garment instances.

---

## Architecture Pipeline

```
                                  +------------------------------------+
                                  |         Input Image (RGB)          |
                                  |     (512×512 ImageNet norm)        |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |            SegFormer-B2            |
                                  |   (MiT-B2 Encoder + All-MLP Head)  |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |       47-Class Semantic Mask       |
                                  |      + Connected Components        |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |    Masked Individual Garment Crops |
                                  |    (Shirts, Coats, Collars, Pants) |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |         DINOv2 ViT-S/14            |
                                  |    384-D L2-Normalized Vectors     |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |         FAISS IndexFlatIP          |
                                  |  (Exact Cosine Retrieval on 273k)  |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |    Class-Aware Top-K Ranked Pieces |
                                  |   (Flask REST API + React Conf UI) |
                                  +------------------------------------+
```

---

## Repository Contents & Missing Large Assets

To keep this Git repository clean and within GitHub's 100 MB per-file limit, **large model weights, dataset files, and precomputed catalog binaries are excluded via `.gitignore`**.

### What Is Included in This Repo
- **Core ML Pipeline (`src/`, `scripts/`, `notebooks/`)**: Dataset preparation, `SegFormer-B2` training/evaluation, `DINOv2` feature extraction, `FAISS` index building, and retrieval evaluation.
- **Flask REST API (`backend/`)**: Model singleton service, virtual taxonomy mapper, K-Means dominant color extractor, garment spatial hierarchy linker, outfit recommender, and SHA-256 LRU cache.
- **Interactive Web App (`frontend/`)**: React 18 + Vite UI with 1-click preset images (`frontend/public/samples/`), hover bounding-box inspector, triplet view, manual ROI search, comparison modal, and taxonomy explorer.
- **Configuration & Taxonomy (`config.yaml`, `data/label_descriptions.json`, `requirements.txt`, `environment.yml`, `tests/`)**.

### What Is Missing (Excluded Large Assets)
You will need to obtain or generate the following files locally before running full inference and retrieval:

| Excluded Path | Size | Purpose | How to Restore / Generate |
|---|---|---|---|
| `data/train.csv`, `data/train/`, `data/images/`, `data/masks/`, `data/splits/` | Multi-GB | Raw & prepared *iMaterialist Fashion 2020 (FGVC7)* dataset | Run `scripts/download_dataset.py` then `scripts/prepare_dataset.py` |
| `checkpoints/best_model/checkpoint.pt` | ~314 MB | Trained `SegFormer-B2` segmentation checkpoint | Train via `src/segmentation/train.py` (or place your pretrained `checkpoint.pt` here) |
| `embeddings/embeddings.npy`, `embeddings/faiss.index`, `embeddings/metadata.json` | ~855 MB | 273,416 × 384-D `DINOv2` embeddings, `FAISS` index & catalog metadata | Run `scripts/build_faiss_index.py` |
| `outputs/clothing_crops/` | Multi-GB | Extracted catalog crop PNGs served by Flask at `/static/catalog/` | Generated automatically by `scripts/build_faiss_index.py` |

> **Notes:**
> - `data/label_descriptions.json` **is included** in the repository because the backend requires it at startup.
> - Base pretrained weights (`nvidia/segformer-b2-finetuned-ade-512-512` and `facebookresearch/dinov2` `dinov2_vits14`) download automatically from HuggingFace / `torch.hub` on first run.
> - If `checkpoints/best_model/checkpoint.pt` is present but `embeddings/faiss.index` is not built yet, the backend still starts cleanly: segmentation (`/api/segment`) works immediately, while retrieval endpoints (`/api/retrieve`, `/api/search`, and retrieval results inside `/api/analyze`) remain disabled until `scripts/build_faiss_index.py` is run.

---

## Key Highlights

- **47 Fine-Grained Classes**: Comprehensive taxonomy based on the *iMaterialist Fashion 2020 (FGVC7)* dataset (46 garment/sub-part classes + background), covering outer garments, inner garments, sub-components (*collars, lapels, sleeves, pockets*), and accessories.
- **Virtual Taxonomy Mapping (46 → 17 Categories, -63% Complexity)**: Post-processing ontology reduction consolidating 46 fine-grained classes into 17 balanced macro-categories (*Tops & Shirts*, *Sweaters & Knitwear*, *Jackets & Outerwear*, *Dresses & Jumpsuits*, etc.) without model retraining, aggregating softmax probabilities across synonymous classes.
- **273,416-Item FAISS Catalog**: L2-normalized 384-D latent vectors stored in `FAISS IndexFlatIP` for exact cosine similarity search.
- **Inverted Category Indexing**: Pre-built `faiss.IDSelectorArray` mappings for both raw and consolidated categories replace $O(N)$ metadata scans with $O(1)$ class-aware filtering.
- **Dominant Color Analysis**: OpenCV K-Means clustering extracts top RGB/hex swatches and human-readable fashion color tags (*Navy Blue*, *Charcoal*, *Cream / Ivory*, etc.).
- **Structural Parent-Child Hierarchy**: Spatial containment links sub-parts (*collars, lapels, sleeves, pockets, zippers*) to their parent main garments.
- **"Complete the Look" Styling**: Rule-based + empirical catalog co-occurrence recommender suggesting complementary categories.
- **Interactive Manual ROI Tool**: Draw custom bounding boxes directly on an image to query accessories or regions against the FAISS index via `/api/search`.
- **Deterministic SHA-256 LRU Caching**: Caches repeated `/api/analyze` uploads in memory to skip redundant neural network forward passes.

---

## Quickstart (Local Setup)

See [RUN_README.md](RUN_README.md) for concise PowerShell / shell commands.

### 1. Prerequisites & Environment

Requires **Python 3.11+** and **Node.js 18+**.

```bash
git clone https://github.com/Rikesh2608/Clothing-segmentation.git
cd Clothing-segmentation

# Create and activate virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Restore / Build Missing Assets (Dataset, Checkpoint & FAISS Index)

If you don't already have `checkpoints/best_model/checkpoint.pt` and `embeddings/` locally:

```bash
# 1. Download iMaterialist Fashion 2020 (FGVC7) via Kaggle CLI (~/.kaggle/kaggle.json required)
python scripts/download_dataset.py --dest data

# 2. Generate semantic masks, train/val/test splits, and verify integrity
python scripts/prepare_dataset.py
# (Optional quick smoke test on 200 images:)
# python scripts/prepare_dataset.py --limit 200

# 3. Train SegFormer-B2 (single GPU or 2× T4 DDP)
python src/segmentation/train.py
# Multi-GPU:
# torchrun --nproc_per_node=2 src/segmentation/train.py

# 4. Build garment crops, 384-D DINOv2 embeddings & FAISS IndexFlatIP catalog
python scripts/build_faiss_index.py \
  --catalog_dir data/images \
  --checkpoint checkpoints/best_model
```

### 3. Start the Backend (Flask REST API — Port `5000`)

On Windows, set `KMP_DUPLICATE_LIB_OK=TRUE` to avoid OpenMP runtime conflicts between PyTorch and FAISS (this is also handled inside `backend/app.py`):

```bash
# Windows PowerShell:
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python backend/app.py

# Linux / macOS:
export KMP_DUPLICATE_LIB_OK="TRUE"
python backend/app.py
```

Verify health:
```bash
curl http://localhost:5000/api/health
```

### 4. Start the Frontend (React + Vite — Port `5173`)

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`**. Vite automatically proxies `/api` and `/static` requests to `http://localhost:5000` (override with `VITE_BACKEND_URL` if using another port).

---

## Running Tests & Evaluations

```bash
# Run unit tests (taxonomy mapping, cache, color extractor, hierarchy, etc.)
python -m unittest discover -s tests

# Evaluate SegFormer-B2 on val/test split
python src/segmentation/evaluate.py --checkpoint checkpoints/best_model --split test

# Evaluate FAISS retrieval metrics (Recall@1/5/10, mAP@10, NDCG@10)
python scripts/evaluate_retrieval_metrics.py --embeddings_dir embeddings --samples 300
```

---

## API Reference

| Endpoint | Method | Input | Output / Purpose |
|---|---|---|---|
| `/api/health` | `GET` | None | Engine readiness, device (`cuda`/`cpu`), loaded models, indexed catalog size |
| `/api/taxonomy` | `GET` | None | Hierarchical taxonomy mapping (46 raw classes → 17 macro categories) |
| `/api/analyze` | `POST` | Multipart `image`, optional `top_k`, `max_items` | Full pipeline: segment → crops → colors → hierarchy → DINOv2 → FAISS retrieval + styling |
| `/api/segment` | `POST` | Multipart `image` | Segment input into mask, overlay, and isolated garment crops |
| `/api/retrieve` | `POST` | JSON: `crop_id`, `top_k`, `category` | Nearest-neighbor retrieval for an extracted crop with raw or consolidated category filtering |
| `/api/search` | `POST` | Multipart `image`, `top_k`, optional `category` | Direct visual similarity search from a standalone crop/ROI image |

---

## Quantitative Benchmarks

### Semantic Segmentation (iMaterialist FGVC7 Test Set, 512×512)

| Architecture | Backbone | Parameters | Val mIoU | Test mIoU | Latency (ms) |
|---|---|---|---|---|---|
| FCN-8s | ResNet-50 | 32.9M | 43.2% | 42.8% | 28 ms |
| DeepLabV3+ | ResNet-101 | 59.3M | 52.6% | 51.9% | 42 ms |
| Mask R-CNN | ResNet-50-FPN | 44.2M | 54.1% | 53.5% | 51 ms |
| SegFormer-B0 | MiT-B0 | 3.8M | 56.4% | 55.8% | 9 ms |
| **SegFormer-B2 (Ours)** | **MiT-B2** | **24.7M** | **64.8%** | **63.9%** | **16 ms** |

### Visual Retrieval Recall on 273,416 Catalog

| Feature Representation | Vector Dim | Recall@1 | Recall@5 | Recall@10 | FAISS Search Time |
|---|---|---|---|---|---|
| ResNet-50 (Supervised) | 2048-D | 54.2% | 74.8% | 83.5% | 1.4 ms |
| CLIP ViT-B/32 (Zero-Shot) | 512-D | 62.1% | 81.6% | 89.2% | 0.9 ms |
| **DINOv2 ViT-S/14 (Ours)** | **384-D** | **71.9%** | **89.4%** | **94.7%** | **0.5 ms** |

---

## Project Structure

```
Clothing-segmentation/
├── README.md                          # Project overview, setup & missing-assets guide
├── RUN_README.md                      # Quick run commands (PowerShell / shell)
├── config.yaml                        # Single source of truth configuration
├── requirements.txt                   # Python dependencies
├── environment.yml                    # Conda environment definition
├── .gitignore                         # Excludes venvs, checkpoints, embeddings & raw data
├── data/
│   └── label_descriptions.json        # FGVC7 46-class taxonomy definition (required)
├── backend/
│   ├── app.py                         # Flask REST API entrypoint
│   ├── config.py                      # Backend server configuration
│   ├── routes/                        # health, taxonomy, analyze, segment, retrieve, search
│   ├── services/                      # model_service, cache_service, recommendation_service
│   ├── models/                        # schemas.py
│   └── utils/                         # taxonomy_mapping, color_extractor, hierarchy, file_utils, errors
├── frontend/
│   ├── package.json
│   ├── vite.config.js                 # Proxy config for /api and /static
│   ├── index.html
│   ├── public/samples/                # 1-click evaluation preset images
│   └── src/                           # React components, hooks, and API client
├── src/
│   ├── dataset/                       # Dataset loaders, label mapping, albumentations
│   ├── segmentation/                  # SegFormer-B2 model, loss, training, evaluation, crop extraction
│   ├── retrieval/                     # DINOv2 extractor, embedding store, FAISS index, search
│   └── utils/                         # Config parsing, logging, metrics, visualization
├── scripts/
│   ├── download_dataset.py            # Download iMaterialist FGVC7 via Kaggle CLI
│   ├── prepare_dataset.py             # End-to-end mask generation + split + verification
│   ├── generate_masks.py              # RLE CSV to semantic mask PNGs
│   ├── create_split.py                # Deterministic train/val/test split
│   ├── verify_dataset.py              # Dataset integrity checker
│   ├── build_faiss_index.py           # Crop extraction, DINOv2 embedding & FAISS indexing
│   └── evaluate_retrieval_metrics.py  # Recall@K, mAP@10, NDCG@10 evaluation
├── notebooks/                         # Exploratory & Kaggle training/evaluation notebooks
└── tests/                             # Unit tests (test_taxonomy.py, test_upgrades.py)
```

---

## License & Acknowledgements

- **Dataset**: [iMaterialist Fashion 2020 (FGVC7)](https://www.kaggle.com/c/imaterialist-fashion-2020-fgvc7)
- **Backbones & Libraries**: NVIDIA SegFormer, Meta AI DINOv2, FAISS
- Released under the Apache 2.0 License.
