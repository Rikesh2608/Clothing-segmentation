# Run Guide — ClothSeg-Retrieval

Run all commands from the **project root** (`Clothing-segmentation`).

> **Prerequisites:** Because large binaries are not stored in Git, ensure you have either trained/placed `checkpoints/best_model/checkpoint.pt` (and optionally built `embeddings/` + `outputs/clothing_crops/` via `scripts/build_faiss_index.py`) before launching the server. See [README.md](README.md#what-is-missing-excluded-large-assets) for details.

---

## 1. Environment Setup (First Time)

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Start the Backend (Terminal 1 — Port `5000`)

### Windows PowerShell
```powershell
.\.venv\Scripts\Activate.ps1
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python backend/app.py
```

### Linux / macOS
```bash
source .venv/bin/activate
export KMP_DUPLICATE_LIB_OK="TRUE"
python backend/app.py
```

Verify the backend is healthy (loads `SegFormer-B2`, `DINOv2`, and `FAISS` once at startup):

```powershell
# PowerShell:
Invoke-RestMethod http://localhost:5000/api/health
```
```bash
# Linux / macOS:
curl http://localhost:5000/api/health
```

---

## 3. Start the Frontend (Terminal 2 — Port `5173`)

```bash
cd frontend
npm install   # first time only
npm run dev
```

Open **`http://localhost:5173`** in your browser.

---

## 4. Rebuild Dataset, Model & FAISS Index (When Missing)

```bash
# 1. Download dataset via Kaggle CLI (requires ~/.kaggle/kaggle.json)
python scripts/download_dataset.py --dest data

# 2. Generate semantic masks + train/val/test splits + verify
python scripts/prepare_dataset.py

# 3. Train SegFormer-B2 (single GPU)
python src/segmentation/train.py

# 4. Build garment crops + 273k-scale FAISS catalog index
python scripts/build_faiss_index.py --catalog_dir data/images --checkpoint checkpoints/best_model
```

---

## 5. Custom Port Configuration (Optional)

If port `5000` is already in use, set `FLASK_PORT=5001` for the backend and `VITE_BACKEND_URL=http://localhost:5001` for Vite:

```powershell
# Terminal 1 (Backend - PowerShell)
$env:FLASK_PORT="5001"
python backend/app.py
```

```powershell
# Terminal 2 (Frontend - PowerShell)
$env:VITE_BACKEND_URL="http://localhost:5001"
cd frontend
npm run dev
```
