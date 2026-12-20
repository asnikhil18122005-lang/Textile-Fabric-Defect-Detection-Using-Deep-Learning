# TextileVision-QC — Fabric Defect Inspection

A local-first textile quality application with a React/TypeScript operator console, FastAPI backend, image quality checks, an independent fabric-vs-non-fabric gate, model registry, inspection history, reports, and a YOLOv8 inference service.

## Exact 8 Defect Classes (Canonical ID Order `0..7`)

All model YAML files, `inference/schemas.py`, database seeds, and evaluation reports use this exact order:

| ID | Code | Display Name | Archive Folder |
|---|---|---|---|
| `0` | `broken_stitch` | Broken Stitch | `Broken stitch` |
| `1` | `hole` | Hole | `hole` |
| `2` | `horizontal` | Horizontal | `horizontal` |
| `3` | `lines` | Lines | `lines` |
| `4` | `needle_mark` | Needle Mark | `Needle mark` |
| `5` | `pinched_fabric` | Pinched Fabric | `Pinched fabric` |
| `6` | `stain` | Stain | `stain` |
| `7` | `vertical` | Vertical | `Vertical` |

## Included Datasets & Model Artifacts

- **Original fabric dataset:** `data/archive (1)/Dataset/` (3,067 images: 1,666 `defect free` + 1,401 across the 8 defect folders). Preserved unmodified.
- **Original pseudo-labels:** `data/archive_1_Annotated/` (1,401 files, 1,983 boxes) and `artifacts/models/archive1_annotated_best.pt`. Preserved unmodified.
- **Audited v2 dataset & detector:** `data/archive1_curated_v2_ws/` and `artifacts/models/archive1_curated_v2_best.pt` (`YOLOv8n-Archive1-CuratedV2`, `v2.2-curated`, report at `artifacts/reports/archive1_curated_v2_training.json`).
  - Repairs binary mask noise boxes (`hole`, `horizontal`, `Vertical`), swatch-edge misboxes (`lines`, `hole`), and bottom-bar hallucinated boxes (`stain`), using a source-grouped 70/15/15 split (`2,152` train / `452` val / `459` test).
- **Non-fabric gate dataset & model:**
  - `data/non_fabric_coco_subset/` (`194` visually reviewed non-fabric scenes from COCO 2017 `val2017` — people indoors, desks, rooms, appliances — filtered to exclude textiles/curtains/upholstery, with full license & URL provenance in `manifest.json`; `6` candidates containing prominent textiles were excluded during visual review).
  - `artifacts/models/fabric_gate_v1.pt` (`MobileNetV3-FabricGate`, `v1.0`, report at `artifacts/reports/fabric_gate_training.json`), evaluated separately from the 8-class detector.

## How the Fabric Gate Works (Live Inspection Safety)

Before the 8-class defect detector runs, every frame passes:
1. **Image Quality Gate** (`blur`, `brightness`, `glare`, `contrast`). Failures become `UNUSABLE_FRAME`.
2. **Independent Fabric Gate** (`MobileNetV3-FabricGate`):
   - `NON_FABRIC`: reported as `NOT_ALLOWED` (`decision=UNUSABLE_FRAME`), never `PASS`; defect detection is **skipped**.
   - `UNCERTAIN`: routed to `MANUAL_REVIEW`, never `PASS`.
   - `FABRIC`: defect detector runs; `PASS` is allowed only when the gate confirms `FABRIC` and no defect exceeds configured thresholds.
   - Thresholds (`fabric_gate_enabled`, `fabric_gate_min_conf`, `fabric_gate_non_fabric_conf`) are configurable in **Production Setup -> Configuration** and `PUT /api/v1/config/thresholds`.

## Windows Quick Start

Open PowerShell in `C:\Users\acer\Downloads\FABRIC_CHECK`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:YOLO_CONFIG_DIR="$PWD\.cache\ultralytics"
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second PowerShell window:

```powershell
cd C:\Users\acer\Downloads\FABRIC_CHECK\frontend
npm ci
npm run dev
```

Open <http://localhost:5173>. API docs are at <http://127.0.0.1:8000/docs>. Demo login: `admin` / `ChangeMeAdmin!2026`.

## Non-Fabric Data, Webcam Captures & Retraining

```powershell
# 1. Download/refresh filtered COCO val2017 non-fabric subset (does NOT download 18 GB archive)
.\.venv\Scripts\python.exe -m ml.prepare_non_fabric_dataset download-coco-subset --per-bucket 50

# 2. Optional: add local webcam captures (also available in Live Inspection UI: "Save as FABRIC" / "Save as NON-FABRIC")
.\.venv\Scripts\python.exe -m ml.prepare_non_fabric_dataset add-webcam --image path\to\frame.jpg --label NON_FABRIC

# 3. Train/evaluate the Fabric Gate (saves artifacts/models/fabric_gate_v1.pt)
.\.venv\Scripts\python.exe -m ml.train_fabric_gate --epochs 12 --batch-size 24

# 4. Audit & curate the 8-class dataset into data/archive1_curated_v2_ws
.\.venv\Scripts\python.exe -m ml.audit_and_curate_dataset

# 5. Train & evaluate the versioned 8-class YOLOv8n model (saves artifacts/models/archive1_curated_v2_best.pt)
$env:YOLO_CONFIG_DIR="$PWD\.cache\ultralytics"
.\.venv\Scripts\python.exe -m ml.train_curated_v2_detector --epochs 8 --imgsz 256 --batch 16
```

### Activating or Switching Models

- On backend startup (`backend/app/services/seed.py`), `YOLOv8n-Archive1-CuratedV2` (`v2.2-curated`) is registered and activated automatically when `artifacts/models/archive1_curated_v2_best.pt` and `artifacts/reports/archive1_curated_v2_training.json` are present, while preserving `YOLOv8n-Archive1-Real` (`v2.1-annotated`) in the registry.
- To switch or roll back models via UI: **Models & Monitoring** -> **Deploy** / **Rollback**.
- To activate via API:
  ```powershell
  # List model IDs then deploy
  Invoke-RestMethod http://127.0.0.1:8000/api/v1/models -Headers @{ Authorization = "Bearer $TOKEN" }
  Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/v1/models/<MODEL_ID>/deploy -Headers @{ Authorization = "Bearer $TOKEN" } -ContentType "application/json" -Body '{"notes":"Activate v2.2-curated"}'
  ```

## Known Limitations

- Held-out test metrics for `YOLOv8n-Archive1-CuratedV2` (`256px`, 8 CPU epochs on `459` test images / `384` instances) are `precision=0.5452`, `recall=0.5183`, `F1=0.5314`, `mAP50=0.5249`, `mAP50-95=0.3238`. Thin thread defects (`Lines` mAP50 `0.0683`, `Vertical` `0.2574`, `Horizontal` `0.3084`) lose detail at `256px` and need higher-resolution (`640px`) training with human-drawn boxes before factory deployment.
- `archive (1)` originally contains folder-level labels only; curated v2 boxes combine original YOLO boxes with deterministic morphological/swatch-interior heuristics and visual spot-checks, not pixel-level manual annotation on all 1,401 images.
- `MobileNetV3-FabricGate` was trained on `194` COCO indoor scenes and `318` `archive (1)` fabric crops; adding real captures from your own webcam under target room lighting improves robustness.
- Camera and PLC adapters remain safe local boundaries (`PLC_ACTUATION_ENABLED=false`).

## Run Checks

```powershell
$env:YOLO_CONFIG_DIR="$PWD\.cache\ultralytics"
.\.venv\Scripts\pytest.exe -v
cd frontend; npm run build
```

## PatchCore Unknown-Defect Monitoring

The project now runs a PatchCore anomaly detector alongside the active YOLO detector. YOLO continues to name the known defect classes; PatchCore compares local fabric patches with a memory bank built from 500 defect-free images in `data/archive (1)/Dataset/defect free`. Unfamiliar regions are added to the inspection result and routed to `MANUAL_REVIEW` for an operator to confirm.

- Model artifact: `artifacts/models/patchcore_fabric_v1.pt`
- Training report and threshold calibration: `artifacts/reports/patchcore_fabric_training.json`, `artifacts/reports/patchcore_fabric_region_thresholds.json`
- Registry status: `monitoring` (sidecar); the active YOLO model stays active.
- Train command: `$env:TORCH_HOME="$PWD\.cache\torch"; .\.venv\Scripts\python.exe -m ml.train_patchcore_fabric`
- Evaluation: on 200 held-out normal images and 20 examples from each defect class, image AUROC was `0.706`; at region confidence `0.55`, it localized holes in `20/20` held-out hole images and flagged a region in `17/200` normal images. These are project-split results, not a guarantee for every fabric, camera, or lighting setup.

PatchCore flags unfamiliar regions; it does not assign them a known class name or automatically learn from its own predictions. New confirmed defect examples should be reviewed before adding them to any supervised training set.
