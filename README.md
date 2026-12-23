# PartialDet

**PartialDet** is a lightweight object detector built in PyTorch and evaluated on PASCAL VOC 2007+2012 from scratch. It combines a 3-stage partial-convolution backbone, a gated linear-attention encoder, a P4-centered fusion neck, and a sparse tile-based P3 head to balance small-object recall and real-time inference speed.

A trained PASCAL VOC checkpoint is included at [`weights/voc_best.pt`](weights/voc_best.pt) (`3.447M` fused params, `8.585 GFLOPs` at `640×640`).

---

## Architecture Overview

PartialDet follows a **3-Stage + P4 Hub + Sparse Tile P3 + Direct P5** design (`strides = (8, 16, 32)` at inference, with a training-only auxiliary FPN head):

- **Backbone (`PartialNet`, 3-Stage)** — [`model/backbone.py`](model/backbone.py)
  - 2-stage `3×3 s=2` Stem (`3 → 16 → 64`) + `OverlappedPatchify+BN` (`64 → 128`)
  - Stage dims `(128, 128, 256)`, depths `(1, 2, 2)`, kernel sizes `(3, (5, 9), (7, 11))`
  - Stage 0: `PConvBlock` (`pconv_ratio=0.5`, `pconv_convs=2`)
  - Stages 1–2: `PLKConvBlock` (50% large-kernel branch + `SwiGLU`, `bn.weight=0.1`)
- **Encoder & Neck** — [`model/neck.py`](model/neck.py)
  - `LinearAttentionEncoder`: pools `c3/c4` to `64ch` and mixes with `c5` at `20×20`, followed by residual `SPPF` (`LayerScale`), `PEG2d`, `RMSNorm2d`, gated Tuned Softplus Linear Attention (`beta=4.0`, `H=4`, `3×3`/`7×7` DW on `V`), and `SiLU` FFN (`ffn_ratio=1.5`)
  - `FusionNeck`: fuses `SPDDownsample(c3)` + `lat(c4)` + `Up(lat(e5))` with `5×5 InvBN` to output `n3 (40×40)`, `n4 (40×40)`, and `n5 (20×20)`
- **Detection Head (`MultiScaleHead` + `SpatialTileP3Head`)** — [`model/head.py`](model/head.py)
  - **P4 (stride 16, `40×40`)**: `s_feat = split_s(n4) + n3`; DW-Sep `3×3×2` cls branch + dense `3×3→3×3 (96ch)` DFL reg branch (`reg_max=16`)
  - **P5 (stride 32, `20×20`)**: `l_feat = AvgPool2d(2)(split_l(n4)) + n5` (direct `20×20` path, avoiding `20→40→20` interpolation blur); DW-Sep `3×3×2` cls branch + dense `3×3→5×5 (96ch)` DFL reg branch (`reg_max=24`)
  - **P3 (`SpatialTileP3Head`, stride 8)**: 1-kernel router over `s_feat` selects the top-`K=16` (`8×8`, `halo=2`) tiles, gathers `c3` via `grid_sample(nearest)` with a 2D `s_feat` bilinear residual, and applies valid `3×3×2 (64ch)` convs + MatMul DFL (`reg_max=16`)
- **Auxiliary Head (`AuxFPNHead`)** — training only
  - Top-down FPN (`96ch`, `a3/a4/a5`, `reg_max=16`), excluded during `eval()` / `fuse()` with zero inference cost
- **Loss & Training Recipe** — [`loss/detection_loss.py`](loss/detection_loss.py), [`config.yaml`](config.yaml)
  - `TaskAlignedAssigner` (`topk=10, α=0.5, β=6.0`), `slot_ranges=((0, 64), (32, 128), (64, inf))`
  - `TAL-BCE (0.5) + Inner-CIoU (ratio=0.75, 7.5) + DFL (1.5)`
  - `AdamW (fused=True, lr=2e-3, wd=0.05)`, WSD schedule (`stable=0.5`), Progressive Resizing (`384→512→640`), `mixup_prob=0.15`, `close_mosaic=5`, 2-stage aux decay, EMA `0.999`

---

## Experiment Environment

| Component | Spec |
| :--- | :--- |
| **OS** | Ubuntu 26.04.1 LTS (WSL2) |
| **CPU** | AMD Ryzen 5 5600X (6 cores / 12 threads) |
| **RAM** | 11 GiB (Swap 8.0 GiB) |
| **GPU** | RTX 3060 12 GB |
| **Python** | `3.12.16` |
| **PyTorch** | `2.15.0+cu132` (CUDA `13.2`) |
| **Torchvision** | `0.29.2+cu132` |
| **TensorRT** | `11.5.0.63` |

---

## PASCAL VOC From-Scratch Results

Trained on **VOC2007+2012 trainval** (16,551 images, 20 classes) for **100 epochs from scratch** (using **progressive resizing `384→512→640`** to accelerate training), evaluated on **VOC2007 test** (4,952 images) with a clean-room COCO 101-pt evaluator (`conf=0.001, iou=0.6`, input `640×640`).

### Accuracy Comparison (Same Evaluator, 100 Epochs From Scratch)

| Model | Params (M) | FLOPs (G) | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PartialDet** | **3.447** | **8.585** | **0.8143** | **0.6323** | **0.5800** |
| YOLO26n | 2.379 | 5.300 | 0.7776 | 0.6119 | 0.5649 |
| YOLO11n | 2.600 | 6.500 | 0.7795 | 0.6151 | 0.5678 |

- **vs. YOLO26n**: **`+3.67%p` mAP@0.5**, **`+2.04%p` mAP@0.75**, **`+1.51%p` mAP@0.5:0.95**
- **vs. YOLO11n**: **`+3.48%p` mAP@0.5**, **`+1.72%p` mAP@0.75**, **`+1.22%p` mAP@0.5:0.95**
- **Inference-threshold metrics (`conf=0.25, iou=0.45`)**:
  - PartialDet: Precision `0.7475` / Recall `0.8099` / F1 **`0.7775`**
  - YOLO26n: F1 `0.7609`

---

## Inference Latency Comparison (RTX 3060, `640×640`)

| Model | PyTorch BS=1 (FP32, med) | PyTorch BS=16 (FP16) | TRT 11.5 FP16 BS=1 (CUDA Graph) | TRT 11.5 FP16 BS=16 |
| :--- | ---: | ---: | ---: | ---: |
| **PartialDet** | **6.32 ms** | **28.30 ms** | 1.337 ms (748 FPS) | 16.33 ms |
| YOLO26n | 9.68 ms | 38.02 ms | **1.034 ms (967 FPS)** | **13.03 ms** |

PartialDet is **~1.35–1.53× faster** in eager PyTorch (BS=1 / BS=16), while YOLO26n leads slightly under TensorRT FP16 CUDA Graph execution.

---

## Qualitative Comparison: YOLO26n vs. PartialDet

Images from [`outputs/compare_yolo26n_vs_partialdet/`](outputs/compare_yolo26n_vs_partialdet/) (left: **YOLO26n**, right: **PartialDet**).

### Where PartialDet Wins (Dense / Small Objects & Fine Separation)

- **`idx1531` — Vending machine bottles**: YOLO26n `TP=1/19 FP=1` vs. PartialDet `TP=15/19 FP=1` (individual bottles cleanly separated instead of merged into one box).
  ![PartialDet wins idx1531](outputs/compare_yolo26n_vs_partialdet/partialdet_wins_idx1531.jpg)

- **`idx3010` — Aeroplane formation**: YOLO26n `TP=0/6 FP=2` vs. PartialDet `TP=5/6 FP=1` (small planes resolved individually).
  ![PartialDet wins idx3010](outputs/compare_yolo26n_vs_partialdet/partialdet_wins_idx3010.jpg)

- **`idx4384` — Car interior & background crowd**: YOLO26n `TP=1/7 FP=1` (misclassifies car as `motorbike`) vs. PartialDet `TP=6/7 FP=0`.
  ![PartialDet wins idx4384](outputs/compare_yolo26n_vs_partialdet/partialdet_wins_idx4384.jpg)

### Where YOLO26n Wins (Lower False Positives / Cleaner Crowds)

- **`idx0523` — Dogs & person**: YOLO26n `TP=5/5 FP=0` vs. PartialDet `TP=3/5 FP=4` (two dogs misclassified as `sheep` with duplicate boxes).
  ![YOLO26n wins idx0523](outputs/compare_yolo26n_vs_partialdet/yolo26n_wins_idx0523.jpg)

- **`idx1383` — Crowded people**: YOLO26n `TP=11/11 FP=1` vs. PartialDet `TP=8/11 FP=3` (fewer overlapping duplicates in dense crowd).
  ![YOLO26n wins idx1383](outputs/compare_yolo26n_vs_partialdet/yolo26n_wins_idx1383.jpg)

- **`idx2106` — Foreground & background bottles**: YOLO26n `TP=4/4 FP=1` vs. PartialDet `TP=4/4 FP=11` (extra detections on unlabeled background bottles / carton graphics).
  ![YOLO26n wins idx2106](outputs/compare_yolo26n_vs_partialdet/yolo26n_wins_idx2106.jpg)

---

## Quick Start

```bash
# Train PASCAL VOC from scratch
python train.py --save-dir checkpoints

# Resume training
python train.py --save-dir checkpoints --resume checkpoints/last.pt

# Export to ONNX + TensorRT FP16 engine (with uint8 BGR preprocess & EfficientNMS_TRT)
python export_trt.py --weights weights/voc_best.pt

# Run inference (.pt or .engine auto-selected)
python infer.py --weights weights/voc_best.pt --source path/to/image.jpg
```

---

## TODO

- [ ] Train and evaluate PartialDet on **COCO 2017** (`train2017` / `val2017`) using [`config_coco.yaml`](config_coco.yaml)

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Citation

If you find this project useful, please consider citing it:

```bibtex
@misc{partialdet2026,
  author       = {jws92},
  title        = {PartialDet: A Lightweight Partial-Convolution Object Detector},
  year         = {2026},
  howpublished = {\url{https://github.com/jws92/PartialDet}}
}
```
