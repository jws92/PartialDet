import argparse
import ast
import contextlib
import copy
from datetime import datetime
import io
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from dataset import (
    COCODataset,
    NORM_SCALE,
    NORM_SHIFT,
    VOC_CLASSES,
    VOCDataset,
    collate_fn,
    normalize_batch,
    worker_init_fn,
)
from loss.detection_loss import DetectionLoss, box_iou
from loss.nms import decode_predictions
from model.detector import PartialDet


class _TeeStream:
    """Mirror writes to both the original terminal stream and a log file."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()


def collect_model_info(raw_model, img_size=640):
    """Compute raw/fused parameter counts, per-module breakdown, and fused GFLOPs on CPU."""
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    comp_raw = {
        name: sum(p.numel() for p in mod.parameters())
        for name, mod in raw_model.named_children()
    }

    fused_params = None
    comp_fused = {}
    gflops_fused = None
    try:
        mf = copy.deepcopy(raw_model).cpu().eval()
        if hasattr(mf, 'fuse'):
            mf.fuse()
        fused_params = sum(p.numel() for p in mf.parameters())
        comp_fused = {
            name: sum(p.numel() for p in mod.parameters())
            for name, mod in mf.named_children()
        }
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.randn(1, 3, img_size, img_size)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                _ = mf(x)
        gflops_fused = round(fc.get_total_flops() / 1e9, 3)
    except Exception as e:
        gflops_fused = f"N/A ({e})"

    return {
        'model_class': raw_model.__class__.__name__,
        'strides': list(getattr(raw_model, 'strides', ())),
        'params_raw': total_params,
        'params_trainable': trainable_params,
        'params_fused': fused_params,
        'gflops_fused': gflops_fused,
        'component_params_raw': comp_raw,
        'component_params_fused': comp_fused,
    }


def log_run_header(args, device, use_amp, raw_model, criterion, optimizer,
                   train_ds, val_ds, class_names, model_info, log_file_path):
    """Print comprehensive environment, config, model architecture, and parameter summary."""
    gpu_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    gpu_mem = (
        f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB"
        if device.type == 'cuda' else 'N/A'
    )
    eff_bs = args.batch_size * max(1, args.grad_accum)
    decay_n = sum(p.numel() for p in optimizer.param_groups[0]['params'])
    nodecay_n = sum(p.numel() for p in optimizer.param_groups[1]['params']) if len(optimizer.param_groups) > 1 else 0

    sep = "=" * 78
    print(sep, flush=True)
    print(f"Run started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Command     : {' '.join(sys.argv)}", flush=True)
    print(f"Log file    : {log_file_path}", flush=True)
    print(
        f"Environment : Python {platform.python_version()} | PyTorch {torch.__version__} | "
        f"CUDA {torch.version.cuda or 'N/A'} | Device: {gpu_name} ({gpu_mem})",
        flush=True,
    )
    print(sep, flush=True)
    print("[Model Summary]", flush=True)
    fused_str = (
        f"{model_info['params_fused']:,} ({model_info['params_fused'] / 1e6:.3f}M)"
        if isinstance(model_info['params_fused'], int) else str(model_info['params_fused'])
    )
    print(
        f"  Class     : {model_info['model_class']} | Strides: {tuple(model_info['strides'])} | "
        f"Input: 3x{args.img_size}x{args.img_size}",
        flush=True,
    )
    print(
        f"  Params    : Raw {model_info['params_raw']:,} ({model_info['params_raw'] / 1e6:.3f}M) | "
        f"Trainable {model_info['params_trainable']:,} | Fused {fused_str}",
        flush=True,
    )
    print(f"  GFLOPs    : {model_info['gflops_fused']} G (Fused, 1x3x{args.img_size}x{args.img_size})", flush=True)
    print("  Modules   :", flush=True)
    for cname, cnt in model_info['component_params_raw'].items():
        fcnt = model_info['component_params_fused'].get(cname)
        fpart = f" | Fused {fcnt:,} ({fcnt / 1e6:.3f}M)" if isinstance(fcnt, int) else ""
        print(f"    - {cname:<10}: Raw {cnt:>10,} ({cnt / 1e6:.3f}M){fpart}", flush=True)
    print(sep, flush=True)
    print("[Training & Loss Config]", flush=True)
    print(
        f"  Dataset   : {args.dataset.upper()} | Train {len(train_ds):,} imgs | Val {len(val_ds):,} imgs | "
        f"Classes {len(class_names)}",
        flush=True,
    )
    print(
        f"  Schedule  : Epochs {args.epochs} (warmup {args.warmup_epochs}, close_mosaic {args.close_mosaic}) | "
        f"BS {args.batch_size}x{args.grad_accum}={eff_bs} | LR {args.lr} -> {args.min_lr} | "
        f"WD {args.weight_decay} (decay {decay_n:,}, no_decay {nodecay_n:,})",
        flush=True,
    )
    print(
        f"  Runtime   : AMP={use_amp} | EMA={args.ema_decay} | "
        f"Compile={args.compile_mode if args.compile else False} | Workers={args.workers}",
        flush=True,
    )
    print(
        f"  Loss      : bce+ciou_dfl(inner={args.inner_iou_ratio:g}) | "
        f"TAL(topk={criterion.assigner.topk}, a={criterion.assigner.alpha}, b={criterion.assigner.beta}) | "
        f"SlotRanges={criterion.slot_scale_ranges}",
        flush=True,
    )
    print(f"  Args      : {json.dumps(vars(args), ensure_ascii=False)}", flush=True)
    print(sep, flush=True)
    print("[Model Architecture]", flush=True)
    print(raw_model, flush=True)
    print(sep, flush=True)


class ModelEMA:
    def __init__(self, model, decay=0.999, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        ema_fp, src_fp = [], []
        for v, src in zip(self.ema.state_dict().values(), model.state_dict().values()):
            if v.dtype.is_floating_point:
                ema_fp.append(v)
                src_fp.append(src)
            else:
                v.copy_(src)
        if ema_fp:
            torch._foreach_lerp_(ema_fp, src_fp, 1.0 - d)


def build_optimizer(model, lr, weight_decay, fused=False):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith('.bias') or name.endswith('.gamma') or 'norm' in name:
            no_decay.append(p)
        else:
            decay.append(p)
    kwargs = {'lr': lr}
    if fused:
        kwargs['fused'] = True
    return torch.optim.AdamW(
        [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}],
        **kwargs,
    )


def load_pretrained_weights(model, ema, path, device):
    """Load shape-matched weights (e.g. VOC -> COCO skips 20->80 cls_pred heads)."""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and 'ema' in ckpt:
        src = ckpt['ema']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        src = ckpt['model']
    else:
        src = ckpt
    cur = model.state_dict()
    matched = {k: v for k, v in src.items() if k in cur and cur[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)
    ema.ema.load_state_dict(model.state_dict())
    print(f"Loaded pretrained weights from {path} ({len(matched)}/{len(cur)} tensors matched)", flush=True)


def build_scheduler(optimizer, total_steps, warmup_steps, min_lr,
                    schedule='cosine', stable_ratio=0.5):
    """Step-wise LinearLR warmup followed by CosineAnnealingLR or WSD (Warmup-Stable-Decay)."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))
    scheds, milestones = [], []
    if warmup_steps > 0:
        scheds.append(torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps))
        milestones.append(warmup_steps)
    rem = total_steps - warmup_steps
    if schedule == 'wsd':
        stable_steps = max(0, min(int(rem * stable_ratio), rem - 1))
        if stable_steps > 0:
            scheds.append(torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=stable_steps))
            milestones.append(warmup_steps + stable_steps)
            rem -= stable_steps
    scheds.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, rem), eta_min=min_lr))
    return (
        torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=scheds, milestones=milestones)
        if len(scheds) > 1 else scheds[0]
    )


def compute_ap(recalls, precisions, method='coco101'):
    """Compute Average Precision from sorted 1D numpy recall/precision arrays."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    if method == 'coco101':
        x = np.linspace(0.0, 1.0, 101)
        y = np.interp(x, mrec, mpre)
        return float(0.5 * np.sum((y[:-1] + y[1:]) * (x[1] - x[0])))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _match_image_predictions(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, iou_thresholds):
    """COCO-standard score-ordered 1-to-1 greedy matching per IoU threshold -> bool array (P, T)."""
    num_p = pred_boxes.size(0)
    num_t = len(iou_thresholds)
    correct = np.zeros((num_p, num_t), dtype=bool)
    if num_p == 0 or gt_boxes.size(0) == 0:
        return correct

    ious = box_iou(gt_boxes, pred_boxes).numpy()
    same_cls = (gt_labels[:, None] == pred_labels[None, :]).numpy()
    ious = np.where(same_cls, ious, -1.0)

    order = np.argsort(-pred_scores.numpy())
    num_g = gt_boxes.size(0)
    for t_idx, thr in enumerate(iou_thresholds):
        used_gt = np.zeros(num_g, dtype=bool)
        for p in order:
            col = ious[:, p]
            if used_gt.any():
                col = np.where(used_gt, -1.0, col)
            best_g = int(np.argmax(col))
            if col[best_g] >= thr:
                used_gt[best_g] = True
                correct[p, t_idx] = True
    return correct


@torch.no_grad()
def evaluate_map(model, loader, device, class_names=VOC_CLASSES,
                 iou_thresholds=None, conf_thresh=0.001, use_amp=False,
                 nms_method='nms', nms_iou_thresh=0.6, ap_method='coco101'):
    """Evaluate mAP@0.5, mAP@0.75, 101-pt COCO mAP@0.5:0.95, and per-class APs."""
    model.eval()
    num_classes = len(class_names)
    if iou_thresholds is None:
        iou_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    num_thresh = len(iou_thresholds)

    tp_list, conf_list, pred_cls_list = [], [], []
    gt_counts = np.zeros(num_classes, dtype=np.int64)

    strides = getattr(model, 'strides', (16,))
    norm_scale = NORM_SCALE.to(device)
    norm_shift = NORM_SHIFT.to(device)
    term = getattr(sys.stdout, 'stream', sys.stdout)
    for imgs, targets in tqdm(loader, desc='Validating', file=term, leave=False):
        imgs = normalize_batch(imgs.to(device, non_blocking=True), norm_scale, norm_shift)
        with torch.amp.autocast('cuda', enabled=use_amp):
            out = model(imgs)
        cls_logits, reg_preds, p3_out = (out[0], out[1], out[2]) if len(out) == 3 else (out[0], out[1], None)
        dets = decode_predictions(
            cls_logits, reg_preds, strides=strides,
            conf_thresh=conf_thresh, score_thresh=conf_thresh,
            iou_thresh=nms_iou_thresh, method=nms_method, p3_out=p3_out,
        )

        for det, tgt in zip(dets, targets):
            gt_boxes = tgt['boxes']
            gt_labels = tgt['labels']
            if gt_labels.numel() > 0:
                for c_id in gt_labels.tolist():
                    gt_counts[c_id] += 1

            p_boxes = det['boxes'].cpu()
            p_scores = det['scores'].cpu()
            p_labels = det['labels'].cpu()
            if p_boxes.size(0) == 0:
                continue

            tp_img = _match_image_predictions(p_boxes, p_scores, p_labels, gt_boxes, gt_labels, iou_thresholds)
            tp_list.append(tp_img)
            conf_list.append(p_scores.numpy())
            pred_cls_list.append(p_labels.numpy())

    if tp_list:
        tp_all = np.concatenate(tp_list, axis=0)
        conf_all = np.concatenate(conf_list, axis=0)
        cls_all = np.concatenate(pred_cls_list, axis=0)
        sort_idx = np.argsort(-conf_all)
        tp_all = tp_all[sort_idx]
        cls_all = cls_all[sort_idx]
    else:
        tp_all = np.zeros((0, num_thresh), dtype=bool)
        cls_all = np.zeros((0,), dtype=np.int64)

    ap50_list, ap75_list, ap50_95_list = [], [], []
    per_class = {}

    idx50 = iou_thresholds.index(0.5) if 0.5 in iou_thresholds else 0
    idx75 = iou_thresholds.index(0.75) if 0.75 in iou_thresholds else None

    for c in range(num_classes):
        cname = class_names[c]
        n_gt = int(gt_counts[c])
        if n_gt == 0:
            continue
        c_mask = cls_all == c
        if not np.any(c_mask):
            per_class[cname] = {'ap50': 0.0, 'ap50_95': 0.0, 'gt': n_gt}
            ap50_list.append(0.0)
            ap50_95_list.append(0.0)
            if idx75 is not None:
                ap75_list.append(0.0)
            continue

        tp_c = tp_all[c_mask].astype(np.float64)
        tp_cum = np.cumsum(tp_c, axis=0)
        fp_cum = np.cumsum(1.0 - tp_c, axis=0)
        recalls = tp_cum / n_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

        aps_t = [compute_ap(recalls[:, t], precisions[:, t], method=ap_method) for t in range(num_thresh)]
        ap50 = aps_t[idx50]
        ap50_95 = sum(aps_t) / num_thresh
        per_class[cname] = {
            'ap50': round(ap50, 4),
            'ap50_95': round(ap50_95, 4),
            'gt': n_gt,
        }
        ap50_list.append(ap50)
        ap50_95_list.append(ap50_95)
        if idx75 is not None:
            ap75_list.append(aps_t[idx75])

    return {
        'map50': sum(ap50_list) / max(len(ap50_list), 1),
        'map75': sum(ap75_list) / max(len(ap75_list), 1) if ap75_list else 0.0,
        'map50_95': sum(ap50_95_list) / max(len(ap50_95_list), 1),
        'per_class': per_class,
    }


def _import_coco_eval():
    try:
        from faster_coco_eval import COCO, COCOeval_faster as COCOeval
        return COCO, COCOeval
    except ImportError:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        return COCO, COCOeval


@torch.no_grad()
def evaluate_coco(model, loader, device, conf_thresh=0.001, use_amp=False,
                  nms_method='nms', nms_iou_thresh=0.6, coco_gt=None):
    """Official COCOeval (faster-coco-eval C++ backend w/ pycocotools fallback, MMDetection format)."""
    COCO, COCOeval = _import_coco_eval()

    model.eval()
    ds = loader.dataset
    img_size = ds.img_size
    cat_ids_lut = np.asarray(ds.cat_ids, dtype=np.float64)
    img_ids = ds.img_ids
    img_wh = ds.img_wh

    if coco_gt is None:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(ds.ann_path)

    strides = getattr(model, 'strides', (16,))
    norm_scale = NORM_SCALE.to(device)
    norm_shift = NORM_SHIFT.to(device)
    term = getattr(sys.stdout, 'stream', sys.stdout)

    det_chunks = []
    sample_idx = 0
    for imgs, _ in tqdm(loader, desc='Validating (COCO)', file=term, leave=False):
        imgs = normalize_batch(imgs.to(device, non_blocking=True), norm_scale, norm_shift)
        with torch.amp.autocast('cuda', enabled=use_amp):
            out = model(imgs)
        cls_logits, reg_preds, p3_out = (out[0], out[1], out[2]) if len(out) == 3 else (out[0], out[1], None)
        dets = decode_predictions(
            cls_logits, reg_preds, strides=strides,
            conf_thresh=conf_thresh, score_thresh=conf_thresh,
            iou_thresh=nms_iou_thresh, method=nms_method, max_det=100, p3_out=p3_out,
        )
        for det in dets:
            img_id = img_ids[sample_idx]
            orig_w, orig_h = img_wh[sample_idx]
            sample_idx += 1

            p_boxes = det['boxes'].cpu().numpy()
            if p_boxes.shape[0] == 0:
                continue
            p_scores = det['scores'].cpu().numpy()
            p_labels = det['labels'].cpu().numpy()

            # Invert VOCDataset._letterbox mapping back to original image pixels
            scale = min(img_size / orig_w, img_size / orig_h)
            nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
            left = (img_size - nw) // 2
            top = (img_size - nh) // 2

            x1 = np.clip((p_boxes[:, 0] - left) / scale, 0.0, orig_w)
            y1 = np.clip((p_boxes[:, 1] - top) / scale, 0.0, orig_h)
            x2 = np.clip((p_boxes[:, 2] - left) / scale, 0.0, orig_w)
            y2 = np.clip((p_boxes[:, 3] - top) / scale, 0.0, orig_h)
            w = x2 - x1
            h = y2 - y1
            valid = (w > 0.0) & (h > 0.0)
            if not np.any(valid):
                continue

            n_v = int(valid.sum())
            chunk = np.empty((n_v, 7), dtype=np.float64)
            chunk[:, 0] = img_id
            chunk[:, 1] = x1[valid]
            chunk[:, 2] = y1[valid]
            chunk[:, 3] = w[valid]
            chunk[:, 4] = h[valid]
            chunk[:, 5] = p_scores[valid]
            chunk[:, 6] = cat_ids_lut[p_labels[valid]]
            det_chunks.append(chunk)

    if not det_chunks:
        return {
            'map50_95': 0.0, 'map50': 0.0, 'map75': 0.0,
            'map_s': 0.0, 'map_m': 0.0, 'map_l': 0.0, 'ar100': 0.0,
            'coco_summary': '  [No detections above conf_thresh]',
            'per_class': {},
        }

    det_arr = np.concatenate(det_chunks, axis=0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(det_arr)
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        if sample_idx < len(img_ids):
            coco_eval.params.imgIds = img_ids[:sample_idx]
        coco_eval.evaluate()
        coco_eval.accumulate()
    with contextlib.redirect_stdout(buf):
        coco_eval.summarize()

    stats = coco_eval.stats
    precisions = coco_eval.eval['precision']  # (T, R, K, A, M)
    per_class = {}
    for idx, cname in enumerate(ds.class_names):
        p_all = precisions[:, :, idx, 0, -1]
        p_all = p_all[p_all > -1]
        ap = float(np.mean(p_all)) if p_all.size else float('nan')
        p50 = precisions[0, :, idx, 0, -1]
        p50 = p50[p50 > -1]
        ap50 = float(np.mean(p50)) if p50.size else float('nan')
        per_class[cname] = {
            'ap50': round(ap50, 4) if np.isfinite(ap50) else 0.0,
            'ap50_95': round(ap, 4) if np.isfinite(ap) else 0.0,
        }
    return {
        'map50_95': float(stats[0]),
        'map50': float(stats[1]),
        'map75': float(stats[2]),
        'map_s': float(stats[3]),
        'map_m': float(stats[4]),
        'map_l': float(stats[5]),
        'ar100': float(stats[8]),
        'coco_summary': buf.getvalue().rstrip(),
        'per_class': per_class,
    }


def _format_mmdet_class_table(per_class, num_cols=3):
    """Format per-class AP@0.5:0.95 as an MMDetection-style multi-column ASCII table."""
    items = [(name, vals['ap50_95']) for name, vals in per_class.items()]
    if not items:
        return ""
    name_w = max(len('category'), max(len(k) for k, _ in items))
    val_w = 6
    sep = "+" + "+".join(f"-{'-' * name_w}-+-{'-' * val_w}-" for _ in range(num_cols)) + "+"
    hdr = "|" + "|".join(f" {'category':<{name_w}} | {'AP':<{val_w}} " for _ in range(num_cols)) + "|"
    lines = [sep, hdr, sep]
    for i in range(0, len(items), num_cols):
        row = []
        for j in range(num_cols):
            if i + j < len(items):
                k, v = items[i + j]
                row.append(f" {k:<{name_w}} | {v:<{val_w}.3f} ")
            else:
                row.append(f" {'':<{name_w}} | {'':<{val_w}} ")
        lines.append("|" + "|".join(row) + "|")
    lines.append(sep)
    return "\n".join(lines)


def print_eval_results(metrics, header=""):
    if header:
        print(header, flush=True)
    if 'coco_summary' in metrics:
        print(metrics['coco_summary'], flush=True)
        if metrics.get('per_class'):
            print(_format_mmdet_class_table(metrics['per_class'], num_cols=3), flush=True)
        print(
            f"  bbox_mAP_copypaste: "
            f"{metrics['map50_95']:.4f} {metrics['map50']:.4f} {metrics['map75']:.4f} "
            f"{metrics['map_s']:.4f} {metrics['map_m']:.4f} {metrics['map_l']:.4f}",
            flush=True,
        )
        return
    print(
        f"  mAP@0.5 = {metrics['map50']:.4f} | "
        f"mAP@0.75 = {metrics['map75']:.4f} | "
        f"mAP@0.5:0.95 = {metrics['map50_95']:.4f}",
        flush=True,
    )
    print(f"  {'Class':<14} {'GT':>5}  {'AP@0.5':>8}  {'AP@0.5:0.95':>11}", flush=True)
    print("  " + "-" * 44, flush=True)
    for cname, vals in metrics['per_class'].items():
        print(
            f"  {cname:<14} {vals['gt']:>5d}  {vals['ap50']:>8.4f}  {vals['ap50_95']:>11.4f}",
            flush=True,
        )


def evaluate_map50(model, loader, device, num_classes=20, iou_thresh=0.5, conf_thresh=0.05, use_amp=False):
    metrics = evaluate_map(
        model, loader, device,
        class_names=VOC_CLASSES[:num_classes],
        iou_thresholds=[iou_thresh],
        conf_thresh=conf_thresh,
        use_amp=use_amp,
    )
    return metrics['map50']


def _format_eta(seconds):
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _count_val_epochs(first_ep, last_ep, eval_interval):
    if first_ep > last_ep:
        return 0
    return sum(1 for e in range(first_ep, last_ep + 1) if e % eval_interval == 0 or e == last_ep)


def train_one_epoch(model, ema, criterion, loader, optimizer, scaler, device, use_amp,
                    epoch, total_epochs, log_interval=5, grad_accum=1,
                    train_sec_done=0.0, avg_val_sec=0.0, eval_interval=5,
                    start_epoch=1, raw_model=None, scheduler=None,
                    aux_criterion=None, aux_weight=0.0):
    model.train()
    src_model = raw_model if raw_model is not None else model
    use_aux = aux_criterion is not None and aux_weight > 0.0
    running_loss = torch.zeros((), device=device)
    running_cls = torch.zeros((), device=device)
    running_box = torch.zeros((), device=device)
    running_aux = torch.zeros((), device=device)
    t0 = time.perf_counter()

    grad_accum = max(1, grad_accum)
    total_steps = len(loader)
    n_logs = max(1, min(log_interval, total_steps))
    log_steps = {max(1, round(i * total_steps / n_logs)) for i in range(1, n_logs + 1)}
    total_run_steps = (total_epochs - start_epoch + 1) * total_steps
    rem_vals = _count_val_epochs(epoch, total_epochs, eval_interval)

    optimizer.zero_grad(set_to_none=True)
    norm_scale = NORM_SCALE.to(device)
    norm_shift = NORM_SHIFT.to(device)

    for step, (imgs, targets) in enumerate(loader, 1):
        imgs = normalize_batch(imgs.to(device, non_blocking=True), norm_scale, norm_shift)

        with torch.amp.autocast('cuda', enabled=use_amp):
            if use_aux:
                main_out, (aux_cls, aux_reg) = model(imgs, return_aux=True)
                cls_logits, reg_preds, p3_out = (main_out[0], main_out[1], main_out[2]) if len(main_out) == 3 else (main_out[0], main_out[1], None)
                loss, logs = criterion(cls_logits, reg_preds, targets, p3_out=p3_out)
                aux_loss, _ = aux_criterion(aux_cls, aux_reg, targets)
                loss = loss + aux_weight * aux_loss
            else:
                main_out = model(imgs)
                cls_logits, reg_preds, p3_out = (main_out[0], main_out[1], main_out[2]) if len(main_out) == 3 else (main_out[0], main_out[1], None)
                loss, logs = criterion(cls_logits, reg_preds, targets, p3_out=p3_out)
                aux_loss = None

        if not torch.isfinite(loss):
            print(f"[Warn] Epoch [{epoch}/{total_epochs}] Step [{step}/{total_steps}] non-finite loss, skipping step", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss / grad_accum).backward()

        if step % grad_accum == 0 or step == total_steps:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(src_model.parameters(), 10.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(src_model)
            if scheduler is not None and scaler.get_scale() >= prev_scale:
                scheduler.step()

        running_loss += loss.detach()
        running_cls += logs['loss_cls']
        running_box += logs['loss_box']
        if aux_loss is not None:
            running_aux += aux_loss.detach()

        if step in log_steps:
            dt = time.perf_counter() - t0
            done_steps = (epoch - start_epoch) * total_steps + step
            eta = (train_sec_done + dt) / done_steps * (total_run_steps - done_steps) + avg_val_sec * rem_vals
            lr = optimizer.param_groups[0]['lr']
            aux_str = f", aux={running_aux.item()/step:.4f}" if use_aux else ""
            print(
                f"Epoch [{epoch}/{total_epochs}] Step [{step}/{total_steps}] "
                f"loss={running_loss.item()/step:.4f} (cls={running_cls.item()/step:.4f}, box={running_box.item()/step:.4f}{aux_str}) "
                f"lr={lr:.2e} ({dt:.1f}s | ETA {_format_eta(eta)})",
                flush=True,
            )

    n = max(total_steps, 1)
    out = {
        'loss': round(running_loss.item() / n, 4),
        'loss_cls': round(running_cls.item() / n, 4),
        'loss_box': round(running_box.item() / n, 4),
        'lr': optimizer.param_groups[0]['lr'],
        'epoch_sec': round(time.perf_counter() - t0, 1),
    }
    if use_aux:
        out['loss_aux'] = round(running_aux.item() / n, 4)
    return out


def make_train_loader(train_ds, batch_size, workers, pin_memory, samples_per_epoch=0):
    kwargs = {
        'persistent_workers': True,
        'prefetch_factor': 2,
        'worker_init_fn': worker_init_fn,
    } if workers > 0 else {}
    use_sub = 0 < samples_per_epoch < len(train_ds)
    sampler = RandomSampler(train_ds, replacement=False, num_samples=samples_per_epoch) if use_sub else None
    return DataLoader(
        train_ds, batch_size=batch_size, shuffle=(not use_sub), sampler=sampler,
        num_workers=workers, pin_memory=pin_memory,
        collate_fn=collate_fn, drop_last=True, **kwargs,
    )


def _parse_yaml_scalar(val):
    val = val.strip()
    low = val.lower()
    if low == 'true':
        return True
    if low == 'false':
        return False
    if low in ('null', 'none', '~'):
        return None
    try:
        return ast.literal_eval(val)
    except Exception:
        return val


def load_config(path):
    """Load YAML config (uses PyYAML if installed, else lightweight stdlib parser)."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        cfg, section = {}, None
        for raw in text.splitlines():
            line = raw.split('#', 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip(' '))
            k, _, v = line.strip().partition(':')
            k, v = k.strip(), v.strip()
            if indent == 0 and not v:
                cfg[k] = {}
                section = cfg[k]
            elif indent > 0 and section is not None:
                section[k] = _parse_yaml_scalar(v)
            else:
                cfg[k] = _parse_yaml_scalar(v)
                section = None
        return cfg


def _cfg_to_args(cfg, cli):
    d, l, t, e = cfg['data'], cfg['loss'], cfg['train'], cfg['eval']
    return argparse.Namespace(
        config=cli.config,
        model_cfg=cfg['model'],
        dataset=d.get('dataset', 'voc').lower(),
        data_dir=d['data_dir'],
        img_size=int(d['img_size']),
        progressive_resizing=bool(d.get('progressive_resizing', bool(d.get('progressive_sizes')))),
        progressive_sizes=(
            [tuple(int(x) for x in pair) for pair in d.get('progressive_sizes', [])]
            if d.get('progressive_resizing', bool(d.get('progressive_sizes')))
            else []
        ),
        workers=int(d['workers']),
        pin_memory=bool(d.get('pin_memory', True)),
        samples_per_epoch=int(d.get('samples_per_epoch', 0)),
        mosaic_prob=float(d['mosaic_prob']),
        mosaic_warmup=int(d['mosaic_warmup']),
        mosaic_warmup_prob=float(d['mosaic_warmup_prob']),
        close_mosaic=int(d['close_mosaic']),
        mixup_prob=float(d.get('mixup_prob', 0.0)),
        erasing_prob=float(d.get('erasing_prob', 0.4)),
        hsv_h=float(d.get('hsv_h', 0.015)),
        hsv_s=float(d.get('hsv_s', 0.7)),
        hsv_v=float(d.get('hsv_v', 0.4)),
        scale_range=tuple(float(x) for x in d.get('scale_range', (0.5, 1.5))),
        translate=float(d.get('translate', 0.1)),
        fliplr=float(d.get('fliplr', 0.5)),
        reg_max=(tuple(int(x) for x in l['reg_max']) if isinstance(l['reg_max'], (list, tuple)) else int(l['reg_max'])),
        cls_weight=float(l.get('cls_weight', 1.0)),
        box_weight=float(l.get('box_weight', 7.5)),
        dfl_weight=float(l['dfl_weight']),
        inner_iou_ratio=float(l.get('inner_iou_ratio', 1.0)),
        aux_weight=float(l['aux_weight']),
        aux_close_weight=float(l.get('aux_close_weight', 0.0)),
        aux_off_epochs=int(l.get('aux_off_epochs', 0)),
        epochs=int(t['epochs']),
        warmup_epochs=int(t['warmup_epochs']),
        batch_size=int(t['batch_size']),
        grad_accum=int(t['grad_accum']),
        lr=float(t['lr']),
        min_lr=float(t['min_lr']),
        lr_schedule=t['lr_schedule'],
        stable_ratio=float(t['stable_ratio']),
        weight_decay=float(t['weight_decay']),
        ema_decay=float(t['ema_decay']),
        no_amp=not bool(t['amp']),
        compile=bool(t['compile']),
        compile_mode=t['compile_mode'],
        save_dir=cli.save_dir or t['save_dir'],
        log_interval=int(t['log_interval']),
        eval_interval=int(e['eval_interval']),
        eval_conf_thresh=float(e['conf_thresh']),
        eval_iou_thresh=float(e['iou_thresh']),
        nms_method=e['nms_method'],
        eval_only=cli.eval_only,
        resume=cli.resume,
        pretrained=cli.pretrained or t.get('pretrained', ''),
        stop_epoch=cli.stop_epoch,
    )


def main():
    parser = argparse.ArgumentParser(description='Train PartialDet on PASCAL VOC or MS COCO (configured via YAML)')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to YAML config file')
    parser.add_argument('--save-dir', type=str, default='', help='Override save_dir in config.yaml')
    parser.add_argument('--stop-epoch', type=int, default=0, help='Stop training after this epoch (keeps full schedule)')
    parser.add_argument('--resume', type=str, default='', help='Path to checkpoint to resume from')
    parser.add_argument('--pretrained', type=str, default='', help='Path to pretrained weights (skips shape-mismatched heads)')
    parser.add_argument('--eval-only', action='store_true', help='Run validation only')
    cli = parser.parse_args()
    args = _cfg_to_args(load_config(cli.config), cli)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and (not args.no_amp)
    pin_mem = (device.type == 'cuda') and args.pin_memory
    if device.type == 'cuda':
        # Progressive resizing changes input shapes across epochs; cuDNN benchmark
        # re-tunes large-kernel (7x7~11x11) convs for ~1 min on every shape switch.
        torch.backends.cudnn.benchmark = not args.progressive_resizing
        torch.set_float32_matmul_precision('high')
    os.makedirs(args.save_dir, exist_ok=True)

    log_filename = 'eval.log' if args.eval_only else 'train.log'
    text_log_path = os.path.join(args.save_dir, log_filename)
    log_mode = 'a' if (args.resume or args.eval_only) else 'w'
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    log_fh = open(text_log_path, log_mode, encoding='utf-8', buffering=1)
    sys.stdout = _TeeStream(orig_stdout, log_fh)
    sys.stderr = _TeeStream(orig_stderr, log_fh)

    try:
        _run(args, device, use_amp, pin_mem, text_log_path)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fh.close()


def _run(args, device, use_amp, pin_mem, text_log_path):
    aug_kwargs = dict(
        mosaic_prob=args.mosaic_prob,
        mixup_prob=args.mixup_prob,
        erasing_prob=args.erasing_prob,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        scale_range=args.scale_range,
        translate=args.translate,
        fliplr=args.fliplr,
    )
    if args.dataset == 'coco':
        train_ds = COCODataset(
            args.data_dir, split='train2017', img_size=args.img_size, train=True, **aug_kwargs,
        )
        val_ds = COCODataset(args.data_dir, split='val2017', img_size=args.img_size, train=False)
        class_names = train_ds.class_names
    else:
        train_ds = VOCDataset(
            args.data_dir,
            splits=[('2007', 'trainval'), ('2012', 'trainval')],
            img_size=args.img_size,
            train=True,
            **aug_kwargs,
        )
        val_ds = VOCDataset(args.data_dir, '2007', 'test', img_size=args.img_size, train=False)
        class_names = VOC_CLASSES

    train_loader = make_train_loader(
        train_ds, args.batch_size, args.workers, pin_mem,
        samples_per_epoch=args.samples_per_epoch,
    )
    val_kwargs = {
        'persistent_workers': False,
        'prefetch_factor': 2,
        'worker_init_fn': worker_init_fn,
    } if args.workers > 0 else {}
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=pin_mem,
        collate_fn=collate_fn, **val_kwargs,
    )

    if isinstance(args.reg_max, int) and args.reg_max <= 1:
        args.reg_max = 16

    prior_prob = 5.0 / (len(class_names) * (args.img_size // 16) ** 2)
    raw_model = PartialDet(
        num_classes=len(class_names),
        use_aux_head=(args.aux_weight > 0.0),
        reg_max=args.reg_max,
        prior_prob=prior_prob,
        **args.model_cfg,
    ).to(device)
    ema = ModelEMA(raw_model, decay=args.ema_decay)

    criterion = DetectionLoss(
        strides=getattr(raw_model, 'strides', (16,)),
        reg_max=getattr(raw_model, 'reg_maxs', args.reg_max),
        reg_scales=getattr(raw_model, 'reg_scales', None),
        cls_weight=args.cls_weight,
        box_weight=args.box_weight,
        dfl_weight=args.dfl_weight,
        inner_iou_ratio=args.inner_iou_ratio,
    )
    aux_reg_max = args.reg_max[0] if isinstance(args.reg_max, tuple) else args.reg_max
    aux_criterion = (
        DetectionLoss(
            strides=raw_model.aux_strides,
            reg_max=aux_reg_max,
            cls_weight=args.cls_weight,
            box_weight=args.box_weight,
            dfl_weight=args.dfl_weight,
            inner_iou_ratio=args.inner_iou_ratio,
        )
        if args.aux_weight > 0.0 else None
    )
    optimizer = build_optimizer(
        raw_model, lr=args.lr, weight_decay=args.weight_decay, fused=(device.type == 'cuda'),
    )
    opt_steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_opt_steps = args.epochs * opt_steps_per_epoch
    warmup_opt_steps = args.warmup_epochs * opt_steps_per_epoch
    scheduler = build_scheduler(
        optimizer, total_opt_steps, warmup_opt_steps, args.min_lr,
        schedule=args.lr_schedule, stable_ratio=args.stable_ratio,
    )
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    model_info = collect_model_info(raw_model, img_size=args.img_size)
    log_run_header(
        args, device, use_amp, raw_model, criterion, optimizer,
        train_ds, val_ds, class_names, model_info, text_log_path,
    )

    start_epoch = 1
    best_map = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        _drop_aux = lambda sd: {k: v for k, v in sd.items() if raw_model.aux_head is not None or not k.startswith('aux_head.')}
        if isinstance(ckpt, dict) and 'model' in ckpt:
            raw_model.load_state_dict(_drop_aux(ckpt['model']))
            if 'ema' in ckpt:
                ema.ema.load_state_dict(_drop_aux(ckpt['ema']))
                ema.updates = ckpt.get('ema_updates', 0)
            if not args.eval_only:
                optimizer.load_state_dict(ckpt['optimizer'])
                scheduler.load_state_dict(ckpt['scheduler'])
            start_epoch = ckpt['epoch'] + 1
            best_map = ckpt.get('best_map', 0.0)
            print(f"Resumed from {args.resume} (epoch {ckpt['epoch']}, best_map={best_map:.4f})", flush=True)
        else:
            raw_model.load_state_dict(_drop_aux(ckpt), strict=False)
            ema.ema.load_state_dict(_drop_aux(ckpt), strict=False)
            print(f"Loaded weights-only checkpoint from {args.resume}", flush=True)
    elif args.pretrained:
        load_pretrained_weights(raw_model, ema, args.pretrained, device)

    coco_gt = None
    if args.dataset == 'coco':
        COCO, _ = _import_coco_eval()
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(val_ds.ann_path)

    def _run_val(eval_model):
        if args.dataset == 'coco':
            return evaluate_coco(
                eval_model, val_loader, device,
                conf_thresh=args.eval_conf_thresh, use_amp=use_amp,
                nms_method=args.nms_method, nms_iou_thresh=args.eval_iou_thresh,
                coco_gt=coco_gt,
            )
        return evaluate_map(
            eval_model, val_loader, device,
            class_names=class_names, conf_thresh=args.eval_conf_thresh, use_amp=use_amp,
            nms_method=args.nms_method, nms_iou_thresh=args.eval_iou_thresh,
        )

    if args.eval_only:
        eval_model = ema.ema if args.resume else raw_model
        t_val = time.perf_counter()
        metrics = _run_val(eval_model)
        val_sec = time.perf_counter() - t_val
        print_eval_results(
            metrics,
            header=f"Evaluation ({args.resume or 'untrained'}, nms={args.nms_method}, iou={args.eval_iou_thresh}, conf={args.eval_conf_thresh}, {_format_eta(val_sec)})",
        )
        return

    train_model = torch.compile(raw_model, mode=args.compile_mode) if args.compile else raw_model

    close_mosaic_epoch = args.epochs - args.close_mosaic + 1
    aux_off_epoch = args.epochs - args.aux_off_epochs + 1
    prog_schedule = sorted(args.progressive_sizes)
    base_slot_ranges = criterion.slot_scale_ranges
    cur_img_size = args.img_size
    cur_mosaic = args.mosaic_prob
    cur_mixup = args.mixup_prob
    cur_aux_w = args.aux_weight

    def _target_img_size(ep):
        size = args.img_size
        for start_ep, s in prog_schedule:
            if ep >= start_ep:
                size = s
        return size

    def _target_mosaic(ep):
        if args.close_mosaic > 0 and ep >= close_mosaic_epoch:
            return 0.0
        if args.mosaic_warmup > 0 and ep <= args.mosaic_warmup:
            return args.mosaic_warmup_prob
        return args.mosaic_prob

    log_path = os.path.join(args.save_dir, 'train_log.json')
    history = []
    if args.resume and os.path.exists(log_path):
        with open(log_path, 'r', encoding='utf-8') as f:
            prev = json.load(f)
        history = [e for e in prev.get('history', []) if e.get('epoch', 0) < start_epoch]

    env_info = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
        'slot_scale_ranges': (
            [[lo, hi if math.isfinite(hi) else None] for lo, hi in criterion.slot_scale_ranges]
            if criterion.slot_scale_ranges is not None else None
        ),
    }

    train_start = time.perf_counter()
    train_sec_done = 0.0
    val_times = []
    end_epoch = min(args.epochs, args.stop_epoch) if args.stop_epoch > 0 else args.epochs
    for epoch in range(start_epoch, end_epoch + 1):
        tgt_size = _target_img_size(epoch)
        tgt_mosaic = _target_mosaic(epoch)
        if tgt_size != cur_img_size:
            train_ds.img_size = tgt_size
            if base_slot_ranges is not None:
                r = tgt_size / float(args.img_size)
                criterion.slot_scale_ranges = tuple((lo * r, hi * r) for lo, hi in base_slot_ranges)
            print(
                f"Epoch [{epoch}/{args.epochs}] Image size: {cur_img_size} -> {tgt_size} | "
                f"SlotRanges={criterion.slot_scale_ranges}",
                flush=True,
            )
            cur_img_size = tgt_size
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        if tgt_mosaic != cur_mosaic:
            print(f"Epoch [{epoch}/{args.epochs}] Mosaic prob: {cur_mosaic:.2f} -> {tgt_mosaic:.2f}", flush=True)
            train_ds.mosaic_prob = tgt_mosaic
            cur_mosaic = tgt_mosaic

        in_close = args.close_mosaic > 0 and epoch >= close_mosaic_epoch
        tgt_mixup = 0.0 if (in_close or tgt_mosaic == 0.0) else args.mixup_prob
        if tgt_mixup != cur_mixup:
            print(f"Epoch [{epoch}/{args.epochs}] MixUp prob: {cur_mixup:.2f} -> {tgt_mixup:.2f}", flush=True)
            train_ds.mixup_prob = tgt_mixup
            cur_mixup = tgt_mixup
        if args.aux_weight <= 0.0 or (args.aux_off_epochs > 0 and epoch >= aux_off_epoch):
            ep_aux_w = 0.0
        elif in_close:
            ep_aux_w = args.aux_close_weight
        else:
            ep_aux_w = args.aux_weight
        if ep_aux_w != cur_aux_w:
            print(f"Epoch [{epoch}/{args.epochs}] Aux weight: {cur_aux_w:.2f} -> {ep_aux_w:.2f}", flush=True)
            cur_aux_w = ep_aux_w

        avg_val_sec = (sum(val_times) / len(val_times)) if val_times else 0.0
        ep_metrics = train_one_epoch(
            train_model, ema, criterion, train_loader, optimizer, scaler, device, use_amp,
            epoch, args.epochs, log_interval=args.log_interval, grad_accum=args.grad_accum,
            train_sec_done=train_sec_done, avg_val_sec=avg_val_sec, eval_interval=args.eval_interval,
            start_epoch=start_epoch, raw_model=raw_model,
            scheduler=scheduler, aux_criterion=aux_criterion, aux_weight=ep_aux_w,
        )
        train_sec_done += ep_metrics['epoch_sec']

        record = {'epoch': epoch, **ep_metrics}

        ckpt = {
            'epoch': epoch,
            'model': raw_model.state_dict(),
            'ema': ema.ema.state_dict(),
            'ema_updates': ema.updates,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_map': best_map,
        }

        val_sec = None
        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            t_val = time.perf_counter()
            metrics = _run_val(ema.ema)
            val_sec = time.perf_counter() - t_val
            val_times.append(val_sec)
            map50 = metrics['map50']
            map50_95 = metrics['map50_95']
            record['val_sec'] = round(val_sec, 1)
            record['val_map50'] = round(map50, 4)
            record['val_map75'] = round(metrics['map75'], 4)
            record['val_map50_95'] = round(map50_95, 4)
            if 'map_s' in metrics:
                record['val_map_s'] = round(metrics['map_s'], 4)
                record['val_map_m'] = round(metrics['map_m'], 4)
                record['val_map_l'] = round(metrics['map_l'], 4)
                record['val_ar100'] = round(metrics['ar100'], 4)
            else:
                record['per_class_ap'] = metrics['per_class']
            print_eval_results(metrics, header=f"Epoch [{epoch}/{args.epochs}] Validation (EMA, {_format_eta(val_sec)})")
            best_score = map50_95 if args.dataset == 'coco' else map50
            if best_score > best_map:
                best_map = best_score
                ckpt['best_map'] = best_map
                ckpt['best_map50_95'] = map50_95
                torch.save(ckpt, os.path.join(args.save_dir, 'best.pt'))
                best_weights = {k: v for k, v in ema.ema.state_dict().items() if not k.startswith('aux_head.')}
                torch.save(best_weights, os.path.join(args.save_dir, 'final_best.pt'))
                print(f"  -> Saved new best.pt & final_best.pt (mAP@0.5={map50:.4f}, mAP@0.5:0.95={map50_95:.4f})", flush=True)

        torch.save(ckpt, os.path.join(args.save_dir, 'last.pt'))

        elapsed_sec = time.perf_counter() - train_start
        done_epochs = epoch - start_epoch + 1
        avg_val_sec = (sum(val_times) / len(val_times)) if val_times else 0.0
        rem_vals = _count_val_epochs(epoch + 1, args.epochs, args.eval_interval)
        rem_sec = (train_sec_done / done_epochs) * (args.epochs - epoch) + avg_val_sec * rem_vals
        aux_str = f", aux={ep_metrics['loss_aux']:.4f}" if 'loss_aux' in ep_metrics else ""
        val_str = f" | val={_format_eta(val_sec)}" if val_sec is not None else ""
        print(
            f"=> Epoch [{epoch}/{args.epochs}] Summary | "
            f"loss={ep_metrics['loss']:.4f} (cls={ep_metrics['loss_cls']:.4f}, box={ep_metrics['loss_box']:.4f}{aux_str}) | "
            f"lr={ep_metrics['lr']:.2e} | "
            f"epoch={_format_eta(ep_metrics['epoch_sec'])}{val_str} | elapsed={_format_eta(elapsed_sec)} | remain={_format_eta(rem_sec)}",
            flush=True,
        )

        history.append(record)
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'config': vars(args),
                    'environment': env_info,
                    'model_info': model_info,
                    'best_map50': round(best_map, 4),
                    'history': history,
                },
                f,
                indent=2,
            )
        print(flush=True)


if __name__ == '__main__':
    main()
