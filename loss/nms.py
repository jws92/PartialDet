import numpy as np
import torch
from torchvision.ops import batched_nms

from loss.detection_loss import box_iou, dist2bbox, make_anchors


@torch.no_grad()
def soft_nms(boxes, scores, labels=None, sigma=0.5, iou_thresh=0.5,
             score_thresh=0.05, method='gaussian', max_det=300):
    """
    Fast Soft-NMS (Gaussian or Linear decay) using a single precomputed IoU matrix.
    Supports class-aware NMS when labels is given.
    Returns (keep_indices, updated_scores) sorted by descending updated score.
    """
    n = boxes.size(0)
    if n == 0:
        empty = torch.empty(0, dtype=torch.long, device=boxes.device)
        return empty, torch.empty(0, dtype=scores.dtype, device=scores.device)

    work_boxes = boxes.float()
    if labels is not None:
        max_coord = work_boxes.max().clamp(min=1.0) + 1.0
        work_boxes = work_boxes + (labels.to(work_boxes.dtype) * max_coord)[:, None]

    ious = box_iou(work_boxes, work_boxes)
    if method == 'gaussian':
        decay_mat = torch.exp(-(ious * ious) / sigma)
    elif method == 'linear':
        decay_mat = torch.where(ious >= iou_thresh, 1.0 - ious, torch.ones_like(ious))
    else:
        raise ValueError(f"Unknown Soft-NMS method: {method}")

    scores_np = scores.detach().float().cpu().numpy().copy()
    decay_np = decay_mat.detach().float().cpu().numpy()

    keep_indices = []
    keep_scores = []
    limit = min(n, max_det)

    for _ in range(limit):
        best = int(scores_np.argmax())
        best_score = float(scores_np[best])
        if best_score < score_thresh:
            break
        keep_indices.append(best)
        keep_scores.append(best_score)
        scores_np[best] = -1.0
        scores_np *= decay_np[best]

    if not keep_indices:
        empty = torch.empty(0, dtype=torch.long, device=boxes.device)
        return empty, torch.empty(0, dtype=scores.dtype, device=scores.device)

    keep_idx = torch.tensor(keep_indices, dtype=torch.long, device=boxes.device)
    out_scores = torch.tensor(keep_scores, dtype=scores.dtype, device=scores.device)
    order = out_scores.argsort(descending=True)
    return keep_idx[order], out_scores[order]


@torch.no_grad()
def decode_predictions(cls_logits, reg_preds, strides=(8, 32), stride=None, conf_thresh=0.25,
                       sigma=0.5, iou_thresh=0.6, score_thresh=0.05,
                       method='nms', pre_nms_topk=30000, max_det=300, p3_out=None):
    """Decode single- or multi-scale PartialDet outputs (with optional P3 Top-K branch)."""
    if stride is not None:
        strides = (stride,) if isinstance(stride, int) else tuple(stride)
    strides = (strides,) if isinstance(strides, int) else tuple(strides)

    if isinstance(cls_logits, torch.Tensor):
        cls_list, reg_list = [cls_logits], [reg_preds]
    else:
        cls_list, reg_list = cls_logits, reg_preds

    device = cls_list[0].device
    dtype = torch.float32
    b, c = cls_list[0].size(0), cls_list[0].size(1)

    probs_all, bboxes_all = [], []
    if p3_out is not None:
        cls_p3, reg_p3, anchors_p3 = p3_out
        probs_all.append(cls_p3.float().sigmoid())
        bboxes_all.append(dist2bbox(reg_p3.float(), anchors_p3.float(), float(strides[0])))
        base_strides = strides[-len(cls_list):]
    else:
        base_strides = strides

    for cls_l, reg_l, s in zip(cls_list, reg_list, base_strides):
        cls_f = cls_l.float()
        reg_f = reg_l.float()
        _, _, h, w = cls_f.shape
        anchors = make_anchors(h, w, s, device, dtype)
        probs_all.append(cls_f.permute(0, 2, 3, 1).reshape(b, -1, c).sigmoid())
        reg = reg_f.permute(0, 2, 3, 1).reshape(b, -1, 4)
        bboxes_all.append(dist2bbox(reg, anchors[None, :, :], s))

    probs = torch.cat(probs_all, dim=1)    # (B, N, C)
    bboxes = torch.cat(bboxes_all, dim=1)  # (B, N, 4)

    results = []
    for i in range(b):
        scores_i = probs[i]  # (N, C)
        anchor_idx, class_idx = (scores_i >= conf_thresh).nonzero(as_tuple=True)
        if anchor_idx.numel() == 0:
            results.append({
                'boxes': torch.empty((0, 4), device=device, dtype=dtype),
                'scores': torch.empty(0, device=device, dtype=dtype),
                'labels': torch.empty(0, device=device, dtype=torch.long),
            })
            continue

        cand_scores = scores_i[anchor_idx, class_idx]
        if pre_nms_topk is not None and cand_scores.numel() > pre_nms_topk:
            cand_scores, topk_sel = cand_scores.topk(pre_nms_topk)
            anchor_idx = anchor_idx[topk_sel]
            class_idx = class_idx[topk_sel]

        cand_boxes = bboxes[i, anchor_idx]
        if method == 'nms':
            keep = batched_nms(cand_boxes, cand_scores, class_idx, iou_thresh)[:max_det]
            new_scores = cand_scores[keep]
        else:
            keep, new_scores = soft_nms(
                cand_boxes, cand_scores, labels=class_idx,
                sigma=sigma, iou_thresh=iou_thresh, score_thresh=score_thresh,
                method=method, max_det=max_det,
            )
        results.append({
            'boxes': cand_boxes[keep],
            'scores': new_scores,
            'labels': class_idx[keep],
        })
    return results
