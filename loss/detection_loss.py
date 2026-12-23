import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_anchors(h, w, stride, device, dtype):
    """Return grid center coordinates (H*W, 2) as (x, y) in pixel space."""
    sy = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
    sx = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
    gy, gx = torch.meshgrid(sy, sx, indexing='ij')
    return torch.stack([gx, gy], dim=-1).reshape(-1, 2)


def dist2bbox(ltrb, anchors, stride):
    """Convert (..., N, 4) grid-cell (l, t, r, b) distances to pixel xyxy boxes."""
    lt, rb = ltrb.chunk(2, dim=-1)
    x1y1 = anchors - lt * stride
    x2y2 = anchors + rb * stride
    return torch.cat([x1y1, x2y2], dim=-1)


def bbox2dist(anchors, bboxes, unit_stride, reg_max):
    """Convert pixel xyxy bboxes to unit-scaled (l, t, r, b) distances clamped to [0, reg_max - 1 - 1e-4]."""
    x1y1, x2y2 = bboxes.chunk(2, dim=-1)
    ltrb = torch.cat([anchors - x1y1, x2y2 - anchors], dim=-1) / unit_stride
    return ltrb.clamp(0.0, float(reg_max - 1) - 1e-4)


def df_loss(pred_dist, target_dist):
    """Distribution Focal Loss (GFL / YOLOv8) for (K, 4, reg_max) logits and (K, 4) targets -> (K,)."""
    reg_max = pred_dist.size(-1)
    tl = target_dist.long()
    tr = tl + 1
    wl = tr.to(target_dist.dtype) - target_dist
    wr = 1.0 - wl
    pred_flat = pred_dist.reshape(-1, reg_max)
    loss_l = F.cross_entropy(pred_flat, tl.reshape(-1), reduction='none') * wl.reshape(-1)
    loss_r = F.cross_entropy(pred_flat, tr.reshape(-1), reduction='none') * wr.reshape(-1)
    return (loss_l + loss_r).view(-1, 4).mean(dim=-1)


def box_iou(boxes1, boxes2, eps=1e-7):
    """Pairwise IoU between (M, 4) and (N, 4) xyxy boxes -> (M, N)."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area1[:, None] + area2[None, :] - inter + eps)


def bbox_ciou(boxes1, boxes2, eps=1e-7, inner_ratio=1.0):
    """Element-wise CIoU (or Inner-CIoU when inner_ratio != 1.0) between (K, 4) xyxy boxes -> (K,)."""
    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2.unbind(-1)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0)
    inter = inter_w * inter_h

    w1, h1 = (b1_x2 - b1_x1).clamp(min=eps), (b1_y2 - b1_y1).clamp(min=eps)
    w2, h2 = (b2_x2 - b2_x1).clamp(min=eps), (b2_y2 - b2_y1).clamp(min=eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if inner_ratio != 1.0:
        cx1, cy1 = (b1_x1 + b1_x2) * 0.5, (b1_y1 + b1_y2) * 0.5
        cx2, cy2 = (b2_x1 + b2_x2) * 0.5, (b2_y1 + b2_y2) * 0.5
        half_w1, half_h1 = w1 * (0.5 * inner_ratio), h1 * (0.5 * inner_ratio)
        half_w2, half_h2 = w2 * (0.5 * inner_ratio), h2 * (0.5 * inner_ratio)
        in_w = (torch.minimum(cx1 + half_w1, cx2 + half_w2) - torch.maximum(cx1 - half_w1, cx2 - half_w2)).clamp(min=0)
        in_h = (torch.minimum(cy1 + half_h1, cy2 + half_h2) - torch.maximum(cy1 - half_h1, cy2 - half_h2)).clamp(min=0)
        in_inter = in_w * in_h
        in_union = (w1 * h1 + w2 * h2) * (inner_ratio * inner_ratio) - in_inter + eps
        iou_term = in_inter / in_union
    else:
        iou_term = iou

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b1_x1 + b1_x2 - b2_x1 - b2_x2).pow(2) + (b1_y1 + b1_y2 - b2_y1 - b2_y2).pow(2)) * 0.25

    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    return iou_term - (rho2 / c2 + alpha * v)


def _batched_box_iou(gt_bboxes, pred_bboxes, eps=1e-7):
    """Batched pairwise IoU between (B, M, 4) and (B, N, 4) xyxy boxes -> (B, M, N)."""
    g = gt_bboxes.unsqueeze(2)    # (B, M, 1, 4)
    p = pred_bboxes.unsqueeze(1)  # (B, 1, N, 4)
    area_g = (g[..., 2] - g[..., 0]).clamp(min=0) * (g[..., 3] - g[..., 1]).clamp(min=0)
    area_p = (p[..., 2] - p[..., 0]).clamp(min=0) * (p[..., 3] - p[..., 1]).clamp(min=0)
    lt = torch.maximum(g[..., :2], p[..., :2])
    rb = torch.minimum(g[..., 2:], p[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area_g + area_p - inter + eps)


class TaskAlignedAssigner(nn.Module):
    def __init__(self, topk=10, alpha=0.5, beta=6.0, eps=1e-9):
        super().__init__()
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(self, pred_scores, pred_bboxes, anchors, gt_labels, gt_bboxes, mask_gt,
                slot_min=None, slot_max=None):
        """
        Batched, branchless Task-Aligned Assignment (zero CPU-GPU sync).
        pred_scores: (B, N, C) probs, pred_bboxes: (B, N, 4) xyxy, anchors: (N, 2)
        gt_labels: (B, M) long, gt_bboxes: (B, M, 4) xyxy, mask_gt: (B, M) bool
        slot_min/slot_max: optional (1, 1, N) per-anchor GT max-side bounds for scale routing.
        """
        b, n_anchors, num_classes = pred_scores.shape
        device, dtype = pred_scores.device, pred_scores.dtype
        max_gt = gt_bboxes.size(1)

        if max_gt == 0:
            return (
                torch.zeros((b, n_anchors, num_classes), device=device, dtype=dtype),
                torch.zeros((b, n_anchors, 4), device=device, dtype=dtype),
                torch.zeros((b, n_anchors), device=device, dtype=torch.bool),
            )

        # Anchors inside each GT box: (B, M, N); supports shared (N, 2) or per-image (B, N, 2) anchors
        if anchors.dim() == 2:
            ax = anchors[:, 0].view(1, 1, n_anchors)
            ay = anchors[:, 1].view(1, 1, n_anchors)
        else:
            ax = anchors[..., 0].unsqueeze(1)
            ay = anchors[..., 1].unsqueeze(1)
        gt_cx = (gt_bboxes[..., 0] + gt_bboxes[..., 2]) * 0.5
        gt_cy = (gt_bboxes[..., 1] + gt_bboxes[..., 3]) * 0.5
        in_gt = (
            (ax > gt_bboxes[..., 0:1]) & (ax < gt_bboxes[..., 2:3]) &
            (ay > gt_bboxes[..., 1:2]) & (ay < gt_bboxes[..., 3:4])
        ) & mask_gt.unsqueeze(-1)

        # Optional per-slot GT scale routing using geometric mean sqrt(w * h)
        # (prevents elongated thin objects from being hard-blocked out of the small slot)
        scale_ok = None
        if slot_min is not None and slot_max is not None:
            gt_w = (gt_bboxes[..., 2] - gt_bboxes[..., 0]).clamp(min=0.0)
            gt_h = (gt_bboxes[..., 3] - gt_bboxes[..., 1]).clamp(min=0.0)
            gt_size = (gt_w * gt_h).sqrt().unsqueeze(-1)  # (B, M, 1)
            scale_ok = (gt_size >= slot_min) & (gt_size <= slot_max)  # (B, M, N)
            in_gt = in_gt & scale_ok

        # Fallback for tiny GTs with no anchor center inside: pick nearest valid anchor (branchless)
        empty_gt = mask_gt & (~in_gt.any(dim=-1))  # (B, M)
        dist2 = (ax - gt_cx.unsqueeze(-1)).pow(2) + (ay - gt_cy.unsqueeze(-1)).pow(2)
        if scale_ok is not None:
            dist2 = dist2.masked_fill(~scale_ok, float('inf'))
        min_d2, nearest = dist2.min(dim=-1, keepdim=True)  # (B, M, 1)
        # For sparse per-image anchors (P3 Top-K), skip fallback if GT fell outside all selected tiles (>32px)
        valid_fb = empty_gt.unsqueeze(-1) & (min_d2 <= 1024.0 if anchors.dim() == 3 else torch.isfinite(min_d2))
        nearest_mask = torch.zeros_like(in_gt).scatter_(-1, nearest, True)
        in_gt = in_gt | (nearest_mask & valid_fb)

        ious = _batched_box_iou(gt_bboxes, pred_bboxes)  # (B, M, N)
        label_idx = gt_labels.unsqueeze(1).expand(-1, n_anchors, -1)  # (B, N, M)
        cls_scores = pred_scores.gather(2, label_idx).transpose(1, 2)  # (B, M, N)

        align_metric = cls_scores.pow(self.alpha) * ious.clamp(min=0).pow(self.beta)
        align_metric = align_metric * in_gt.to(dtype)

        # Select top-k anchors per GT
        k = min(self.topk, n_anchors)
        topk_idx = align_metric.topk(k, dim=-1, largest=True).indices  # (B, M, k)
        pos_mask = torch.zeros_like(in_gt)
        pos_mask.scatter_(-1, topk_idx, True)
        pos_mask &= in_gt

        # Resolve multi-GT conflicts by highest IoU among conflicting positives (branchless)
        conflict = pos_mask.sum(dim=1, keepdim=True) > 1  # (B, 1, N)
        best_gt = ious.masked_fill(~pos_mask, -1.0).argmax(dim=1, keepdim=True)  # (B, 1, N)
        best_mask = torch.zeros_like(pos_mask).scatter_(1, best_gt, True)
        pos_mask = torch.where(conflict, best_mask, pos_mask)

        fg_mask = pos_mask.any(dim=1)                  # (B, N)
        matched_gt = pos_mask.to(dtype).argmax(dim=1)  # (B, N)

        batch_idx = torch.arange(b, device=device).unsqueeze(1)  # (B, 1)
        target_bboxes = gt_bboxes[batch_idx, matched_gt] * fg_mask.unsqueeze(-1).to(dtype)

        # Normalize alignment score by max metric and scale by max IoU per GT
        pos_metric = align_metric * pos_mask.to(dtype)
        pos_ious = ious * pos_mask.to(dtype)
        max_metric = pos_metric.amax(dim=-1, keepdim=True)
        max_iou = pos_ious.amax(dim=-1, keepdim=True)
        norm_align = (pos_metric * (max_iou / (max_metric + self.eps))).clamp(0.0, 1.0)

        fg_scores = norm_align.amax(dim=1) * fg_mask.to(dtype)  # (B, N)
        matched_labels = gt_labels[batch_idx, matched_gt]        # (B, N)

        target_scores = torch.zeros((b, n_anchors, num_classes), device=device, dtype=dtype)
        target_scores.scatter_(-1, matched_labels.unsqueeze(-1), fg_scores.unsqueeze(-1))

        return target_scores, target_bboxes, fg_mask


class TALBCELoss(nn.Module):
    """Standard Task-Aligned BCE classification loss (YOLOv8/11)."""

    def forward(self, pred_logits, target_scores):
        return F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction='sum')


class DetectionLoss(nn.Module):
    """TAL + TAL-BCE Classification + Inner-CIoU & DFL Box Regression."""

    def __init__(self, strides=(16, 32), stride=None, topk=10, tal_alpha=0.5, tal_beta=6.0,
                 slot_scale_ranges=None, reg_max=16, reg_scales=None,
                 cls_weight=0.5, box_weight=7.5, dfl_weight=1.5, inner_iou_ratio=0.75,
                 router_weight=0.5):
        super().__init__()
        if stride is not None:
            strides = (stride,) if isinstance(stride, int) else tuple(stride)
        self.strides = (strides,) if isinstance(strides, int) else tuple(strides)
        # Auto-enable scale routing for 2-slot (16, 32) or 3-slot P3-TopK (8, 16, 32) heads
        if slot_scale_ranges is None:
            if len(self.strides) == 2 and (self.strides[0] == self.strides[1] or self.strides == (16, 32)):
                slot_scale_ranges = ((0.0, 128.0), (64.0, float('inf')))
            elif self.strides == (8, 16, 32) and isinstance(reg_max, (tuple, list)):
                # P3 owns <=32px small objects (Router recall ~95%) & overlaps P4 on 32..64px
                slot_scale_ranges = ((0.0, 64.0), (32.0, 128.0), (64.0, float('inf')))
        self.slot_scale_ranges = slot_scale_ranges
        if isinstance(reg_max, (tuple, list)):
            self.reg_maxs = tuple(int(r) for r in reg_max)
            assert len(self.reg_maxs) == len(self.strides), (
                f"reg_max length ({len(self.reg_maxs)}) must match strides ({len(self.strides)})"
            )
            self.reg_max = self.reg_maxs[0] if len(set(self.reg_maxs)) == 1 else self.reg_maxs
        else:
            self.reg_max = int(reg_max)
            self.reg_maxs = tuple(int(reg_max) for _ in self.strides)
        if not all(r > 1 for r in self.reg_maxs):
            raise ValueError("DetectionLoss requires reg_max > 1 for all levels (e.g. 16 or (16, 24))")
        self.use_dfl = True
        self.reg_scales = tuple(reg_scales) if reg_scales is not None else tuple(1.0 for _ in self.strides)
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight
        self.router_weight = float(router_weight)
        self.inner_iou_ratio = float(inner_iou_ratio)
        self.register_buffer('proj', torch.arange(max(self.reg_maxs), dtype=torch.float32), persistent=False)
        self.assigner = TaskAlignedAssigner(topk=topk, alpha=tal_alpha, beta=tal_beta)
        self.cls_criterion = TALBCELoss()
        self._grid_cache = {}

    def _get_grid_tensors(self, shapes, device, dtype, level_offset=0):
        key = (shapes, device, dtype, level_offset, self.slot_scale_ranges)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached

        anchors_all, stride_all, reg_scale_all, slot_min_all, slot_max_all = [], [], [], [], []
        for idx, (h, w) in enumerate(shapes):
            lvl = idx + level_offset
            s = self.strides[lvl]
            anchors_all.append(make_anchors(h, w, s, device, dtype))
            stride_all.append(torch.full((h * w, 1), float(s), device=device, dtype=dtype))
            reg_scale_all.append(torch.full((h * w, 1), float(self.reg_scales[lvl]), device=device, dtype=dtype))
            if self.slot_scale_ranges is not None:
                lo, hi = self.slot_scale_ranges[lvl]
                slot_min_all.append(torch.full((h * w,), float(lo), device=device, dtype=dtype))
                slot_max_all.append(torch.full((h * w,), float(hi), device=device, dtype=dtype))

        img_h = float(shapes[0][0] * self.strides[level_offset])
        img_w = float(shapes[0][1] * self.strides[level_offset])
        cached = (
            torch.cat(anchors_all, dim=0),
            torch.cat(stride_all, dim=0),
            torch.cat(reg_scale_all, dim=0),
            torch.cat(slot_min_all, dim=0).view(1, 1, -1) if slot_min_all else None,
            torch.cat(slot_max_all, dim=0).view(1, 1, -1) if slot_max_all else None,
            torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=dtype),
        )
        self._grid_cache[key] = cached
        return cached

    @staticmethod
    def _router_focal_loss(tile_logits, gt_bboxes, mask_gt, grid_meta, p3_max_size, alpha=0.25, gamma=2.0):
        """Sigmoid Focal BCE supervising tiles that overlap any small GT box (sqrt(w*h) <= p3_max_size)."""
        gh, gw, ts = grid_meta
        device, dtype = tile_logits.device, torch.float32
        logits = tile_logits.float()  # (B, gh*gw)
        b = logits.size(0)
        tile_px = float(ts * 8)

        ty, tx = torch.meshgrid(
            torch.arange(gh, device=device, dtype=dtype),
            torch.arange(gw, device=device, dtype=dtype),
            indexing='ij',
        )
        t_x1 = (tx.reshape(1, 1, -1) * tile_px)
        t_y1 = (ty.reshape(1, 1, -1) * tile_px)
        t_x2 = t_x1 + tile_px
        t_y2 = t_y1 + tile_px

        if gt_bboxes.size(1) > 0:
            gt_w = (gt_bboxes[..., 2] - gt_bboxes[..., 0]).clamp(min=0.0)
            gt_h = (gt_bboxes[..., 3] - gt_bboxes[..., 1]).clamp(min=0.0)
            small_gt = mask_gt & ((gt_w * gt_h).sqrt() <= p3_max_size)  # (B, M)
            overlap = (
                (gt_bboxes[..., 0:1] < t_x2) & (gt_bboxes[..., 2:3] > t_x1) &
                (gt_bboxes[..., 1:2] < t_y2) & (gt_bboxes[..., 3:4] > t_y1) &
                small_gt.unsqueeze(-1)
            )
            targets = overlap.any(dim=1).to(dtype)  # (B, gh*gw)
        else:
            targets = torch.zeros((b, gh * gw), device=device, dtype=dtype)

        probs = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * ((1.0 - p_t).pow(gamma)) * ce
        return loss.sum() / targets.sum().clamp(min=1.0)

    def forward(self, cls_logits, reg_preds, targets, p3_out=None):
        """
        cls_logits: Tensor (B, C, H, W) or list/tuple of Tensors per scale
        reg_preds:  Tensor (B, 4, H, W) or list/tuple of Tensors per scale
        targets:    list of B dicts {'boxes': (M, 4) xyxy pixels, 'labels': (M,) long}
        p3_out:     optional training tuple from SpatialTileP3Head:
                    `(cls_tiles, raw_tiles, p3_anchors, tile_logits, (gh, gw, ts))`
        """
        if isinstance(cls_logits, torch.Tensor):
            cls_list, reg_list = [cls_logits], [reg_preds]
        else:
            cls_list, reg_list = cls_logits, reg_preds

        lvl_off = 1 if p3_out is not None else 0
        assert len(cls_list) + lvl_off == len(self.strides), (
            f"Expected {len(self.strides)} feature levels, got {len(cls_list) + lvl_off}"
        )

        device = cls_list[0].device
        dtype = torch.float32
        b = cls_list[0].size(0)
        c = cls_list[0].size(1)

        shapes = tuple((x.size(2), x.size(3)) for x in cls_list)
        base_anchors, stride_vec, reg_scale_vec, slot_min, slot_max, _ = self._get_grid_tensors(
            shapes, device, dtype, level_offset=lvl_off,
        )

        pred_cls_all, pred_reg_all, pred_dist_all = [], [], []
        proj = self.proj.to(device=device, dtype=dtype) if self.proj is not None else None

        if p3_out is not None:
            cls_tiles, raw_tiles, p3_anchors, tile_logits, grid_meta = p3_out
            n_p3 = p3_anchors.size(1)
            rm_p3 = self.reg_maxs[0]
            s_p3 = float(self.strides[0])
            rs_p3 = float(self.reg_scales[0])

            pred_cls_all.append(cls_tiles.float().permute(0, 2, 3, 1).reshape(b, n_p3, c))
            dist_p3 = raw_tiles.float().permute(0, 2, 3, 1).reshape(b, n_p3, 4, rm_p3)
            pred_dist_all.append(dist_p3)
            pred_reg_all.append((dist_p3.softmax(dim=-1) * proj[:rm_p3]).sum(dim=-1) * rs_p3)

            anchors = torch.cat([p3_anchors.to(dtype=dtype), base_anchors[None, :, :].expand(b, -1, -1)], dim=1)
            stride_vec = torch.cat([torch.full((n_p3, 1), s_p3, device=device, dtype=dtype), stride_vec], dim=0)
            reg_scale_vec = torch.cat([torch.full((n_p3, 1), rs_p3, device=device, dtype=dtype), reg_scale_vec], dim=0)
            if self.slot_scale_ranges is not None:
                lo_p3, hi_p3 = self.slot_scale_ranges[0]
                slot_min = torch.cat([torch.full((1, 1, n_p3), float(lo_p3), device=device, dtype=dtype), slot_min], dim=-1)
                slot_max = torch.cat([torch.full((1, 1, n_p3), float(hi_p3), device=device, dtype=dtype), slot_max], dim=-1)
        else:
            anchors = base_anchors

        for idx, (cls_l, reg_l) in enumerate(zip(cls_list, reg_list)):
            lvl = idx + lvl_off
            cls_f = cls_l.float()
            reg_f = reg_l.float()
            pred_cls_all.append(cls_f.permute(0, 2, 3, 1).reshape(b, -1, c))
            rm_i = self.reg_maxs[lvl]
            if rm_i > 1:
                dist_i = reg_f.permute(0, 2, 3, 1).reshape(b, -1, 4, rm_i)
                pred_dist_all.append(dist_i)
                pred_reg_all.append((dist_i.softmax(dim=-1) * proj[:rm_i]).sum(dim=-1) * float(self.reg_scales[lvl]))
            else:
                pred_reg_all.append(reg_f.permute(0, 2, 3, 1).reshape(b, -1, 4))

        pred_cls = torch.cat(pred_cls_all, dim=1)       # (B, N, C)
        pred_reg = torch.cat(pred_reg_all, dim=1)       # (B, N, 4)
        same_reg_max = len(set(self.reg_maxs)) == 1
        pred_dist = torch.cat(pred_dist_all, dim=1) if (pred_dist_all and same_reg_max) else None
        anc_b = anchors if anchors.dim() == 3 else anchors[None, :, :]
        pred_bboxes = dist2bbox(pred_reg, anc_b, stride_vec[None, :, :])  # (B, N, 4)

        pred_scores = pred_cls.detach().sigmoid()
        pred_bboxes_det = pred_bboxes.detach()

        max_gt = max((t['boxes'].size(0) for t in targets), default=0)
        if max_gt > 0:
            pack_dev = device if targets[0]['boxes'].device == device else torch.device('cpu')
            gt_bboxes = torch.zeros((b, max_gt, 4), device=pack_dev, dtype=dtype)
            gt_labels = torch.zeros((b, max_gt), device=pack_dev, dtype=torch.long)
            mask_gt = torch.zeros((b, max_gt), device=pack_dev, dtype=torch.bool)
            for i, t in enumerate(targets):
                n = t['boxes'].size(0)
                if n > 0:
                    gt_bboxes[i, :n] = t['boxes'].to(device=pack_dev, dtype=dtype)
                    gt_labels[i, :n] = t['labels'].to(device=pack_dev, dtype=torch.long)
                    mask_gt[i, :n] = True
            if pack_dev != device:
                gt_bboxes = gt_bboxes.to(device=device, non_blocking=True)
                gt_labels = gt_labels.to(device=device, non_blocking=True)
                mask_gt = mask_gt.to(device=device, non_blocking=True)
        else:
            gt_bboxes = torch.zeros((b, 0, 4), device=device, dtype=dtype)
            gt_labels = torch.zeros((b, 0), device=device, dtype=torch.long)
            mask_gt = torch.zeros((b, 0), device=device, dtype=torch.bool)

        target_scores, target_bboxes, fg_mask = self.assigner(
            pred_scores, pred_bboxes_det, anchors, gt_labels, gt_bboxes, mask_gt,
            slot_min=slot_min, slot_max=slot_max,
        )

        norm = target_scores.sum().clamp(min=1.0)
        loss_cls = self.cls_criterion(pred_cls, target_scores) / norm

        loss_router = None
        if p3_out is not None and self.router_weight > 0.0:
            p3_max_sz = float(self.slot_scale_ranges[0][1]) if self.slot_scale_ranges is not None else 64.0
            loss_router = self._router_focal_loss(tile_logits, gt_bboxes, mask_gt, grid_meta, p3_max_sz)

        anc_full = anc_b.expand(b, -1, -1)
        if fg_mask.any():
            box_weight = target_scores.sum(dim=-1)[fg_mask]
            pred_fg = pred_bboxes[fg_mask]
            tgt_fg = target_bboxes[fg_mask]
            ciou_elem = 1.0 - bbox_ciou(pred_fg, tgt_fg, inner_ratio=self.inner_iou_ratio)
            loss_ciou = (ciou_elem * box_weight).sum() / norm
            if pred_dist is not None:
                anc_fg = anc_full[fg_mask]
                unit_s_fg = (stride_vec * reg_scale_vec)[None, :, :].expand(b, -1, -1)[fg_mask]
                tgt_dist = bbox2dist(anc_fg, tgt_fg, unit_s_fg, self.reg_maxs[0])
                dfl_elem = df_loss(pred_dist[fg_mask], tgt_dist)
                loss_dfl = (dfl_elem * box_weight).sum() / norm
            else:
                loss_dfl = pred_reg.new_tensor(0.0)
                offset = 0
                for idx, dist_i in enumerate(pred_dist_all):
                    n_i = dist_i.size(1)
                    fg_i = fg_mask[:, offset:offset + n_i]
                    if fg_i.any():
                        anc_i = anc_full[:, offset:offset + n_i][fg_i]
                        unit_i = (
                            stride_vec[offset:offset + n_i] * reg_scale_vec[offset:offset + n_i]
                        )[None, :, :].expand(b, -1, -1)[fg_i]
                        tgt_i = target_bboxes[:, offset:offset + n_i][fg_i]
                        bw_i = target_scores[:, offset:offset + n_i].sum(dim=-1)[fg_i]
                        tgt_dist_i = bbox2dist(anc_i, tgt_i, unit_i, self.reg_maxs[idx])
                        loss_dfl = loss_dfl + (df_loss(dist_i[fg_i], tgt_dist_i) * bw_i).sum()
                    offset += n_i
                loss_dfl = loss_dfl / norm
            loss_box = self.box_weight * loss_ciou + self.dfl_weight * loss_dfl
            total_loss = self.cls_weight * loss_cls + loss_box
            logs = {
                'loss_cls': loss_cls.detach(),
                'loss_box': loss_box.detach(),
                'loss_ciou': loss_ciou.detach(),
                'loss_dfl': loss_dfl.detach(),
            }
        else:
            loss_box = pred_reg.sum() * 0.0
            total_loss = self.cls_weight * loss_cls + loss_box
            logs = {
                'loss_cls': loss_cls.detach(),
                'loss_box': loss_box.detach(),
            }

        if loss_router is not None:
            total_loss = total_loss + self.router_weight * loss_router
            logs['loss_router'] = loss_router.detach()
        return total_loss, logs
