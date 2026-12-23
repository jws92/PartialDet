import argparse
import copy
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import batched_nms

from dataset import NORM_SCALE, NORM_SHIFT, VOC_CLASSES, VOCDataset, collate_fn, normalize_batch
from loss.detection_loss import dist2bbox, make_anchors
from model.detector import PartialDet
from train import _match_image_predictions, compute_ap, load_config, print_eval_results


class PinnedLetterbox:
    """Zero-allocation OpenCV letterbox into a reusable pinned uint8 (1, H, W, 3) BGR buffer."""

    def __init__(self, img_size: int = 640, pad_val: int = 114):
        self.img_size = img_size
        self.pad_val = pad_val
        self._buf = torch.full((1, img_size, img_size, 3), pad_val, dtype=torch.uint8, pin_memory=True)
        self._np = self._buf[0].numpy()
        self._last_box = None

    def __call__(self, img_bgr: np.ndarray, device: torch.device):
        h, w = img_bgr.shape[:2]
        scale = min(self.img_size / w, self.img_size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        left = (self.img_size - nw) // 2
        top = (self.img_size - nh) // 2
        box = (top, left, nh, nw)

        # Only refill border pixels if letterbox region changed from previous frame
        if self._last_box != box:
            if top > 0:
                self._np[:top, :] = self.pad_val
                self._np[top + nh:, :] = self.pad_val
            if left > 0:
                self._np[:, :left] = self.pad_val
                self._np[:, left + nw:] = self.pad_val
            self._last_box = box

        dst = self._np[top:top + nh, left:left + nw]
        if (w, h) != (nw, nh):
            cv2.resize(img_bgr, (nw, nh), dst=dst, interpolation=cv2.INTER_LINEAR)
        else:
            np.copyto(dst, img_bgr)

        t = self._buf.to(device, non_blocking=True)
        return t, (scale, left, top, w, h)


class _ExportWrapper(nn.Module):
    """Wrap fused PartialDet for ONNX/TRT export.
    - `preproc=True`: accepts uint8 NHWC BGR (B, H, W, 3) directly; folds BGR->RGB into Stem.conv1
      and performs NCHW + ImageNet normalization inside TRT.
    - `decode=True`: bakes anchor-grid, sigmoid, and ltrb->xyxy decoding into TRT, outputting
      `(boxes [B, N, 4], scores [B, N, C])`.
    """

    def __init__(self, model: PartialDet, img_size: int = 640, decode: bool = True, preproc: bool = False):
        super().__init__()
        self.model = model
        self.decode = decode
        self.preproc = preproc
        self.p3_mode = getattr(model, 'p3_mode', 'none')
        self.base_strides = (16, 32)

        if preproc:
            # Fold BGR -> RGB channel reversal into Stem.conv1 weights (zero runtime cost)
            conv1 = self.model.backbone.downsample_layers[0].conv1.conv
            with torch.no_grad():
                conv1.weight.copy_(conv1.weight.flip(1))
            bgr_scale = NORM_SCALE.flip(0).view(1, 3, 1, 1)
            bgr_shift = NORM_SHIFT.flip(0).view(1, 3, 1, 1)
            self.register_buffer('bgr_scale', bgr_scale, persistent=False)
            self.register_buffer('bgr_shift', bgr_shift, persistent=False)

        if decode:
            for i, s in enumerate(self.base_strides):
                grid = img_size // s
                anchors = make_anchors(grid, grid, s, device=torch.device('cpu'), dtype=torch.float32)
                self.register_buffer(f'anchors_{i}', anchors.unsqueeze(0), persistent=False)

    def forward(self, x):
        if self.preproc:
            target_dtype = self.model.backbone.downsample_layers[0].conv1.conv.weight.dtype
            x = x.to(dtype=target_dtype).permute(0, 3, 1, 2)
            x = x * self.bgr_scale.to(dtype=target_dtype) - self.bgr_shift.to(dtype=target_dtype)

        out = self.model(x)
        if self.p3_mode == 'topk':
            cls_list, reg_list, (cls_p3, reg_p3, anchors_p3) = out
            if not self.decode:
                return (*cls_list, *reg_list, cls_p3, reg_p3, anchors_p3)
        else:
            cls_list, reg_list = out
            if not self.decode:
                return (*cls_list, *reg_list)

        b, c = cls_list[0].shape[0], cls_list[0].shape[1]
        probs_all, boxes_all = [], []
        if self.p3_mode == 'topk':
            probs_all.append(cls_p3.sigmoid())
            boxes_all.append(dist2bbox(reg_p3, anchors_p3.to(dtype=reg_p3.dtype), 8.0))
        for i, (cls_f, reg_f, s) in enumerate(zip(cls_list, reg_list, self.base_strides)):
            anchors = getattr(self, f'anchors_{i}').to(dtype=reg_f.dtype)
            probs = cls_f.permute(0, 2, 3, 1).reshape(b, -1, c).sigmoid()
            reg = reg_f.permute(0, 2, 3, 1).reshape(b, -1, 4)
            boxes = dist2bbox(reg, anchors, float(s))
            probs_all.append(probs)
            boxes_all.append(boxes)
        return torch.cat(boxes_all, dim=1), torch.cat(probs_all, dim=1)


def load_fused_model(weights_path: str, cfg_path: str, device: torch.device) -> PartialDet:
    """Load EMA (or raw) weights into PartialDet and fuse Conv+BN / LayerScale / PEG layers."""
    cfg = load_config(cfg_path)
    reg_max = cfg['loss']['reg_max']
    if isinstance(reg_max, list):
        reg_max = tuple(int(x) for x in reg_max)

    ckpt = torch.load(weights_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'ema' in ckpt:
        state = ckpt['ema']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
    else:
        state = ckpt
    state = {k: v for k, v in state.items() if not k.startswith('aux_head.')}

    model = PartialDet(
        num_classes=len(VOC_CLASSES),
        use_aux_head=False,
        reg_max=reg_max,
        **cfg['model'],
    )
    model.load_state_dict(state)
    model.eval()
    model.fuse()
    return model.to(device)


@torch.no_grad()
def export_onnx(model: PartialDet, onnx_path: str, img_size: int = 640,
                fp16: bool = True, decode: bool = True, preproc: bool = False,
                dynamic_batch: bool = True, opset: int = 17):
    """Export fused PartialDet to ONNX (FP16 or FP32) and validate the exported graph."""
    import onnx

    device = next(model.parameters()).device
    export_model = copy.deepcopy(model).eval()
    if fp16:
        export_model.half()

    wrapper = _ExportWrapper(export_model, img_size=img_size, decode=decode, preproc=preproc).to(device).eval()
    if preproc:
        dummy = torch.zeros(1, img_size, img_size, 3, device=device, dtype=torch.uint8)
    else:
        dummy = torch.randn(1, 3, img_size, img_size, device=device, dtype=torch.float16 if fp16 else torch.float32)

    input_names = ['images']
    output_names = ['boxes', 'scores'] if decode else ['cls_s', 'cls_l', 'reg_s', 'reg_l']
    dynamic_axes = (
        {name: {0: 'batch'} for name in (*input_names, *output_names)}
        if dynamic_batch else None
    )

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        onnx_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
    prec = 'FP16' if fp16 else 'FP32'
    tags = ', '.join(x for x in (prec, 'preproc' if preproc else None, 'decoded' if decode else 'raw') if x)
    print(f"[ONNX] Exported & verified ({tags}): {onnx_path} ({size_mb:.2f} MB, opset={opset})", flush=True)


def _attach_efficient_nms(network, boxes_tensor, scores_tensor,
                          score_thresh: float = 0.25, iou_thresh: float = 0.45, max_det: int = 100):
    """Append TensorRT native EfficientNMS_TRT plugin to `(boxes [B, N, 4], scores [B, N, C])`."""
    import tensorrt as trt

    trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), '')
    creator = trt.get_plugin_registry().get_creator('EfficientNMS_TRT', '1', '')
    if creator is None:
        raise RuntimeError("EfficientNMS_TRT plugin creator not found in TensorRT registry.")

    fields = trt.PluginFieldCollection([
        trt.PluginField('background_class', np.array([-1], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField('max_output_boxes', np.array([max_det], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField('score_threshold', np.array([score_thresh], dtype=np.float32), trt.PluginFieldType.FLOAT32),
        trt.PluginField('iou_threshold', np.array([iou_thresh], dtype=np.float32), trt.PluginFieldType.FLOAT32),
        trt.PluginField('score_activation', np.array([0], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField('box_coding', np.array([0], dtype=np.int32), trt.PluginFieldType.INT32),
    ])
    plugin = creator.create_plugin('efficient_nms', fields)
    nms_layer = network.add_plugin_v2([boxes_tensor, scores_tensor], plugin)
    nms_layer.name = 'EfficientNMS'

    out_names = ('num_dets', 'det_boxes', 'det_scores', 'det_classes')
    for i, name in enumerate(out_names):
        t = nms_layer.get_output(i)
        t.name = name
        network.mark_output(t)


def build_trt_engine(onnx_path: str, engine_path: str, fp16: bool = True,
                     min_batch: int = 1, opt_batch: int = 1, max_batch: int = 16,
                     img_size: int = 640, workspace_gb: float = 4.0,
                     add_nms: bool = False, nms_conf: float = 0.25, nms_iou: float = 0.45, max_det: int = 100,
                     verbose: bool = False):
    """Build a serialized TensorRT engine directly via TensorRT 10/11 Python API (no trtexec).
    Uses Strongly Typed Networks (TRT 11 standard). Optionally appends `EfficientNMS_TRT`.
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, '')
    builder = trt.Builder(logger)
    net_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(onnx_path):
        errors = "\n".join(f"  [{i}] {parser.get_error(i)}" for i in range(parser.num_errors))
        raise RuntimeError(f"Failed to parse ONNX file {onnx_path}:\n{errors}")

    if add_nms:
        assert network.num_outputs == 2, f"Expected 2 outputs (boxes, scores) for EfficientNMS, got {network.num_outputs}"
        boxes_t = network.get_output(0)
        scores_t = network.get_output(1)
        network.unmark_output(boxes_t)
        network.unmark_output(scores_t)
        _attach_efficient_nms(network, boxes_t, scores_t, score_thresh=nms_conf, iou_thresh=nms_iou, max_det=max_det)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    inp = network.get_input(0)
    if inp.shape[0] == -1:
        profile = builder.create_optimization_profile()
        # Handle both NCHW (-1, 3, H, W) and NHWC (-1, H, W, 3)
        tail = tuple(inp.shape[1:])
        profile.set_shape(
            inp.name,
            min=(min_batch, *tail),
            opt=(opt_batch, *tail),
            max=(max_batch, *tail),
        )
        config.add_optimization_profile(profile)

    precision = 'FP16 (Strongly Typed)' if fp16 else 'FP32 (Strongly Typed)'
    nms_tag = f" + EfficientNMS(conf={nms_conf}, iou={nms_iou}, max_det={max_det})" if add_nms else ""
    print(
        f"[TRT] Building {precision}{nms_tag} engine (TensorRT {trt.__version__}, "
        f"batch={min_batch}/{opt_batch}/{max_batch}, workspace={workspace_gb:g} GB)...",
        flush=True,
    )
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build_serialized_network() returned None.")

    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, 'wb') as f:
        f.write(serialized)

    dt = time.perf_counter() - t0
    size_mb = os.path.getsize(engine_path) / (1024 ** 2)
    print(f"[TRT] Saved engine: {engine_path} ({size_mb:.2f} MB, built in {dt:.1f}s)", flush=True)


class TRTEngine:
    """Modern TensorRT 10/11 runtime wrapper using PyTorch CUDA tensors & non-default stream (no PyCUDA)."""

    def __init__(self, engine_path: str, strides=(16, 32)):
        import tensorrt as trt

        self.strides = strides
        self._trt = trt
        self._dtype_map = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
            trt.uint8: torch.uint8,
            trt.bool: torch.bool,
        }
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, '')
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.input_names = []
        self.output_names = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self.input_dtype = self._dtype_map[self.engine.get_tensor_dtype(self.input_names[0])]
        self.has_nms = (self.output_names == ['num_dets', 'det_boxes', 'det_scores', 'det_classes'])
        self.decoded = (self.output_names == ['boxes', 'scores'])
        self._outputs = {}
        self._stream = torch.cuda.Stream()

    def eval(self):
        return self

    def __call__(self, x: torch.Tensor):
        inp_name = self.input_names[0]
        x_in = x if (x.dtype == self.input_dtype and x.is_contiguous()) else x.contiguous().to(dtype=self.input_dtype)

        self.context.set_input_shape(inp_name, tuple(x_in.shape))
        self.context.set_tensor_address(inp_name, x_in.data_ptr())

        outs = []
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = self._dtype_map[self.engine.get_tensor_dtype(name)]
            buf = self._outputs.get(name)
            if buf is None or tuple(buf.shape) != shape or buf.dtype != dtype or buf.device != x_in.device:
                buf = torch.empty(shape, dtype=dtype, device=x_in.device)
                self._outputs[name] = buf
            self.context.set_tensor_address(name, buf.data_ptr())
            outs.append(buf)

        cur_stream = torch.cuda.current_stream(x_in.device)
        self._stream.wait_stream(cur_stream)
        ok = self.context.execute_async_v3(stream_handle=self._stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3() failed.")
        cur_stream.wait_stream(self._stream)

        if self.has_nms:
            return outs[0], outs[1], outs[2], outs[3]
        if self.decoded:
            return outs[0], outs[1]
        if len(outs) == 4:
            return [outs[0], outs[1]], [outs[2], outs[3]]
        return outs


@torch.no_grad()
def postprocess_trt_nms(num_dets: torch.Tensor, det_boxes: torch.Tensor,
                        det_scores: torch.Tensor, det_classes: torch.Tensor, meta):
    """Minimal postprocess for EfficientNMS_TRT outputs: single slice + inverse letterbox."""
    n = int(num_dets[0, 0].item())
    if n == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
    b_np = det_boxes[0, :n].float().cpu().numpy()
    s_np = det_scores[0, :n].float().cpu().numpy()
    l_np = det_classes[0, :n].cpu().numpy().astype(np.int64)
    scale, left, top, w, h = meta
    b_np[:, [0, 2]] = np.clip((b_np[:, [0, 2]] - left) / scale, 0.0, float(w))
    b_np[:, [1, 3]] = np.clip((b_np[:, [1, 3]] - top) / scale, 0.0, float(h))
    return b_np, s_np, l_np


@torch.no_grad()
def nms_decoded(boxes: torch.Tensor, scores: torch.Tensor,
                conf_thresh: float = 0.25, iou_thresh: float = 0.45,
                pre_nms_topk: int = 30000, max_det: int = 300):
    """Fast class-aware NMS directly on TRT-decoded `(boxes [B, N, 4], scores [B, N, C])`."""
    device = boxes.device
    results = []
    for i in range(boxes.size(0)):
        scores_i = scores[i]
        anchor_idx, class_idx = (scores_i >= conf_thresh).nonzero(as_tuple=True)
        if anchor_idx.numel() == 0:
            results.append({
                'boxes': torch.empty((0, 4), device=device, dtype=torch.float32),
                'scores': torch.empty((0,), device=device, dtype=torch.float32),
                'labels': torch.empty((0,), device=device, dtype=torch.long),
            })
            continue
        cand_scores = scores_i[anchor_idx, class_idx].float()
        if pre_nms_topk is not None and cand_scores.numel() > pre_nms_topk:
            cand_scores, topk_sel = cand_scores.topk(pre_nms_topk)
            anchor_idx = anchor_idx[topk_sel]
            class_idx = class_idx[topk_sel]
        cand_boxes = boxes[i, anchor_idx].float()
        keep = batched_nms(cand_boxes, cand_scores, class_idx, iou_thresh)[:max_det]
        results.append({
            'boxes': cand_boxes[keep],
            'scores': cand_scores[keep],
            'labels': class_idx[keep],
        })
    return results


@torch.no_grad()
def postprocess_trt_decoded(boxes: torch.Tensor, scores: torch.Tensor, meta,
                            conf_thresh: float = 0.25, iou_thresh: float = 0.45, max_det: int = 300):
    """Single-image NMS + inverse letterbox for decoded TRT outputs."""
    det = nms_decoded(boxes, scores, conf_thresh=conf_thresh, iou_thresh=iou_thresh, max_det=max_det)[0]
    b_np = det['boxes'].cpu().numpy()
    s_np = det['scores'].cpu().numpy()
    l_np = det['labels'].cpu().numpy()
    if b_np.shape[0] > 0:
        scale, left, top, w, h = meta
        b_np[:, [0, 2]] = np.clip((b_np[:, [0, 2]] - left) / scale, 0.0, float(w))
        b_np[:, [1, 3]] = np.clip((b_np[:, [1, 3]] - top) / scale, 0.0, float(h))
    return b_np, s_np, l_np


@torch.no_grad()
def evaluate_trt_engine(trt_engine: TRTEngine, loader, device: torch.device,
                        conf_thresh: float = 0.001, nms_iou_thresh: float = 0.6):
    """Evaluate decoded or EfficientNMS TRT engine on VOCDataset (clean-room COCO 101-pt)."""
    iou_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    num_classes = len(VOC_CLASSES)
    num_thresh = len(iou_thresholds)
    tp_list, conf_list, pred_cls_list = [], [], []
    gt_counts = np.zeros(num_classes, dtype=np.int64)

    norm_scale = NORM_SCALE.to(device)
    norm_shift = NORM_SHIFT.to(device)
    takes_uint8_bgr = (trt_engine.input_dtype == torch.uint8)

    for imgs, targets in loader:
        if takes_uint8_bgr:
            # VOCDataset returns RGB uint8 (B, H, W, 3) -> flip to BGR uint8 for preproc engine
            x = imgs.to(device, non_blocking=True).flip(-1).contiguous()
        else:
            x = normalize_batch(imgs.to(device, non_blocking=True), norm_scale, norm_shift)

        if trt_engine.has_nms:
            num_dets, det_boxes, det_scores, det_classes = trt_engine(x)
            dets = []
            for i in range(x.size(0)):
                n = int(num_dets[i, 0].item())
                dets.append({
                    'boxes': det_boxes[i, :n].float(),
                    'scores': det_scores[i, :n].float(),
                    'labels': det_classes[i, :n].long(),
                })
        else:
            boxes, scores = trt_engine(x)
            dets = nms_decoded(boxes, scores, conf_thresh=conf_thresh, iou_thresh=nms_iou_thresh)

        for det, tgt in zip(dets, targets):
            gt_boxes, gt_labels = tgt['boxes'], tgt['labels']
            if gt_labels.numel() > 0:
                for c_id in gt_labels.tolist():
                    gt_counts[c_id] += 1
            p_boxes, p_scores, p_labels = det['boxes'].cpu(), det['scores'].cpu(), det['labels'].cpu()
            if p_boxes.size(0) == 0:
                continue
            tp_list.append(_match_image_predictions(p_boxes, p_scores, p_labels, gt_boxes, gt_labels, iou_thresholds))
            conf_list.append(p_scores.numpy())
            pred_cls_list.append(p_labels.numpy())

    tp_all = np.concatenate(tp_list, axis=0)
    conf_all = np.concatenate(conf_list, axis=0)
    cls_all = np.concatenate(pred_cls_list, axis=0)
    order = np.argsort(-conf_all)
    tp_all, cls_all = tp_all[order], cls_all[order]

    ap50_list, ap75_list, ap50_95_list = [], [], []
    per_class = {}
    for c in range(num_classes):
        cname = VOC_CLASSES[c]
        n_gt = int(gt_counts[c])
        c_mask = cls_all == c
        tp_c = tp_all[c_mask].astype(np.float64)
        tp_cum = np.cumsum(tp_c, axis=0)
        fp_cum = np.cumsum(1.0 - tp_c, axis=0)
        rec = tp_cum / n_gt
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps_t = [compute_ap(rec[:, t], prec[:, t], method='coco101') for t in range(num_thresh)]
        per_class[cname] = {'ap50': round(aps_t[0], 4), 'ap50_95': round(sum(aps_t) / num_thresh, 4), 'gt': n_gt}
        ap50_list.append(aps_t[0])
        ap75_list.append(aps_t[5])
        ap50_95_list.append(sum(aps_t) / num_thresh)
    return {
        'map50': sum(ap50_list) / num_classes,
        'map75': sum(ap75_list) / num_classes,
        'map50_95': sum(ap50_95_list) / num_classes,
        'per_class': per_class,
    }


@torch.no_grad()
def benchmark_fn(fn, x: torch.Tensor, warmup: int = 20, iters: int = 100):
    for _ in range(warmup):
        _ = fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description='Custom PyTorch -> ONNX -> TensorRT 10/11 converter for PartialDet')
    parser.add_argument('--weights', type=str, default='checkpoints/best.pt')
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--output', type=str, default='checkpoints/partialdet_fp16.engine')
    parser.add_argument('--onnx-path', type=str, default='', help='Optional ONNX path (default: alongside --output)')
    parser.add_argument('--keep-onnx', action='store_true', help='Keep intermediate ONNX file after building engine')
    parser.add_argument('--no-decode', action='store_true', help='Export raw head outputs instead of decoded (boxes, scores)')
    parser.add_argument('--no-preproc', action='store_true', help='Disable in-TRT uint8 BGR preprocessing (expect normalized NCHW input)')
    parser.add_argument('--no-trt-nms', action='store_true', help='Disable TensorRT EfficientNMS_TRT plugin')
    parser.add_argument('--nms-conf', type=float, default=0.25, help='EfficientNMS score threshold')
    parser.add_argument('--nms-iou', type=float, default=0.45, help='EfficientNMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=100, help='EfficientNMS max output boxes')
    parser.add_argument('--fp32', action='store_true', help='Build FP32 engine instead of FP16')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--min-batch', type=int, default=1)
    parser.add_argument('--opt-batch', type=int, default=1)
    parser.add_argument('--max-batch', type=int, default=16)
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--workspace', type=float, default=4.0, help='TRT workspace memory limit in GB')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--verify-map', action='store_true', help='Verify VOC2007 test mAP using the built TRT engine')
    args = parser.parse_args()

    device = torch.device('cuda')
    pt_model = load_fused_model(args.weights, args.config, device)

    onnx_path = args.onnx_path or os.path.splitext(args.output)[0] + '.onnx'
    dynamic_batch = (args.min_batch != args.max_batch)
    fp16 = not args.fp32
    preproc = not args.no_preproc
    trt_nms = (not args.no_trt_nms) and (not args.no_decode)
    decode = (not args.no_decode) or trt_nms

    export_onnx(
        pt_model, onnx_path, img_size=args.img_size, fp16=fp16,
        decode=decode, preproc=preproc, dynamic_batch=dynamic_batch, opset=args.opset,
    )
    build_trt_engine(
        onnx_path, args.output, fp16=fp16,
        min_batch=args.min_batch, opt_batch=args.opt_batch, max_batch=args.max_batch,
        img_size=args.img_size, workspace_gb=args.workspace,
        add_nms=trt_nms, nms_conf=args.nms_conf, nms_iou=args.nms_iou, max_det=args.max_det,
        verbose=args.verbose,
    )
    if not args.keep_onnx and os.path.exists(onnx_path):
        os.remove(onnx_path)

    if args.verify_map:
        trt_engine = TRTEngine(args.output, strides=pt_model.strides)
        cfg = load_config(args.config)
        val_ds = VOCDataset(cfg['data']['data_dir'], '2007', 'test', img_size=args.img_size, train=False)
        val_bs = min(16, args.max_batch)
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=val_bs, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn,
        )
        t0 = time.perf_counter()
        metrics = evaluate_trt_engine(
            trt_engine, val_loader, device,
            conf_thresh=cfg['eval']['conf_thresh'],
            nms_iou_thresh=cfg['eval']['iou_thresh'],
        )
        print_eval_results(metrics, header=f"\nTensorRT Engine Evaluation ({args.output}, {time.perf_counter() - t0:.1f}s)")


if __name__ == '__main__':
    main()
