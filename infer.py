import argparse
import os
import time

import cv2
import numpy as np
import torch

from dataset import VOC_CLASSES
from loss.nms import decode_predictions
from model.detector import PartialDet

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
TRT_EXTS = {'.engine', '.trt', '.plan'}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Deterministic BGR palette for 20 VOC classes
PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
    (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0),
    (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100), (236, 24, 0),
    (255, 56, 132), (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
]


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def collect_images(source):
    if os.path.isfile(source):
        return [source]
    if os.path.isdir(source):
        paths = [
            os.path.join(source, f)
            for f in sorted(os.listdir(source))
            if os.path.splitext(f)[1].lower() in IMG_EXTS
        ]
        if not paths:
            raise FileNotFoundError(f"No image files found in directory: {source}")
        return paths
    raise FileNotFoundError(f"Source path not found: {source}")


def make_norm_tensors(device, dtype=torch.float32):
    """Precompute fused scale = 1 / (255 * std) and shift = mean / std on target device."""
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    scale = (1.0 / 255.0) / std
    shift = mean / std
    return scale, shift


def preprocess_bgr(img_bgr, img_size=640, device=None, dtype=torch.float32, norm_tensors=None):
    """OpenCV letterbox (uint8) + device-accelerated BGR->RGB & ImageNet norm -> (1, 3, H, W)."""
    h, w = img_bgr.shape[:2]
    scale = min(img_size / w, img_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_w, pad_h = img_size - nw, img_size - nh
    left, top = pad_w // 2, pad_h // 2
    right, bottom = pad_w - left, pad_h - top

    if (w, h) != (nw, nh):
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_bgr
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    t = torch.from_numpy(padded)
    if device is not None:
        t = t.to(device, non_blocking=True)
    t = t.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)
    if norm_tensors is None:
        norm_scale, norm_shift = make_norm_tensors(t.device, dtype)
    else:
        norm_scale, norm_shift = norm_tensors
    t = t.mul_(norm_scale).sub_(norm_shift)
    return t, (scale, left, top, w, h)


def postprocess_detections(cls_logits, reg_preds, strides, meta,
                           conf_thresh=0.25, score_thresh=0.25,
                           iou_thresh=0.45, sigma=0.5, nms_method='nms', max_det=300,
                           p3_out=None):
    """Decode model outputs with NMS/Soft-NMS and map boxes back to original image coordinates."""
    det = decode_predictions(
        cls_logits, reg_preds, strides=strides,
        conf_thresh=conf_thresh, score_thresh=score_thresh,
        iou_thresh=iou_thresh, sigma=sigma, method=nms_method, max_det=max_det,
        p3_out=p3_out,
    )[0]

    boxes = det['boxes'].cpu().numpy()
    scores = det['scores'].cpu().numpy()
    labels = det['labels'].cpu().numpy()

    if boxes.shape[0] > 0:
        scale, left, top, w, h = meta
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0.0, float(w))
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0.0, float(h))

    return boxes, scores, labels


def draw_detections(img_bgr, boxes, scores, labels, class_names=VOC_CLASSES):
    """Draw bounding boxes and class/score tags on a copy of img_bgr using OpenCV."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(1, int(round(0.002 * (h + w) * 0.5)) + 1)
    font_scale = max(0.45, thickness / 3.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for box, score, cls_id in zip(boxes, scores, labels):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cls_id = int(cls_id)
        color = PALETTE[cls_id % len(PALETTE)]
        name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        tag = f"{name} {score:.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, max(1, thickness - 1))
        ty1 = max(y1 - th - baseline - 4, 0)
        ty2 = ty1 + th + baseline + 4
        tx2 = min(x1 + tw + 6, w)
        cv2.rectangle(vis, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            vis, tag, (x1 + 3, ty2 - baseline - 2),
            font, font_scale, (255, 255, 255), max(1, thickness - 1), lineType=cv2.LINE_AA,
        )
    return vis


def load_model(weights_path, device, use_ema=True, fuse=True, half=False):
    ckpt = torch.load(weights_path, map_location='cpu')
    if isinstance(ckpt, dict):
        if use_ema and 'ema' in ckpt:
            state = ckpt['ema']
            src_key = 'ema'
        elif 'model' in ckpt:
            state = ckpt['model']
            src_key = 'model'
        else:
            state = ckpt
            src_key = 'state_dict'
    else:
        state = ckpt
        src_key = 'raw'

    state = {k: v for k, v in state.items() if not k.startswith('aux_head.')}
    num_classes = (
        int(state['head.small_cls_pred.weight'].shape[0])
        if 'head.small_cls_pred.weight' in state else len(VOC_CLASSES)
    )
    if 'head.small_reg_pred.weight' in state and 'head.large_reg_pred.weight' in state:
        reg_max = (
            int(state['head.small_reg_pred.weight'].shape[0] // 4),
            int(state['head.large_reg_pred.weight'].shape[0] // 4),
        )
    else:
        reg_max = (16, 24)
    pconv_ratio = 0.25
    if 'backbone.stages.0.0.pconv.0.conv.weight' in state and 'backbone.stages.0.0.pw1.conv.weight' in state:
        c_p = int(state['backbone.stages.0.0.pconv.0.conv.weight'].shape[0])
        c_in = int(state['backbone.stages.0.0.pw1.conv.weight'].shape[1])
        pconv_ratio = c_p / c_in
    has_p3 = any(k.startswith('p3_head.') for k in state)
    p3_kwargs = {'p3_mode': 'topk'} if has_p3 else {'p3_mode': 'none'}
    if has_p3 and 'p3_head.cls_pred.weight' in state:
        p3_kwargs['p3_channels'] = int(state['p3_head.cls_pred.weight'].shape[1])

    model = PartialDet(
        num_classes=num_classes, reg_max=reg_max, pconv_ratio=pconv_ratio, **p3_kwargs,
    )
    model.load_state_dict(state)
    model.eval()
    if fuse and hasattr(model, 'fuse'):
        model.fuse()
    model.to(device)
    if half and device.type == 'cuda':
        model.half()
    return model, src_key


class TorchInferencer:
    """PyTorch (.pt) inference backend for PartialDet."""

    def __init__(self, weights_path, device, img_size=640, conf_thresh=0.25,
                 score_thresh=0.25, iou_thresh=0.45, sigma=0.5,
                 nms_method='nms', max_det=300, use_ema=True, fuse=True, half=False):
        self.weights_path = weights_path
        self.device = device
        self.img_size = img_size
        self.conf_thresh = conf_thresh
        self.score_thresh = score_thresh
        self.iou_thresh = iou_thresh
        self.sigma = sigma
        self.nms_method = nms_method
        self.max_det = max_det
        self.use_half = half and (device.type == 'cuda')
        self.fuse = fuse

        self.model, self.src_key = load_model(
            weights_path, device, use_ema=use_ema, fuse=fuse, half=self.use_half,
        )
        self.strides = getattr(self.model, 'strides', (16, 32))
        self.dtype = torch.float16 if self.use_half else torch.float32
        self.norm_tensors = make_norm_tensors(device, self.dtype)

    def info(self):
        return (
            f"Backend: PyTorch | Weights: {self.weights_path} ({self.src_key}) | "
            f"Device: {self.device} | Precision: {'FP16' if self.use_half else 'FP32'} | "
            f"Fused: {self.fuse} | Strides: {self.strides}"
        )

    @torch.no_grad()
    def warmup(self, iters=5):
        if iters <= 0:
            return
        dummy = torch.zeros((1, 3, self.img_size, self.img_size), device=self.device, dtype=self.dtype)
        for _ in range(iters):
            out = self.model(dummy)
        cls_logits, reg_preds, p3_out = (out[0], out[1], out[2]) if len(out) == 3 else (out[0], out[1], None)
        _ = decode_predictions(
            cls_logits, reg_preds, strides=self.strides,
            conf_thresh=self.conf_thresh, score_thresh=self.score_thresh,
            iou_thresh=self.iou_thresh, sigma=self.sigma,
            method=self.nms_method, max_det=self.max_det, p3_out=p3_out,
        )
        _sync(self.device)

    def preprocess(self, img_bgr):
        return preprocess_bgr(
            img_bgr, img_size=self.img_size,
            device=self.device, dtype=self.dtype, norm_tensors=self.norm_tensors,
        )

    @torch.no_grad()
    def infer(self, inp):
        return self.model(inp)

    @torch.no_grad()
    def postprocess(self, raw_out, meta):
        cls_logits, reg_preds, p3_out = (raw_out[0], raw_out[1], raw_out[2]) if len(raw_out) == 3 else (raw_out[0], raw_out[1], None)
        return postprocess_detections(
            cls_logits, reg_preds, strides=self.strides, meta=meta,
            conf_thresh=self.conf_thresh, score_thresh=self.score_thresh,
            iou_thresh=self.iou_thresh, sigma=self.sigma,
            nms_method=self.nms_method, max_det=self.max_det, p3_out=p3_out,
        )


class TRTInferencer:
    """TensorRT (.engine) inference backend supporting E2E (preproc+NMS), decoded, and raw engines."""

    def __init__(self, weights_path, device, img_size=640, conf_thresh=0.25,
                 score_thresh=0.25, iou_thresh=0.45, sigma=0.5,
                 nms_method='nms', max_det=300, strides=(16, 32)):
        if device.type != 'cuda':
            raise RuntimeError("TensorRT inference requires a CUDA device.")
        from export_trt import (
            PinnedLetterbox,
            TRTEngine,
            postprocess_trt_decoded,
            postprocess_trt_nms,
        )

        self.weights_path = weights_path
        self.device = device
        self.img_size = img_size
        self.conf_thresh = conf_thresh
        self.score_thresh = score_thresh
        self.iou_thresh = iou_thresh
        self.sigma = sigma
        self.nms_method = nms_method
        self.max_det = max_det
        self.strides = strides

        self.engine = TRTEngine(weights_path, strides=strides)
        self.in_trt_preproc = (self.engine.input_dtype == torch.uint8)
        self._post_trt_nms = postprocess_trt_nms
        self._post_trt_decoded = postprocess_trt_decoded

        if self.in_trt_preproc:
            self.letterbox = PinnedLetterbox(img_size=img_size)
            self.norm_tensors = None
        else:
            self.letterbox = None
            self.norm_tensors = make_norm_tensors(device, self.engine.input_dtype)

    def info(self):
        mode = 'E2E (NMS)' if self.engine.has_nms else ('Decoded' if self.engine.decoded else 'Raw')
        pre = 'In-TRT uint8 BGR' if self.in_trt_preproc else str(self.engine.input_dtype).replace('torch.', '')
        return (
            f"Backend: TensorRT | Engine: {self.weights_path} | "
            f"Device: {self.device} | Input: {pre} | Mode: {mode}"
        )

    @torch.no_grad()
    def warmup(self, iters=5):
        if iters <= 0:
            return
        dummy_bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        inp, meta = self.preprocess(dummy_bgr)
        for _ in range(iters):
            out = self.infer(inp)
        _ = self.postprocess(out, meta)
        _sync(self.device)

    def preprocess(self, img_bgr):
        if self.in_trt_preproc:
            return self.letterbox(img_bgr, self.device)
        return preprocess_bgr(
            img_bgr, img_size=self.img_size,
            device=self.device, dtype=self.engine.input_dtype, norm_tensors=self.norm_tensors,
        )

    @torch.no_grad()
    def infer(self, inp):
        return self.engine(inp)

    @torch.no_grad()
    def postprocess(self, raw_out, meta):
        if self.engine.has_nms:
            return self._post_trt_nms(*raw_out, meta)
        if self.engine.decoded:
            return self._post_trt_decoded(
                raw_out[0], raw_out[1], meta,
                conf_thresh=self.conf_thresh, iou_thresh=self.iou_thresh, max_det=self.max_det,
            )
        cls_logits, reg_preds = raw_out
        return postprocess_detections(
            cls_logits, reg_preds, strides=self.strides, meta=meta,
            conf_thresh=self.conf_thresh, score_thresh=self.score_thresh,
            iou_thresh=self.iou_thresh, sigma=self.sigma,
            nms_method=self.nms_method, max_det=self.max_det,
        )


def create_inferencer(args, device):
    """Select TRTInferencer for .engine/.trt/.plan files, or TorchInferencer for .pt checkpoints."""
    ext = os.path.splitext(args.weights)[1].lower()
    if ext in TRT_EXTS:
        return TRTInferencer(
            args.weights, device,
            img_size=args.img_size,
            conf_thresh=args.conf_thresh,
            score_thresh=args.score_thresh,
            iou_thresh=args.iou_thresh,
            sigma=args.sigma,
            nms_method=args.nms_method,
            max_det=args.max_det,
        )
    return TorchInferencer(
        args.weights, device,
        img_size=args.img_size,
        conf_thresh=args.conf_thresh,
        score_thresh=args.score_thresh,
        iou_thresh=args.iou_thresh,
        sigma=args.sigma,
        nms_method=args.nms_method,
        max_det=args.max_det,
        use_ema=not args.no_ema,
        fuse=not args.no_fuse,
        half=args.half,
    )


def is_video_source(source):
    """Return True for video files, webcam indices ('0', '1', ...), or stream URLs."""
    if source.isdigit():
        return True
    if source.startswith(('rtsp://', 'http://', 'https://')):
        return True
    return os.path.isfile(source) and os.path.splitext(source)[1].lower() in VIDEO_EXTS


def _run_frame(runner, img_bgr, device):
    """Run timed preprocess -> infer -> postprocess on a single BGR frame."""
    t0 = time.perf_counter()
    inp, meta = runner.preprocess(img_bgr)
    _sync(device)
    t1 = time.perf_counter()

    raw_out = runner.infer(inp)
    _sync(device)
    t2 = time.perf_counter()

    boxes, scores, labels = runner.postprocess(raw_out, meta)
    _sync(device)
    t3 = time.perf_counter()

    return (boxes, scores, labels), ((t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0)


def _print_timing_summary(unit_label, pre_times, infer_times, post_times, saved_target=None):
    if not infer_times:
        return
    avg_pre = sum(pre_times) / len(pre_times)
    avg_inf = sum(infer_times) / len(infer_times)
    avg_post = sum(post_times) / len(post_times)
    avg_tot = avg_pre + avg_inf + avg_post
    print("-" * 78, flush=True)
    print(
        f"Avg ({len(infer_times)} {unit_label}) | "
        f"pre={avg_pre:.2f}ms | infer={avg_inf:.2f}ms ({1000.0 / avg_inf:.1f} FPS) | "
        f"post={avg_post:.2f}ms | total={avg_tot:.2f}ms ({1000.0 / avg_tot:.1f} FPS)",
        flush=True,
    )
    if saved_target:
        print(f"Saved result to: {saved_target}", flush=True)


def run_images(runner, image_paths, device, save=False, save_dir='outputs/infer'):
    if save:
        os.makedirs(save_dir, exist_ok=True)
    print(f"{runner.info()} | Images: {len(image_paths)}", flush=True)

    pre_times, infer_times, post_times = [], [], []
    for path in image_paths:
        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"[WARN] Failed to read image: {path}", flush=True)
            continue

        (boxes, scores, labels), (pre_ms, infer_ms, post_ms) = _run_frame(runner, img_bgr, device)
        total_ms = pre_ms + infer_ms + post_ms
        pre_times.append(pre_ms)
        infer_times.append(infer_ms)
        post_times.append(post_ms)

        summary = ", ".join(
            f"{VOC_CLASSES[int(c)]}:{s:.2f}" for c, s in zip(labels, scores)
        ) if len(labels) > 0 else "none"
        print(
            f"{os.path.basename(path)} ({img_bgr.shape[1]}x{img_bgr.shape[0]}) | "
            f"det={len(labels)} [{summary}] | "
            f"pre={pre_ms:.2f}ms, infer={infer_ms:.2f}ms, post={post_ms:.2f}ms, total={total_ms:.2f}ms",
            flush=True,
        )

        if save:
            vis = draw_detections(img_bgr, boxes, scores, labels)
            cv2.imwrite(os.path.join(save_dir, os.path.basename(path)), vis)

    _print_timing_summary("imgs", pre_times, infer_times, post_times, saved_target=save_dir if save else None)


def run_video(runner, source, device, save=False, save_dir='outputs/infer',
              show=False, max_frames=0, log_every=30):
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or np.isnan(src_fps):
        src_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_str = str(total_frames) if total_frames > 0 else "stream"

    writer = None
    out_path = None
    if save:
        os.makedirs(save_dir, exist_ok=True)
        stem = f"cam{source}" if source.isdigit() else os.path.splitext(os.path.basename(source))[0]
        out_path = os.path.join(save_dir, f"{stem}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, src_fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for: {out_path}")

    print(
        f"{runner.info()} | Video: {source} ({width}x{height} @ {src_fps:.1f} FPS, frames={total_str})",
        flush=True,
    )

    pre_times, infer_times, post_times = [], [], []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            (boxes, scores, labels), (pre_ms, infer_ms, post_ms) = _run_frame(runner, frame, device)
            total_ms = pre_ms + infer_ms + post_ms
            pre_times.append(pre_ms)
            infer_times.append(infer_ms)
            post_times.append(post_ms)

            if save or show:
                vis = draw_detections(frame, boxes, scores, labels)
                fps_txt = f"{1000.0 / max(total_ms, 1e-3):.1f} FPS ({total_ms:.1f}ms) | det={len(labels)}"
                cv2.putText(vis, fps_txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, fps_txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
                if writer is not None:
                    writer.write(vis)
                if show:
                    cv2.imshow('PartialDet Video', vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                        break

            if log_every > 0 and (frame_idx % log_every == 0 or (total_frames > 0 and frame_idx == total_frames)):
                avg_tot = (sum(pre_times[-log_every:]) + sum(infer_times[-log_every:]) + sum(post_times[-log_every:])) / min(frame_idx, log_every)
                print(
                    f"Frame [{frame_idx}/{total_str}] | det={len(labels)} | "
                    f"recent avg={avg_tot:.2f}ms ({1000.0 / avg_tot:.1f} FPS)",
                    flush=True,
                )

            if max_frames > 0 and frame_idx >= max_frames:
                break
    except KeyboardInterrupt:
        print("\n[INFO] Video inference interrupted by user.", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    _print_timing_summary("frames", pre_times, infer_times, post_times, saved_target=out_path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='OpenCV Inference for PartialDet (Image / Video, PyTorch / TensorRT)')
    parser.add_argument('--source', type=str, required=True, help='Image, directory, video file, webcam index (0), or stream URL')
    parser.add_argument('--weights', type=str, default='checkpoints/best.pt', help='Checkpoint (.pt) or TRT engine (.engine)')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--conf-thresh', type=float, default=0.25, help='Pre-NMS confidence threshold')
    parser.add_argument('--score-thresh', type=float, default=0.25, help='Post-NMS score threshold')
    parser.add_argument('--iou-thresh', type=float, default=0.45, help='NMS / Soft-NMS linear IoU threshold')
    parser.add_argument('--sigma', type=float, default=0.5, help='Soft-NMS Gaussian sigma')
    parser.add_argument('--nms-method', type=str, default='nms', choices=['nms', 'gaussian', 'linear'])
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--device', type=str, default='', help='cuda or cpu (default: auto)')
    parser.add_argument('--half', action='store_true', help='Use FP16 inference on CUDA (PyTorch backend)')
    parser.add_argument('--no-ema', action='store_true', help='Load raw model weights instead of EMA (PyTorch backend)')
    parser.add_argument('--no-fuse', action='store_true', help='Disable eval Conv+BN fusion (PyTorch backend)')
    parser.add_argument('--warmup', type=int, default=5, help='Warmup forward passes before timing')
    parser.add_argument('--save', action='store_true', help='Save annotated output image(s) or video (.mp4)')
    parser.add_argument('--save-dir', type=str, default='outputs/infer', help='Output directory when --save is set')
    parser.add_argument('--show', action='store_true', help='Display live OpenCV window during video inference (q/ESC to quit)')
    parser.add_argument('--max-frames', type=int, default=0, help='Stop video inference after N frames (0 = all)')
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    runner = create_inferencer(args, device)
    runner.warmup(args.warmup)

    if is_video_source(args.source):
        run_video(
            runner, args.source, device,
            save=args.save, save_dir=args.save_dir,
            show=args.show, max_frames=args.max_frames,
        )
    else:
        image_paths = collect_images(args.source)
        run_images(runner, image_paths, device, save=args.save, save_dir=args.save_dir)


if __name__ == '__main__':
    main()
