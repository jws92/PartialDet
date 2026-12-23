import json
import math
import multiprocessing as mp
import os
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

VOC_CLASSES = (
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor',
)
CLASS_TO_IDX = {name: i for i, name in enumerate(VOC_CLASSES)}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
NORM_SCALE = (1.0 / 255.0) / IMAGENET_STD
NORM_SHIFT = IMAGENET_MEAN / IMAGENET_STD
_LUT_X = np.arange(0, 256, dtype=np.int16)


def worker_init_fn(_worker_id):
    """Disable OpenCV/PyTorch intra-op thread pools inside DataLoader workers to avoid oversubscription."""
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)


def normalize_batch(imgs, norm_scale=None, norm_shift=None):
    """Convert uint8 RGB (B, H, W, 3) or (B, 3, H, W) batch to ImageNet-normalized float32 NCHW."""
    if imgs.dtype == torch.uint8:
        if imgs.ndim == 4 and imgs.shape[-1] == 3:
            imgs = imgs.permute(0, 3, 1, 2)
        imgs = imgs.float()
        scale = NORM_SCALE.to(imgs.device, non_blocking=True) if norm_scale is None else norm_scale
        shift = NORM_SHIFT.to(imgs.device, non_blocking=True) if norm_shift is None else norm_shift
        imgs.mul_(scale).sub_(shift)
    return imgs


def _augment_hsv(img_bgr, hgain=0.015, sgain=0.7, vgain=0.4):
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lut_h = ((_LUT_X * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(_LUT_X * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(_LUT_X * r[2], 0, 255).astype(np.uint8)
    lut = np.stack((lut_h, lut_s, lut_v), axis=1).reshape(1, 256, 3)
    return cv2.cvtColor(cv2.LUT(hsv, lut), cv2.COLOR_HSV2RGB)


def _filter_boxes(orig_boxes, new_boxes, min_wh=2.0, min_area_ratio=0.1, max_ar=100.0):
    w1 = orig_boxes[:, 2] - orig_boxes[:, 0]
    h1 = orig_boxes[:, 3] - orig_boxes[:, 1]
    w2 = new_boxes[:, 2] - new_boxes[:, 0]
    h2 = new_boxes[:, 3] - new_boxes[:, 1]
    area_ratio = (w2 * h2) / (w1 * h1 + 1e-16)
    ar = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
    return (w2 >= min_wh) & (h2 >= min_wh) & (area_ratio > min_area_ratio) & (ar < max_ar)


def _random_erasing(img, p=0.4, sl=0.02, sh=0.33, r1=0.3, value=114):
    if p <= 0.0 or random.random() >= p:
        return img
    h, w = img.shape[:2]
    area = h * w
    log_r = math.log(1.0 / r1)
    for _ in range(10):
        target_area = random.uniform(sl, sh) * area
        aspect = math.exp(random.uniform(-log_r, log_r))
        eh = int(round(math.sqrt(target_area * aspect)))
        ew = int(round(math.sqrt(target_area / aspect)))
        if 0 < eh < h and 0 < ew < w:
            y0 = random.randint(0, h - eh)
            x0 = random.randint(0, w - ew)
            img[y0:y0 + eh, x0:x0 + ew] = value
            break
    return img


def _random_affine(img, boxes, labels, scale_range=(0.5, 1.5), translate=0.1):
    h, w = img.shape[:2]
    s = random.uniform(scale_range[0], scale_range[1])
    tx = random.uniform(-translate, translate) * w + (1.0 - s) * w * 0.5
    ty = random.uniform(-translate, translate) * h + (1.0 - s) * h * 0.5

    mat = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
    img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))

    if boxes.shape[0] > 0:
        scaled = boxes.copy()
        scaled[:, [0, 2]] = scaled[:, [0, 2]] * s + tx
        scaled[:, [1, 3]] = scaled[:, [1, 3]] * s + ty
        clipped = scaled.copy()
        clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, w)
        clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, h)
        valid = _filter_boxes(scaled, clipped)
        boxes, labels = clipped[valid], labels[valid]
    return img, boxes, labels


class VOCDataset(Dataset):
    def __init__(self, root, year=None, image_set=None, img_size=640, train=True,
                 mosaic_prob=0.5, mixup_prob=0.0, erasing_prob=0.4, return_uint8=True, splits=None,
                 hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                 scale_range=(0.5, 1.5), translate=0.1, fliplr=0.5):
        if splits is None:
            if year is None or image_set is None:
                raise ValueError("Provide either (year, image_set) or splits=[(year, image_set), ...].")
            splits = [(year, image_set)]

        self._img_size = mp.Value('i', int(img_size), lock=False)
        self.train = train
        self._mosaic_prob = mp.Value('d', float(mosaic_prob if train else 0.0), lock=False)
        self._mixup_prob = mp.Value('d', float(mixup_prob if train else 0.0), lock=False)
        self.erasing_prob = erasing_prob if train else 0.0
        self.hsv_h = float(hsv_h)
        self.hsv_s = float(hsv_s)
        self.hsv_v = float(hsv_v)
        self.scale_range = tuple(float(x) for x in scale_range)
        self.translate = float(translate)
        self.fliplr = float(fliplr)
        self.return_uint8 = return_uint8

        # Pre-parse all XML annotations once in memory to avoid per-step disk I/O & XML parsing
        self.ids = []
        self.img_paths = []
        self.boxes_cache = []
        self.labels_cache = []
        empty_boxes = np.empty((0, 4), dtype=np.float32)
        empty_labels = np.empty((0,), dtype=np.int64)

        for yr, iset in splits:
            voc_dir = os.path.join(root, 'VOCdevkit', f'VOC{yr}')
            split_file = os.path.join(voc_dir, 'ImageSets', 'Main', f'{iset}.txt')
            with open(split_file, 'r', encoding='utf-8') as f:
                split_ids = [line.strip() for line in f if line.strip()]
            img_dir = os.path.join(voc_dir, 'JPEGImages')
            ann_dir = os.path.join(voc_dir, 'Annotations')

            for img_id in split_ids:
                self.ids.append(f'{yr}_{img_id}')
                self.img_paths.append(os.path.join(img_dir, f'{img_id}.jpg'))
                xml_path = os.path.join(ann_dir, f'{img_id}.xml')
                root_node = ET.parse(xml_path).getroot()
                boxes, labels = [], []
                for obj in root_node.findall('object'):
                    diff = obj.find('difficult')
                    if diff is not None and diff.text == '1':
                        continue
                    name = obj.find('name').text
                    if name not in CLASS_TO_IDX:
                        continue
                    bb = obj.find('bndbox')
                    x1 = float(bb.find('xmin').text) - 1.0
                    y1 = float(bb.find('ymin').text) - 1.0
                    x2 = float(bb.find('xmax').text) - 1.0
                    y2 = float(bb.find('ymax').text) - 1.0
                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(CLASS_TO_IDX[name])
                if boxes:
                    self.boxes_cache.append(np.asarray(boxes, dtype=np.float32))
                    self.labels_cache.append(np.asarray(labels, dtype=np.int64))
                else:
                    self.boxes_cache.append(empty_boxes)
                    self.labels_cache.append(empty_labels)

    @property
    def img_size(self):
        return self._img_size.value

    @img_size.setter
    def img_size(self, value):
        self._img_size.value = int(value)

    @property
    def mosaic_prob(self):
        return self._mosaic_prob.value

    @mosaic_prob.setter
    def mosaic_prob(self, value):
        self._mosaic_prob.value = float(value)

    @property
    def mixup_prob(self):
        return self._mixup_prob.value

    @mixup_prob.setter
    def mixup_prob(self, value):
        self._mixup_prob.value = float(value)

    def __len__(self):
        return len(self.ids)

    def _load_sample(self, idx):
        img_path = self.img_paths[idx]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        boxes = self.boxes_cache[idx]
        labels = self.labels_cache[idx]
        if boxes.shape[0] > 0:
            return img, boxes.copy(), labels.copy()
        return img, boxes, labels

    def _letterbox(self, img, boxes):
        h, w = img.shape[:2]
        scale = min(self.img_size / w, self.img_size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_w, pad_h = self.img_size - nw, self.img_size - nh
        left, top = pad_w // 2, pad_h // 2
        right, bottom = pad_w - left, pad_h - top

        if (w, h) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        if boxes.shape[0] > 0:
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * scale + left, 0.0, self.img_size)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * scale + top, 0.0, self.img_size)
        return img, boxes

    def _load_mosaic(self, idx, scale_range=(0.5, 1.5), translate=0.1):
        """Fused 2s x 2s 4-image Mosaic + center-crop scale/translate affine directly onto s x s."""
        s = self.img_size
        canvas_s = s * 2
        xc = random.randint(s // 2, s + s // 2)
        yc = random.randint(s // 2, s + s // 2)
        a_s = random.uniform(scale_range[0], scale_range[1])
        a_tx = (0.5 + random.uniform(-translate, translate)) * s - a_s * s
        a_ty = (0.5 + random.uniform(-translate, translate)) * s - a_s * s

        indices = [idx] + [random.randint(0, len(self.ids) - 1) for _ in range(3)]
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        all_boxes, all_labels = [], []

        for i, index in enumerate(indices):
            img, boxes, labels = self._load_sample(index)
            h, w = img.shape[:2]
            tile_s = min(s / w, s / h)
            nw, nh = int(round(w * tile_s)), int(round(h * tile_s))

            if i == 0:  # top-left
                x1a, y1a, x2a, y2a = max(xc - nw, 0), max(yc - nh, 0), xc, yc
                x1b, y1b = nw - (x2a - x1a), nh - (y2a - y1a)
            elif i == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, max(yc - nh, 0), min(xc + nw, canvas_s), yc
                x1b, y1b = 0, nh - (y2a - y1a)
            elif i == 2:  # bottom-left
                x1a, y1a, x2a, y2a = max(xc - nw, 0), yc, xc, min(yc + nh, canvas_s)
                x1b, y1b = nw - (x2a - x1a), 0
            else:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + nw, canvas_s), min(yc + nh, canvas_s)
                x1b, y1b = 0, 0

            dx1 = max(0, int(round(a_s * x1a + a_tx)))
            dy1 = max(0, int(round(a_s * y1a + a_ty)))
            dx2 = min(s, int(round(a_s * x2a + a_tx)))
            dy2 = min(s, int(round(a_s * y2a + a_ty)))
            tw, th = dx2 - dx1, dy2 - dy1
            if tw <= 0 or th <= 0:
                continue

            eff_sx = (nw / w) * a_s
            eff_sy = (nh / h) * a_s
            ox = a_s * (x1a - x1b) + a_tx
            oy = a_s * (y1a - y1b) + a_ty

            sx1 = max(0, min(w - 1, int(math.floor((dx1 - ox) / eff_sx))))
            sy1 = max(0, min(h - 1, int(math.floor((dy1 - oy) / eff_sy))))
            sx2 = max(sx1 + 1, min(w, int(math.ceil((dx2 - ox) / eff_sx))))
            sy2 = max(sy1 + 1, min(h, int(math.ceil((dy2 - oy) / eff_sy))))
            patch = img[sy1:sy2, sx1:sx2]
            if patch.shape[1] != tw or patch.shape[0] != th:
                patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_LINEAR)
            canvas[dy1:dy2, dx1:dx2] = patch

            if boxes.shape[0] > 0:
                scaled = boxes.copy()
                scaled[:, [0, 2]] = scaled[:, [0, 2]] * eff_sx + ox
                scaled[:, [1, 3]] = scaled[:, [1, 3]] * eff_sy + oy
                clipped = scaled.copy()
                clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], dx1, dx2)
                clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], dy1, dy2)
                valid = _filter_boxes(scaled, clipped)
                if valid.any():
                    all_boxes.append(clipped[valid])
                    all_labels.append(labels[valid])

        if all_boxes:
            return canvas, np.concatenate(all_boxes, axis=0), np.concatenate(all_labels, axis=0)
        return canvas, np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int64)

    def _load_aug_base(self, idx):
        if random.random() < self.mosaic_prob:
            return self._load_mosaic(idx, scale_range=self.scale_range, translate=self.translate)
        img, boxes, labels = self._load_sample(idx)
        img, boxes = self._letterbox(img, boxes)
        return _random_affine(img, boxes, labels, scale_range=self.scale_range, translate=self.translate)

    def __getitem__(self, idx):
        if self.train:
            img, boxes, labels = self._load_aug_base(idx)
            if self.mixup_prob > 0.0 and random.random() < self.mixup_prob:
                img2, boxes2, labels2 = self._load_aug_base(random.randint(0, len(self.ids) - 1))
                r = float(np.random.beta(32.0, 32.0))
                img = cv2.addWeighted(img, r, img2, 1.0 - r, 0.0)
                if boxes2.shape[0] > 0:
                    boxes = np.concatenate([boxes, boxes2], axis=0) if boxes.shape[0] > 0 else boxes2
                    labels = np.concatenate([labels, labels2], axis=0) if labels.shape[0] > 0 else labels2

            img = _augment_hsv(img, hgain=self.hsv_h, sgain=self.hsv_s, vgain=self.hsv_v)
            if self.fliplr > 0.0 and random.random() < self.fliplr:
                img = cv2.flip(img, 1)
                if boxes.shape[0] > 0:
                    x1 = self.img_size - boxes[:, 2]
                    x2 = self.img_size - boxes[:, 0]
                    boxes[:, 0], boxes[:, 2] = x1, x2
            img = _random_erasing(img, p=self.erasing_prob)
        else:
            img, boxes, labels = self._load_sample(idx)
            img, boxes = self._letterbox(img, boxes)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.return_uint8:
            img_t = torch.from_numpy(img)
        else:
            img_t = torch.from_numpy(img).permute(2, 0, 1).contiguous().float()
            img_t.mul_(NORM_SCALE).sub_(NORM_SHIFT)

        return img_t, {
            'boxes': torch.from_numpy(boxes),
            'labels': torch.from_numpy(labels),
        }


class COCODataset(VOCDataset):
    """MS COCO dataset reusing VOCDataset's Mosaic/Affine/HSV/Letterbox augmentation pipeline."""

    def __init__(self, data_dir='data/coco', split='train2017', img_size=640,
                 train=True, mosaic_prob=1.0, mixup_prob=0.0, erasing_prob=0.4, return_uint8=True,
                 hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                 scale_range=(0.5, 1.5), translate=0.1, fliplr=0.5):
        self._img_size = mp.Value('i', int(img_size), lock=False)
        self.train = train
        self._mosaic_prob = mp.Value('d', float(mosaic_prob if train else 0.0), lock=False)
        self._mixup_prob = mp.Value('d', float(mixup_prob if train else 0.0), lock=False)
        self.erasing_prob = erasing_prob if train else 0.0
        self.hsv_h = float(hsv_h)
        self.hsv_s = float(hsv_s)
        self.hsv_v = float(hsv_v)
        self.scale_range = tuple(float(x) for x in scale_range)
        self.translate = float(translate)
        self.fliplr = float(fliplr)
        self.return_uint8 = return_uint8

        img_dir = os.path.join(data_dir, split)
        ann_path = os.path.join(data_dir, 'annotations', f'instances_{split}.json')
        self.ann_path = ann_path
        with open(ann_path, 'r', encoding='utf-8') as f:
            coco = json.load(f)

        cats = sorted(coco['categories'], key=lambda c: c['id'])
        self.class_names = tuple(c['name'] for c in cats)
        self.cat_ids = tuple(int(c['id']) for c in cats)
        cat_to_idx = {c['id']: i for i, c in enumerate(cats)}

        ann_by_img = {}
        for ann in coco['annotations']:
            if ann.get('iscrowd', 0):
                continue
            cid = cat_to_idx.get(ann['category_id'])
            if cid is None:
                continue
            x, y, w, h = ann['bbox']
            if w > 0.0 and h > 0.0:
                ann_by_img.setdefault(ann['image_id'], []).append((x, y, x + w, y + h, cid))

        self.ids, self.img_paths, self.boxes_cache, self.labels_cache = [], [], [], []
        self.img_ids, self.img_wh = [], []
        empty_boxes = np.empty((0, 4), dtype=np.float32)
        empty_labels = np.empty((0,), dtype=np.int64)

        for img_info in coco['images']:
            img_id = img_info['id']
            anns = ann_by_img.get(img_id, [])
            # Skip unannotated images during training; keep all images for validation
            if train and not anns:
                continue
            w_img, h_img = float(img_info['width']), float(img_info['height'])
            self.ids.append(str(img_id))
            self.img_ids.append(int(img_id))
            self.img_wh.append((w_img, h_img))
            self.img_paths.append(os.path.join(img_dir, img_info['file_name']))
            if anns:
                boxes = np.array([[max(0.0, x1), max(0.0, y1), min(w_img, x2), min(h_img, y2)] for x1, y1, x2, y2, _ in anns], dtype=np.float32)
                labels = np.array([cid for *_, cid in anns], dtype=np.int64)
                valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                self.boxes_cache.append(boxes[valid] if valid.any() else empty_boxes)
                self.labels_cache.append(labels[valid] if valid.any() else empty_labels)
            else:
                self.boxes_cache.append(empty_boxes)
                self.labels_cache.append(empty_labels)


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets
