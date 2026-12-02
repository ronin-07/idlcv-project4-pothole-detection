"""Vectorized bounding box geometry shared by all project stages."""
import numpy as np


def as_boxes(boxes):
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def box_iou(boxes1, boxes2):
    """Pairwise intersection over union: output shape (N, M)."""
    a, b = as_boxes(boxes1), as_boxes(boxes2)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(hi - lo, 0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.prod(np.maximum(a[:, 2:] - a[:, :2], 0), axis=1)
    area_b = np.prod(np.maximum(b[:, 2:] - b[:, :2], 0), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def assign_labels(proposals, ground_truth, positive=0.5, negative=0.3):
    if not 0 <= negative <= positive <= 1:
        raise ValueError('Invalid labeling thresholds')
    boxes, gt = as_boxes(proposals), as_boxes(ground_truth)
    best = box_iou(boxes, gt).max(axis=1) if len(gt) else np.zeros(len(boxes), np.float32)
    labels = np.full(len(boxes), -1, dtype=np.int8)
    labels[best < negative] = 0
    labels[best >= positive] = 1
    return labels, best
