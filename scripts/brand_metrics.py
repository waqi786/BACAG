"""Brand, product and layout metrics that the BACAG proposal needs but the repo did not yet have.

Everything here is pure numpy. The functions take arrays or boxes and return floats.
They never read a result file and never return a fixed value, so any number they produce
comes from the inputs that were passed in.
"""

import math

import numpy as np


def palette_histogram(image, bins=8):
    """Normalised joint RGB histogram of an HxWx3 uint8 image."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("palette_histogram expects an HxWx3 image")
    quantised = (arr.astype(np.int64) * bins) // 256
    index = quantised[..., 0] * bins * bins + quantised[..., 1] * bins + quantised[..., 2]
    hist = np.bincount(index.ravel(), minlength=bins ** 3).astype(float)
    total = hist.sum()
    if total == 0:
        raise ValueError("palette_histogram received an empty image")
    return hist / total


def palette_similarity(image_a, image_b, bins=8):
    """Bhattacharyya similarity of two colour histograms, in [0, 1]. Higher means closer palettes."""
    ha = palette_histogram(image_a, bins)
    hb = palette_histogram(image_b, bins)
    return float(np.sum(np.sqrt(ha * hb)))


def cosine_similarity(a, b):
    """Cosine similarity of two feature vectors."""
    va = np.asarray(a, dtype=float).ravel()
    vb = np.asarray(b, dtype=float).ravel()
    if va.shape != vb.shape:
        raise ValueError("cosine_similarity needs vectors of the same length")
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        raise ValueError("cosine_similarity received a zero vector")
    return float(np.dot(va, vb) / denom)


def product_identity_score(product_feature, generated_product_feature):
    """Product identity as cosine similarity between the input product feature and the generated product region feature."""
    return cosine_similarity(product_feature, generated_product_feature)


def brand_consistency_score(generated_feature, reference_features):
    """Mean cosine similarity between one generated feature and each reference feature of the same brand."""
    refs = np.asarray(reference_features, dtype=float)
    if refs.ndim != 2 or refs.shape[0] == 0:
        raise ValueError("reference_features must be a non-empty k x d matrix")
    return float(np.mean([cosine_similarity(generated_feature, r) for r in refs]))


def _validate_box(box, name):
    if len(box) != 4:
        raise ValueError(f"{name} must have four values x, y, w, h")
    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} must have positive width and height")
    return x, y, w, h


def scale_error(pred_box, gt_box):
    """Scale error as the mean absolute log ratio of width and height. Zero means the same size.

    A value of log(2) means the predicted box is twice or half the size of the ground truth.
    """
    _, _, pw, ph = _validate_box(pred_box, "pred_box")
    _, _, gw, gh = _validate_box(gt_box, "gt_box")
    return float((abs(math.log(pw / gw)) + abs(math.log(ph / gh))) / 2.0)


def relative_centre_error(pred_box, gt_box, canvas_w=1.0, canvas_h=1.0):
    """Centre distance divided by the canvas diagonal, so it is comparable across image sizes."""
    px, py, pw, ph = _validate_box(pred_box, "pred_box")
    gx, gy, gw, gh = _validate_box(gt_box, "gt_box")
    dx = (px + pw / 2) - (gx + gw / 2)
    dy = (py + ph / 2) - (gy + gh / 2)
    diagonal = math.hypot(canvas_w, canvas_h)
    return float(math.hypot(dx, dy) / diagonal)


def design_hierarchy_consistency(predicted_areas, expected_order):
    """Fraction of ordered pairs whose predicted area ranking agrees with the expected hierarchy.

    predicted_areas: dict class name to predicted box area.
    expected_order: list of class names, most dominant first. Only classes present in both are compared.
    """
    present = [c for c in expected_order if c in predicted_areas]
    if len(present) < 2:
        return None
    agree = 0
    total = 0
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            total += 1
            if predicted_areas[present[i]] >= predicted_areas[present[j]]:
                agree += 1
    return agree / total


def text_fidelity_gap(baseline_cer, candidate_cer):
    """Absolute CER reduction of the candidate relative to the baseline. Positive means the candidate is better."""
    return float(baseline_cer - candidate_cer)
