"""Dependency-light, testable metrics for BACAG generated creatives."""
from __future__ import annotations
import unicodedata


def normalize_text(text: str, *, casefold: bool = False) -> str:
    value = " ".join(unicodedata.normalize("NFC", str(text)).split())
    return value.casefold() if casefold else value


def levenshtein(a, b):
    """Levenshtein distance over arbitrary sequences, O(min(n,m)) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def text_metrics(reference: str, hypothesis: str) -> dict:
    """Strict normalized exact match, CER, and whitespace-token WER."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    char_den = max(1, len(ref))
    ref_words, hyp_words = ref.split(), hyp.split()
    word_den = max(1, len(ref_words))
    return {
        "exact_match": float(ref == hyp),
        "cer": levenshtein(ref, hyp) / char_den,
        "wer": levenshtein(ref_words, hyp_words) / word_den,
        "reference_chars": len(ref),
        "reference_words": len(ref_words),
    }


def retrieval_metrics(ranked_ids, relevant_ids, ks=(1, 5, 10)) -> dict:
    """Recall@k, reciprocal rank, and AP for one query."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must not be empty")
    ranked = list(ranked_ids)
    if len(ranked) != len(set(ranked)):
        raise ValueError("ranked_ids must not contain duplicates")
    hits = [i for i, item in enumerate(ranked, 1) if item in relevant]
    first_rank = hits[0] if hits else None
    ap = sum(sum(1 for prior in ranked[:rank] if prior in relevant) / rank
             for rank in hits) / len(relevant)
    result = {"reciprocal_rank": 1.0 / first_rank if first_rank else 0.0,
              "average_precision": ap, "relevant_count": len(relevant),
              "gallery_size": len(ranked)}
    for k in ks:
        if k < 1:
            raise ValueError("k values must be positive")
        result[f"recall_at_{k}"] = len(set(ranked[:k]) & relevant) / len(relevant)
    return result


def _validate_box(box):
    if box is None or len(box) != 4:
        raise ValueError("box must contain four normalized xyxy values")
    x1, y1, x2, y2 = map(float, box)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"invalid normalized xyxy box: {box}")
    return x1, y1, x2, y2


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = _validate_box(a)
    bx1, by1, bx2, by2 = _validate_box(b)
    ix1, iy1, ix2, iy2 = max(ax1,bx1), max(ay1,by1), min(ax2,bx2), min(ay2,by2)
    inter = max(0.0,ix2-ix1) * max(0.0,iy2-iy1)
    area_a=(ax2-ax1)*(ay2-ay1); area_b=(bx2-bx1)*(by2-by1)
    union=area_a+area_b-inter
    return inter/union if union else 0.0


def generalized_box_iou(a, b):
    ax1, ay1, ax2, ay2 = _validate_box(a)
    bx1, by1, bx2, by2 = _validate_box(b)
    iou=box_iou(a,b)
    cx1,cy1,cx2,cy2=min(ax1,bx1),min(ay1,by1),max(ax2,bx2),max(ay2,by2)
    enclosing=(cx2-cx1)*(cy2-cy1)
    ix1,iy1,ix2,iy2=max(ax1,bx1),max(ay1,by1),min(ax2,bx2),min(ay2,by2)
    inter=max(0.0,ix2-ix1)*max(0.0,iy2-iy1)
    union=(ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return iou-(enclosing-union)/enclosing if enclosing else iou


def normalized_center_error(a, b):
    ax1,ay1,ax2,ay2=_validate_box(a); bx1,by1,bx2,by2=_validate_box(b)
    ac=((ax1+ax2)/2,(ay1+ay2)/2); bc=((bx1+bx2)/2,(by1+by2)/2)
    return ((ac[0]-bc[0])**2+(ac[1]-bc[1])**2)**0.5


def overlap_area_fraction(a, b):
    """Intersection divided by the smaller region area; 0 means disjoint."""
    ax1,ay1,ax2,ay2=_validate_box(a); bx1,by1,bx2,by2=_validate_box(b)
    inter=max(0.0,min(ax2,bx2)-max(ax1,bx1))*max(0.0,min(ay2,by2)-max(ay1,by1))
    smaller=min((ax2-ax1)*(ay2-ay1),(bx2-bx1)*(by2-by1))
    return inter/smaller if smaller else 0.0


def layout_constraint_violations(regions, *, safe_margin=0.03, max_overlap=0.05,
                                 protected_pairs=(("product","headline"),("product","body_copy"),
                                                  ("product","price"),("product","call_to_action"))):
    """Return explicit safe-margin and protected-region overlap violations."""
    if not 0 <= safe_margin < 0.5 or not 0 <= max_overlap <= 1:
        raise ValueError("invalid margin or overlap threshold")
    boxes={name:_validate_box(box) for name,box in regions.items() if box is not None}
    violations=[]
    for name,(x1,y1,x2,y2) in boxes.items():
        if min(x1,y1,1-x2,1-y2) < safe_margin:
            violations.append({"type":"safe_margin","region":name})
    for left,right in protected_pairs:
        if left in boxes and right in boxes:
            frac=overlap_area_fraction(boxes[left],boxes[right])
            if frac > max_overlap:
                violations.append({"type":"protected_overlap","regions":[left,right],
                                   "overlap_fraction":frac})
    return violations
