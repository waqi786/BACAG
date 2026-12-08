def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def intersection_fraction(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    area = max(1e-9, (ax1 - ax0) * (ay1 - ay0))
    return iw * ih / area


TEXT_CLASSES = ("headline", "body_copy", "price", "call_to_action")


def xywh_to_xyxy(box):
    x, y, w, h = box
    return (x, y, x + w, y + h)


def layout_violations(boxes, canvas):
    violations = []
    product = xywh_to_xyxy(boxes["product"]) if "product" in boxes else None
    for name, box in boxes.items():
        if name == "background":
            continue
        x0, y0, x1, y1 = xywh_to_xyxy(box)
        if box[2] <= 0 or box[3] <= 0:
            violations.append(f"{name} degenerate")
        elif x0 < 0 or y0 < 0 or x1 > canvas or y1 > canvas:
            violations.append(f"{name} outside canvas")
    if product:
        for name in TEXT_CLASSES:
            if name in boxes and intersection_fraction(xywh_to_xyxy(boxes[name]), product) > 0.05:
                violations.append(f"{name} overlaps product")
    return violations
