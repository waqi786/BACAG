"""Generate fictional advertising images with exact layout ground truth.

Every brand, product, logo, colour, headline and layout is invented by this script. No external image is used,
so the output carries no third-party copyright or trademark. Each layout box is recorded at the moment it is
drawn, so the ground truth is exact by construction. It is not a human annotation and is labelled that way.

Use it for: pipeline and gate tests, planner training with exact boxes, controlled ablations (brand references,
product references, layout), and as a rights-free stand-in while real brand data is cleared.
It does not establish real-world generalisation on its own.

Outputs
  OUT/images/<brand>/<product>_<k>.png
  OUT/annotations.jsonl   one record per image, boxes as [x, y, w, h] in pixels and class names
  OUT/manifest.jsonl      validator-compatible manifest (rights approved for own generated work)
"""

import argparse
import colorsys
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

CLASSES = ("product", "logo", "headline", "body_copy", "call_to_action", "price", "background")
SIZE = 1024
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_FALLBACK_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu"]


def load_font(path, size):
    candidates = [path] + [str(Path(d) / Path(path).name) for d in FONT_FALLBACK_DIRS]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()
HEADLINES = [
    "Brighter every day", "Made for you", "Taste the change", "Feel the difference",
    "Bold by nature", "Born to move", "Fresh start, fresh you", "Simply better",
    "Stay ahead", "Pure energy", "Made to last", "Next level comfort",
]
BODIES = [
    "Crafted with care for everyday use.", "Designed for people on the move.",
    "Made with natural ingredients and honest quality.", "Built to perform, made to share.",
]
CTAS = ["Shop now", "Learn more", "Try today", "Get yours", "Order online"]
PRICES = ["From 999", "Only 1,499", "Save 30%", "2 for 1"]
SYLLABLES = ["Vo", "Kra", "Mi", "Lun", "Zal", "Tor", "Bel", "Nex", "Qua", "Dor", "Fen", "Ryo", "Sun", "Kel", "Ava", "Pri"]


def brand_palette(rng):
    base_hue = rng.random()
    colours = []
    for offset, sat, val in [(0.0, 0.8, 0.9), (0.33, 0.7, 0.85), (0.5, 0.15, 0.97)]:
        r, g, b = colorsys.hsv_to_rgb((base_hue + offset) % 1.0, sat, val)
        colours.append((int(r * 255), int(g * 255), int(b * 255)))
    return colours


def brand_name(rng):
    return "".join(rng.choice(SYLLABLES) for _ in range(2))


def text_fit(draw, text, font_path, max_w, max_h, fill):
    size = 120
    while size > 12:
        font = load_font(font_path, size)
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= max_w and bbox[3] - bbox[1] <= max_h:
            return font, bbox, fill
        size -= 4
    font = load_font(font_path, 12)
    return font, draw.textbbox((0, 0), text, font=font), fill


def draw_background(canvas, rng, palette):
    top, bottom = palette[2], palette[0]
    grad = Image.new("RGB", (SIZE, SIZE))
    gd = ImageDraw.Draw(grad)
    for y in range(SIZE):
        t = y / (SIZE - 1)
        colour = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        gd.line([(0, y), (SIZE, y)], fill=colour)
    canvas.paste(grad, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    for _ in range(rng.randint(3, 6)):
        x0, y0 = rng.randint(-200, SIZE), rng.randint(-200, SIZE)
        r = rng.randint(120, 380)
        c = palette[rng.randint(0, 1)] + (rng.randint(40, 90),)
        d.ellipse([x0, y0, x0 + r, y0 + r], fill=c)
    canvas.paste(canvas.filter(ImageFilter.GaussianBlur(2)), (0, 0))


def draw_product(rng, palette, brand, product_name):
    w, h = rng.randint(300, 380), rng.randint(440, 560)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    body = palette[rng.randint(0, 1)] + (255,)
    d.rounded_rectangle([0, int(h * 0.12), w, h], radius=40, fill=body, outline=(20, 20, 20, 255), width=5)
    d.rounded_rectangle([int(w * 0.3), 0, int(w * 0.7), int(h * 0.14)], radius=12, fill=(40, 40, 40, 255))
    label_font = load_font(FONT_BOLD, 46)
    d.text((w // 2, int(h * 0.5)), brand, font=label_font, fill=(255, 255, 255, 255), anchor="mm")
    d.text((w // 2, int(h * 0.62)), product_name, font=load_font(FONT_REG, 30), fill=(255, 255, 255, 255), anchor="mm")
    return img


def layouts(rng):
    """Five templates. Each returns normalised anchor boxes (x, y, w, h) for the canvas."""
    t = rng.randint(0, 4)
    if t == 0:
        return {"headline": (0.08, 0.07, 0.84, 0.18), "product": (0.30, 0.30, 0.40, 0.45),
                "logo": (0.06, 0.82, 0.16, 0.10), "call_to_action": (0.62, 0.84, 0.30, 0.08),
                "body_copy": (0.08, 0.27, 0.22, 0.14), "price": (0.70, 0.30, 0.22, 0.09)}
    if t == 1:
        return {"headline": (0.10, 0.62, 0.80, 0.14), "product": (0.34, 0.12, 0.32, 0.46),
                "logo": (0.08, 0.06, 0.16, 0.10), "call_to_action": (0.10, 0.86, 0.28, 0.08),
                "body_copy": (0.10, 0.78, 0.60, 0.06), "price": (0.66, 0.12, 0.26, 0.09)}
    if t == 2:
        return {"headline": (0.06, 0.10, 0.50, 0.22), "product": (0.56, 0.36, 0.36, 0.48),
                "logo": (0.06, 0.84, 0.18, 0.10), "call_to_action": (0.06, 0.66, 0.28, 0.08),
                "body_copy": (0.06, 0.36, 0.42, 0.14), "price": (0.06, 0.52, 0.28, 0.08)}
    if t == 3:
        return {"headline": (0.10, 0.08, 0.80, 0.12), "product": (0.25, 0.26, 0.50, 0.52),
                "logo": (0.40, 0.84, 0.20, 0.08), "call_to_action": (0.36, 0.92, 0.28, 0.05),
                "body_copy": (0.10, 0.22, 0.20, 0.20), "price": (0.72, 0.70, 0.20, 0.09)}
    return {"headline": (0.08, 0.80, 0.84, 0.10), "product": (0.32, 0.18, 0.36, 0.52),
            "logo": (0.84, 0.06, 0.12, 0.08), "call_to_action": (0.08, 0.10, 0.26, 0.07),
            "body_copy": (0.08, 0.20, 0.22, 0.12), "price": (0.70, 0.74, 0.24, 0.08)}


def jitter(box, rng, amount=0.02):
    x, y, w, h = box
    return (x + rng.uniform(-amount, amount), y + rng.uniform(-amount, amount), w, h)


def to_px(box):
    x, y, w, h = box
    return [round(x * SIZE), round(y * SIZE), round(w * SIZE), round(h * SIZE)]


def clear_of(box, prod, margin=12):
    x, y, w, h = box
    px, py, pw, ph = prod
    if x + w <= px or px + pw <= x or y + h <= py or py + ph <= y:
        return box
    for nx in (px - w - margin, px + pw + margin):
        if nx >= 0 and nx + w <= SIZE:
            return [nx, y, w, h]
    return None


def fit_photo(photo, px):
    img = photo.convert("RGBA")
    img.thumbnail((px[2], px[3]))
    out = Image.new("RGBA", (px[2], px[3]), (0, 0, 0, 0))
    out.paste(img, ((px[2] - img.width) // 2, (px[3] - img.height) // 2))
    return out


def render(rng, brand, palette, product_name, product_photo=None, clear_overlap=False):
    canvas = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
    draw_background(canvas, rng, palette)
    d = ImageDraw.Draw(canvas)
    anchors = {k: jitter(v, rng) for k, v in layouts(rng).items()}
    boxes = {"background": [0, 0, SIZE, SIZE]}
    texts = {}

    px = to_px(anchors["product"])
    if product_photo is not None:
        prod = fit_photo(product_photo, px)
    else:
        prod = draw_product(rng, palette, brand, product_name).resize((px[2], px[3]))
    canvas.paste(prod, (px[0], px[1]), prod)
    boxes["product"] = px

    def place(cls):
        q = to_px(anchors[cls])
        if clear_overlap:
            moved = clear_of(q, boxes["product"])
            if moved is None:
                raise ValueError(f"cannot clear {cls} from product")
            q = moved
        return q

    px = to_px(anchors["logo"])
    d.ellipse([px[0], px[1], px[0] + px[2], px[1] + px[3]], fill=palette[1], outline=(20, 20, 20), width=4)
    logo_text = brand[:2].upper()
    font, bbox, _ = text_fit(d, logo_text, FONT_BOLD, px[2] * 0.6, px[3] * 0.6, (255, 255, 255))
    d.text((px[0] + px[2] / 2, px[1] + px[3] / 2), logo_text, font=font, fill=(255, 255, 255), anchor="mm")
    boxes["logo"] = px
    texts["logo"] = logo_text

    for cls, text, colour, font_path in [
        ("headline", rng.choice(HEADLINES), (20, 20, 20), FONT_BOLD),
        ("body_copy", rng.choice(BODIES), (30, 30, 30), FONT_REG),
    ]:
        px = place(cls)
        font, bbox, _ = text_fit(d, text, font_path, px[2], px[3], colour)
        d.text((px[0], px[1]), text, font=font, fill=colour)
        boxes[cls] = px
        texts[cls] = text

    px = place("price")
    d.rounded_rectangle([px[0], px[1], px[0] + px[2], px[1] + px[3]], radius=px[3] // 2, fill=(255, 255, 255), outline=palette[0], width=4)
    price_text = rng.choice(PRICES)
    font, bbox, _ = text_fit(d, price_text, FONT_BOLD, px[2] * 0.85, px[3] * 0.7, palette[0])
    d.text((px[0] + px[2] / 2, px[1] + px[3] / 2), price_text, font=font, fill=palette[0], anchor="mm")
    boxes["price"] = px
    texts["price"] = price_text

    px = place("call_to_action")
    d.rounded_rectangle([px[0], px[1], px[0] + px[2], px[1] + px[3]], radius=px[3] // 2, fill=palette[0])
    cta_text = rng.choice(CTAS)
    font, bbox, _ = text_fit(d, cta_text, FONT_BOLD, px[2] * 0.85, px[3] * 0.7, (255, 255, 255))
    d.text((px[0] + px[2] / 2, px[1] + px[3] / 2), cta_text, font=font, fill=(255, 255, 255), anchor="mm")
    boxes["call_to_action"] = px
    texts["call_to_action"] = cta_text
    return canvas, boxes, texts


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_product_photos(product_dir):
    if product_dir is None:
        return []
    files = sorted(p for p in Path(product_dir).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    photos = []
    for f in files:
        try:
            with Image.open(f) as im:
                im.load()
                if min(im.size) >= 200:
                    photos.append((f, im.copy()))
        except Exception:
            continue
    return photos


def generate(out, brands, products_per_brand, ads_per_product, seed, product_dir=None, clear_overlap=False):
    rng = random.Random(seed)
    photos = load_product_photos(product_dir)
    images_dir = out / "images"
    annotations, manifest = [], []
    names = set()
    for b in range(1, brands + 1):
        name = brand_name(rng)
        while name in names:
            name = brand_name(rng)
        names.add(name)
        brand_id = f"SynBrand{b:02d}"
        palette = brand_palette(rng)
        for p in range(1, products_per_brand + 1):
            product_name = f"{name} {rng.choice(['Pro', 'Max', 'Lite', 'Plus', 'One'])}"
            product_id = f"{brand_id}_P{p}"
            photo_path, photo = (None, None)
            if photos:
                photo_path, photo = photos[rng.randrange(len(photos))]
            for k in range(1, ads_per_product + 1):
                for attempt in range(50):
                    try:
                        canvas, boxes, texts = render(rng, name, palette, product_name, photo, clear_overlap)
                        break
                    except ValueError:
                        continue
                else:
                    raise RuntimeError(f"no valid layout after 50 attempts for {product_id}_{k:02d}")
                rel = Path("images") / brand_id / f"{product_id}_{k:02d}.png"
                path = out / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(path)
                sample_id = f"{product_id}_{k:02d}"
                annotations.append({"sample_id": sample_id, "image_path": str(rel), "brand_id": brand_id,
                                    "product_id": product_id, "boxes_px": boxes, "texts": texts, "classes": sorted(boxes),
                                    "annotator_id": "generator_ground_truth",
                                    "product_source": str(photo_path) if photo_path else "procedural"})
                manifest.append({"sample_id": sample_id,
                                 "source_dataset": "synthetic procedural advertisements (generated by the authors)",
                                 "image_path": str(rel), "image_sha256": sha256(path),
                                 "width": SIZE, "height": SIZE, "brand_id": brand_id, "product_id": product_id,
                                 "split_group": product_id, "rights_review_status": "approved", "license_status": "fictional_generated",
                                 "annotation_status": "generator_ground_truth"})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "annotations.jsonl").open("w", encoding="utf-8") as f:
        for r in annotations:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(manifest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--brands", type=int, default=10)
    p.add_argument("--products-per-brand", type=int, default=2)
    p.add_argument("--ads-per-product", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--product-dir", type=Path, default=None, help="folder of CC0 product photos (png/jpg/webp); procedural product if omitted")
    p.add_argument("--clear-overlap", action="store_true", help="move text boxes beside the product so none overlap it; ads that cannot be cleared are redrawn")
    a = p.parse_args(argv)
    n = generate(a.output, a.brands, a.products_per_brand, a.ads_per_product, a.seed, a.product_dir, a.clear_overlap)
    print(f"wrote {n} images and annotations to {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
