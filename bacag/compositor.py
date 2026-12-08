"""Deterministic asset and typography compositor for BACAG.

This module is a deterministic post-render stage. It does not generate pixels
with a diffusion model and does not claim OCR-perfect readability; it preserves
the supplied copy strings in its input/output report and lays them out using
Pillow text rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Mapping, Sequence
import json

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Region:
    x: float
    y: float
    width: float
    height: float

    @classmethod
    def from_value(cls, value: Mapping[str, float]) -> "Region":
        region = cls(float(value["x"]), float(value["y"]),
                     float(value["width"]), float(value["height"]))
        if (region.width <= 0 or region.height <= 0 or
                min(region.x, region.y) < 0 or
                region.x + region.width > 1 or
                region.y + region.height > 1):
            raise ValueError("layout regions must be positive and inside normalized canvas")
        return region

    def pixels(self, size: tuple[int, int]) -> tuple[int, int, int, int]:
        width, height = size
        x1, y1 = round(self.x * width), round(self.y * height)
        x2 = round((self.x + self.width) * width)
        y2 = round((self.y + self.height) * height)
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def _font(font_path: str | Path | None, size: int):
    if font_path:
        return ImageFont.truetype(str(font_path), size=size)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _wrap_words(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    if not text:
        return [""]
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split(" ")
        current = ""
        for word in words:
            candidate = word if not current else current + " " + word
            if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
                current = candidate
                continue
            if current:
                lines.append(current)
                current = word
            else:
                # Keep an unbreakable token intact and let the fit check report overflow.
                current = word
        lines.append(current)
    return lines


def _fit_text(draw: ImageDraw.ImageDraw, text: str, box: tuple[int, int, int, int],
              font_path: str | Path | None, max_font_size: int,
              min_font_size: int, padding: int = 4):
    x1, y1, x2, y2 = box
    available_width = max(1, x2 - x1 - 2 * padding)
    available_height = max(1, y2 - y1 - 2 * padding)
    for size in range(max_font_size, min_font_size - 1, -1):
        font = _font(font_path, size)
        lines = _wrap_words(draw, text, font, available_width)
        spacing = max(1, round(size * 0.18))
        boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
        line_heights = [max(1, b[3] - b[1]) for b in boxes]
        total_height = sum(line_heights) + spacing * max(0, len(lines) - 1)
        max_line_width = max((b[2] - b[0] for b in boxes), default=0)
        if total_height <= available_height and max_line_width <= available_width:
            return font, lines, spacing, total_height, False
    font = _font(font_path, min_font_size)
    lines = _wrap_words(draw, text, font, available_width)
    spacing = max(1, round(min_font_size * 0.18))
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    total_height = sum(max(1, b[3] - b[1]) for b in boxes) + spacing * max(0, len(lines) - 1)
    overflow = total_height > available_height or any(
        b[2] - b[0] > available_width for b in boxes
    )
    return font, lines, spacing, total_height, overflow


def _paste_contain(canvas: Image.Image, asset: Image.Image,
                   box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    asset = asset.convert("RGBA")
    asset.thumbnail((x2 - x1, y2 - y1), Image.Resampling.LANCZOS)
    px = x1 + (x2 - x1 - asset.width) // 2
    py = y1 + (y2 - y1 - asset.height) // 2
    canvas.alpha_composite(asset, (px, py))


def compose_creative(
    background: Image.Image,
    layout: Mapping[str, Mapping[str, float]],
    copy_fields: Mapping[str, str],
    *,
    product_asset: Image.Image | None = None,
    logo_asset: Image.Image | None = None,
    font_path: str | Path | None = None,
    max_font_size: int = 64,
    min_font_size: int = 10,
    text_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    output_path: str | Path | None = None,
) -> tuple[Image.Image, dict]:
    """Compose exact supplied assets and copy into normalized semantic regions.

    Expected region keys: product, logo, headline, body_copy, price,
    call_to_action. Missing optional assets/regions are skipped and reported.
    """
    if min_font_size < 1 or max_font_size < min_font_size:
        raise ValueError("font size bounds are invalid")
    canvas = background.convert("RGBA").copy()
    parsed = {name: Region.from_value(value) for name, value in layout.items()}
    report = {
        "canvas_size": list(canvas.size),
        "copy_inputs": {str(k): str(v) for k, v in copy_fields.items()},
        "rendered_text": {},
        "warnings": [],
        "assets": {"product_supplied": product_asset is not None,
                   "logo_supplied": logo_asset is not None},
        "text_overflow": {},
        "layout_regions": {k: asdict(v) for k, v in parsed.items()},
    }

    draw = ImageDraw.Draw(canvas)
    for role, asset in (("product", product_asset), ("logo", logo_asset)):
        if asset is None:
            continue
        if role not in parsed:
            report["warnings"].append(f"{role}_asset_supplied_without_layout_region")
            continue
        _paste_contain(canvas, asset, parsed[role].pixels(canvas.size))

    draw = ImageDraw.Draw(canvas)
    for field, text in copy_fields.items():
        if not isinstance(text, str):
            raise TypeError(f"copy field {field!r} must be a string")
        if not text:
            report["rendered_text"][field] = ""
            report["text_overflow"][field] = False
            continue
        if field not in parsed:
            report["warnings"].append(f"copy_field_without_layout_region:{field}")
            report["rendered_text"][field] = None
            report["text_overflow"][field] = True
            continue
        box = parsed[field].pixels(canvas.size)
        font, lines, spacing, total_height, overflow = _fit_text(
            draw, text, box, font_path, max_font_size, min_font_size
        )
        x1, y1, x2, y2 = box
        text_y = y1 + max(0, (y2 - y1 - total_height) // 2)
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_width = bbox[2] - bbox[0]
            line_height = max(1, bbox[3] - bbox[1])
            text_x = x1 + max(0, (x2 - x1 - line_width) // 2)
            draw.text((text_x, text_y), line, font=font, fill=text_color)
            text_y += line_height + spacing
        report["rendered_text"][field] = text
        report["text_overflow"][field] = bool(overflow)
        if overflow:
            report["warnings"].append(f"text_overflow:{field}")

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.convert("RGB").save(path, format="PNG")
        report["output_path"] = str(path)
    report["copy_exact_input_preserved"] = (
        report["rendered_text"] == {k: (v if v else "") for k, v in copy_fields.items()}
        and not any(report["text_overflow"].values())
    )
    return canvas.convert("RGB"), report


def save_composition_report(report: Mapping, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
