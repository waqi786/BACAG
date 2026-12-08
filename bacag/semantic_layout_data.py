"""Verified semantic layout annotation reader for planner supervision."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from PIL import Image

SEMANTIC_CLASSES = (
    "product", "logo", "headline", "body_copy", "price", "call_to_action", "background"
)
CLASS_TO_INDEX = {name: i for i, name in enumerate(SEMANTIC_CLASSES)}
ACCEPTED_VERIFICATION = {"adjudicated", "double_annotator_agreement"}


class VerifiedSemanticLayoutDataset:
    """One fixed class slot per image; multiple same-class boxes are rejected.

    The schema permits an other region for annotation completeness, but it
    is intentionally excluded from the seven-class planner target. Unknown
    class names still fail closed.
    """
    def __init__(self, annotations_jsonl: str | Path, dataset_root: str | Path,
                 require_verified: bool = True, image_size: int | None = None):
        self.root = Path(dataset_root)
        self.image_size = image_size
        self.rows = []
        seen = set()
        for line_no, line in enumerate(Path(annotations_jsonl).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if require_verified and item.get("verification") not in ACCEPTED_VERIFICATION:
                raise ValueError(f"line {line_no}: annotation is not independently verified/adjudicated")
            image_id = item.get("image_id")
            if not image_id or image_id in seen:
                raise ValueError(f"line {line_no}: blank or duplicate image_id")
            seen.add(image_id)
            path = self.root / item["image_path"]
            with Image.open(path) as im:
                actual_size = im.size
            if list(actual_size) != [item["image_width"], item["image_height"]]:
                raise ValueError(f"line {line_no}: image dimension mismatch for {image_id}")
            boxes = torch.zeros(len(SEMANTIC_CLASSES), 4, dtype=torch.float32)
            mask = torch.zeros(len(SEMANTIC_CLASSES), dtype=torch.bool)
            presence = torch.zeros(len(SEMANTIC_CLASSES), dtype=torch.float32)
            presence_mask = torch.zeros(len(SEMANTIC_CLASSES), dtype=torch.bool)
            complete = item.get("complete_classes", [])
            if not isinstance(complete, list):
                raise ValueError(f"line {line_no}: complete_classes must be a list")
            unknown_complete = set(complete) - set(SEMANTIC_CLASSES)
            if unknown_complete:
                raise ValueError(f"line {line_no}: unknown complete_classes {sorted(unknown_complete)}")
            if len(complete) != len(set(complete)):
                raise ValueError(f"line {line_no}: duplicate complete_classes entries")
            for cls in complete:
                presence_mask[CLASS_TO_INDEX[cls]] = True
            for region in item.get("regions", []):
                if require_verified and region.get("verification") not in ACCEPTED_VERIFICATION:
                    raise ValueError(
                        f"line {line_no}: region annotation is not independently verified/adjudicated"
                    )
                cls = region.get("class")
                if cls == "other":
                    continue
                if cls not in CLASS_TO_INDEX:
                    raise ValueError(f"line {line_no}: unknown semantic class {cls!r}; update schema explicitly instead of silently dropping it")
                idx = CLASS_TO_INDEX[cls]
                if mask[idx]:
                    raise ValueError(f"line {line_no}: multiple {cls} boxes; planner supports one box/class")
                box = region["bbox_xyxy_norm"]
                if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                    raise ValueError(f"line {line_no}: invalid normalized box for {cls}")
                boxes[idx] = torch.tensor([box[0], box[1], box[2]-box[0], box[3]-box[1]])
                mask[idx] = True
                presence[idx] = 1.0
                presence_mask[idx] = True
            self.rows.append((path, image_id, boxes, mask, presence, presence_mask))
        if not self.rows:
            raise ValueError("No semantic annotation records found")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, image_id, boxes, mask, presence, presence_mask = self.rows[index]
        image = Image.open(path).convert("RGB")
        if self.image_size:
            image = image.resize((self.image_size, self.image_size))
        return image, boxes.clone(), mask.clone(), presence.clone(), presence_mask.clone(), image_id
