#!/usr/bin/env python3
"""Export class-wise semantic predictions for evaluate_boxes.py."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import torch
from transformers import CLIPModel,CLIPProcessor
from PIL import Image
from bacag.semantic_layout_data import VerifiedSemanticLayoutDataset,SEMANTIC_CLASSES
from bacag.semantic_layout_model import SemanticLayoutPlanner,FeatureAdapter,BrandSetAggregator

def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")

def xywh_to_xyxy(box):
    x,y,w,h=[float(v) for v in box]
    return [x,y,x+w,y+h]

def xyxy_from_sigmoid(box):
    x,y,w,h=[float(v) for v in box]
    return [x,y,min(1.0,x+w),min(1.0,y+h)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--annotations",required=True)
    ap.add_argument("--triplets",required=True,help="k-shot reference-set CSV")
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--clip-model",default="openai/clip-vit-base-patch32")
    ap.add_argument("--expected-target-split",choices=["validation","test","heldout_brand"],default="test")
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA GPU required for planner prediction.")
    device=torch.device("cuda")
    dataset=VerifiedSemanticLayoutDataset(args.annotations,args.image_root,require_verified=True)
    annotations={row[1]:row for row in dataset.rows}
    annotation_json={}
    for line in Path(args.annotations).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item=json.loads(line); annotation_json[item["image_id"]]=item
    with open(args.triplets,newline="",encoding="utf-8") as stream:
        triplets={row["target_image"]:row for row in csv.DictReader(stream)}
    checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=False)
    if checkpoint.get("classes")!=list(SEMANTIC_CLASSES): raise ValueError("Checkpoint class schema mismatch")
    clip=CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor=CLIPProcessor.from_pretrained(args.clip_model)
    for p in clip.parameters(): p.requires_grad_(False)
    dim=clip.config.projection_dim
    model=SemanticLayoutPlanner(embed_dim=dim,num_classes=len(SEMANTIC_CLASSES)).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    aggregation=checkpoint.get("brand_aggregation","mean")
    brand_set_aggregator=None
    if aggregation=="attention":
        state=checkpoint.get("brand_set_aggregator")
        if not state: raise ValueError("Attention-aggregation checkpoint is missing its trained set encoder.")
        brand_set_aggregator=BrandSetAggregator(embed_dim=dim).to(device)
        brand_set_aggregator.load_state_dict(state); brand_set_aggregator.eval()
    elif aggregation=="mean":
        if "brand_aggregation" not in checkpoint:
            print("WARNING: legacy checkpoint has no aggregation metadata; assuming historical arithmetic mean.")
    else:
        raise ValueError(f"Unsupported checkpoint brand aggregation: {aggregation}")
    adapters={k:FeatureAdapter(dim,dim).to(device) for k in ("brand","product","scene","text")}
    for k,m in adapters.items(): m.load_state_dict(checkpoint["adapters"][k]); m.eval()
    def image_features(images):
        inputs=processor(images=images,return_tensors="pt").to(device)
        with torch.no_grad(): return clip.get_image_features(**inputs)
    def text_features(texts):
        inputs=processor(text=texts,padding=True,truncation=True,return_tensors="pt").to(device)
        with torch.no_grad(): return clip.get_text_features(**inputs)
    output=[]
    for target_path,row in sorted(triplets.items()):
        if row.get("target_split") != args.expected_target_split:
            raise ValueError(f"Expected {args.expected_target_split} targets, found {row.get('target_split')}")
        expected_pool = {
            "train": "train_support",
            "validation": "validation_support",
            "test": "test_support",
            "heldout_brand": "heldout_support",
        }[row.get("target_split")]
        ref_splits=json.loads(row["brand_reference_splits"])
        ref_brands=json.loads(row["brand_reference_brand_ids"])
        ref_products=json.loads(row["brand_reference_product_ids"])
        ref_groups=json.loads(row["brand_reference_split_groups"])
        ref_paths=json.loads(row["brand_reference_images"])
        target_abs=(Path(args.image_root)/target_path).resolve()
        product_abs=(Path(args.image_root)/row["product_reference_image"]).resolve()
        crop_relative=(row.get("product_reference_crop_path") or "").strip()
        if not crop_relative:
            raise ValueError("Prediction triplets require verified product-reference crops; full reference ads are disabled.")
        product_crop_abs=(Path(args.image_root)/crop_relative).resolve()
        crop_sha256=(row.get("product_reference_crop_sha256") or "").strip()
        crop_annotation_id=(row.get("product_reference_crop_annotation_id") or "").strip()
        if not crop_sha256 or not crop_annotation_id or Path(args.image_root).resolve() not in product_crop_abs.parents or not product_crop_abs.is_file():
            raise ValueError(f"Missing or unprovenanced product-reference crop: {product_crop_abs}")
        if hashlib.sha256(product_crop_abs.read_bytes()).hexdigest()!=crop_sha256:
            raise ValueError(f"Product-reference crop checksum mismatch: {product_crop_abs}")
        brand_abs=[(Path(args.image_root)/p).resolve() for p in ref_paths]
        if (len(ref_paths) not in (1,3,5) or len(set(brand_abs))!=len(brand_abs)
            or target_abs in brand_abs or product_abs in brand_abs or target_abs==product_abs
            or product_crop_abs in brand_abs or target_abs==product_crop_abs or product_crop_abs==product_abs
            or not all(p.is_file() for p in brand_abs+[target_abs,product_abs,product_crop_abs])
            or not all(len(x)==len(ref_paths) for x in (ref_splits,ref_brands,ref_products,ref_groups))):
            raise ValueError(f"Invalid k-shot paths or reference metadata for {target_path}")
        if any(x!=expected_pool for x in ref_splits) or row["product_reference_split"]!=expected_pool:
            raise ValueError(f"Evaluation references must come from {expected_pool} pool")
        if any(x!=row["brand_id"] for x in ref_brands) or row["product_reference_brand_id"]!=row["brand_id"]:
            raise ValueError("Reference brand identity mismatch")
        if any(x==row["product_id"] for x in ref_products) or len(set(ref_products))!=len(ref_products):
            raise ValueError("Brand-style support is not product-disjoint")
        if row["product_reference_product_id"]!=row["product_id"]:
            raise ValueError("Product-reference side channel does not match query product")
        if (any(x==row["target_split_group"] for x in ref_groups)
            or row["product_reference_split_group"]==row["target_split_group"]
            or len(set(ref_groups))!=len(ref_groups)
            or row["product_reference_split_group"] in set(ref_groups)):
            raise ValueError("Split-group leakage or overlap between evaluation reference roles")
        image_id=next((k for k,v in annotations.items() if str((Path(args.image_root)/annotation_json[k]["image_path"]).resolve())==str((Path(args.image_root)/target_path).resolve())),None)
        if image_id is None: raise ValueError(f"No verified annotation for target {target_path}")
        ann=annotation_json[image_id]; dsrow=annotations[image_id]
        _,_,gt_boxes,gt_mask,presence,presence_mask=dsrow
        refs=[load_rgb(Path(args.image_root)/p) for p in ref_paths]
        product=load_rgb(product_crop_abs)
        brand_features=image_features(refs)
        brand_raw=(brand_set_aggregator([brand_features]) if brand_set_aggregator is not None
                   else brand_features.mean(dim=0,keepdim=True))
        product_raw=image_features([product])
        scene_raw=text_features([row["scene_prompt"]])
        text=" ".join((r.get("text") or "") for r in ann.get("regions",[]) if r.get("text")) or "advertisement"
        text_raw=text_features([text])
        with torch.no_grad():
            pred_boxes,presence_logits=model(adapters["brand"](brand_raw),adapters["product"](product_raw),
                adapters["text"](text_raw),adapters["scene"](scene_raw),return_presence=True)
        pred=pred_boxes[0].cpu().tolist(); scores=presence_logits[0].sigmoid().cpu().tolist()
        for idx,cls in enumerate(SEMANTIC_CLASSES):
            if not bool(presence_mask[idx]): continue
            gt=xywh_to_xyxy(gt_boxes[idx].tolist()) if bool(gt_mask[idx]) else None
            output.append({"image_id":image_id,"brand_id":row["brand_id"],
                "product_id":row["product_id"],"class":cls,"gt":gt,
                "pred":xywh_to_xyxy(pred[idx]),"presence_score":scores[idx]})
    if not output: raise SystemExit("No reviewed class labels overlap the supplied target reference manifest.")
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with open(args.output,"w",encoding="utf-8") as stream:
        for row in output: stream.write(json.dumps(row)+"\n")
    print(f"Wrote {len(output)} image/class predictions for {len({r['image_id'] for r in output})} images.")

if __name__=="__main__": main()
