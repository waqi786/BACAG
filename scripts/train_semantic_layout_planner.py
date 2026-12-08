#!/usr/bin/env python3
"""Train a semantic layout planner from verified annotations and independent refs."""
from __future__ import annotations
import argparse, csv, hashlib, json, random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor

from bacag.semantic_layout_data import VerifiedSemanticLayoutDataset, SEMANTIC_CLASSES
from bacag.semantic_layout_model import SemanticLayoutPlanner, FeatureAdapter, BrandSetAggregator, masked_layout_loss, masked_presence_loss


class TripletLayoutDataset(Dataset):
    def __init__(self, annotations_jsonl, triplets_csv, image_root, expected_target_split):
        self.root = Path(image_root)
        verified = VerifiedSemanticLayoutDataset(annotations_jsonl, image_root, require_verified=True)
        annotation_by_path = {str(row[0].resolve()): (row[2], row[3], row[4], row[5], row[1]) for row in verified.rows}
        annotation_items = {}
        for line in Path(annotations_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                annotation_items[item["image_id"]] = item
        self.rows = []
        with open(triplets_csv, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                target = (self.root / row["target_image"]).resolve()
                brand_refs = [(self.root / p).resolve() for p in json.loads(row["brand_reference_images"])]
                product_ref = (self.root / row["product_reference_image"]).resolve()
                crop_relative = (row.get("product_reference_crop_path") or "").strip()
                if not crop_relative:
                    raise ValueError("Planner triplets require verified product-reference crops; full reference ads are disabled.")
                product_ref_crop = (self.root / crop_relative).resolve()
                crop_sha256 = (row.get("product_reference_crop_sha256") or "").strip()
                crop_annotation_id = (row.get("product_reference_crop_annotation_id") or "").strip()
                if not crop_sha256 or not crop_annotation_id or self.root.resolve() not in product_ref_crop.parents or not product_ref_crop.is_file():
                    raise ValueError(f"Missing or unprovenanced product-reference crop: {product_ref_crop}")
                if hashlib.sha256(product_ref_crop.read_bytes()).hexdigest() != crop_sha256:
                    raise ValueError(f"Product-reference crop checksum mismatch: {product_ref_crop}")
                if len(brand_refs) not in (1, 3, 5) or len(set(brand_refs)) != len(brand_refs):
                    raise ValueError("Planner requires 1, 3, or 5 distinct brand reference images")
                if row.get("target_split") != expected_target_split:
                    raise ValueError(f"Expected target split {expected_target_split}, found {row.get('target_split')}")
                brand_splits=json.loads(row["brand_reference_splits"])
                brand_ids=json.loads(row["brand_reference_brand_ids"])
                brand_products=json.loads(row["brand_reference_product_ids"])
                brand_groups=json.loads(row["brand_reference_split_groups"])
                if len(brand_splits)!=len(brand_refs) or len(brand_ids)!=len(brand_refs) or len(brand_products)!=len(brand_refs) or len(brand_groups)!=len(brand_refs):
                    raise ValueError("Brand reference metadata lengths do not match reference images")
                expected_support = {
                    "train": "train_support",
                    "validation": "validation_support",
                    "test": "test_support",
                    "heldout_brand": "heldout_support",
                }[row["target_split"]]
                if any(v != expected_support for v in brand_splits) or row.get("product_reference_split") != expected_support:
                    raise ValueError(f"Planner references must come from {expected_support}, isolated from other target partitions")
                if any(v!=row.get("brand_id") for v in brand_ids):
                    raise ValueError("Brand reference brand_id mismatch")
                if any(v==row.get("product_id") for v in brand_products) or len(set(brand_products))!=len(brand_products):
                    raise ValueError("Brand references must be product-disjoint and use distinct products")
                if row.get("product_reference_brand_id") != row.get("brand_id") or row.get("product_reference_product_id") != row.get("product_id"):
                    raise ValueError("Product reference brand/product identity mismatch")
                if (target in brand_refs or product_ref in brand_refs or target==product_ref
                    or product_ref_crop in brand_refs or target==product_ref_crop or product_ref_crop==product_ref
                    or not all(p.is_file() for p in brand_refs+[target,product_ref,product_ref_crop])):
                    raise ValueError("Target and all independent references must be distinct existing files")
                if (any(g==row.get("target_split_group") for g in brand_groups)
                    or row.get("product_reference_split_group")==row.get("target_split_group")
                    or len(set(brand_groups))!=len(brand_groups)
                    or row.get("product_reference_split_group") in set(brand_groups)):
                    raise ValueError("Reference split-group leakage or overlap between reference roles")
                if str(target) not in annotation_by_path:
                    raise ValueError(f"No verified semantic annotation for target: {target}")
                boxes, mask, presence, presence_mask, image_id = annotation_by_path[str(target)]
                annotation_item = annotation_items[image_id]
                texts = [r.get("text") or "" for r in annotation_item.get("regions", []) if r.get("text")]
                scene_prompt=(row.get("scene_prompt") or "").strip()
                if not scene_prompt:
                    raise ValueError(f"Missing human-curated scene_prompt for target {target}")
                self.rows.append((target, tuple(brand_refs), product_ref_crop, boxes, mask, presence, presence_mask, " ".join(texts) or "advertisement", scene_prompt))
        if not self.rows:
            raise ValueError("No matched verified annotation/reference triplets")

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        target, brands, product, boxes, mask, presence, presence_mask, text, scene_prompt = self.rows[index]
        return (Image.open(target).convert("RGB"), [Image.open(p).convert("RGB") for p in brands],
                Image.open(product).convert("RGB"), boxes, mask, presence, presence_mask, text, scene_prompt)


def collate(batch):
    target, brand_sets, product, boxes, masks, presence, presence_masks, texts, scene_prompts = zip(*batch)
    return (list(target), list(brand_sets), list(product), torch.stack(boxes), torch.stack(masks),
            torch.stack(presence), torch.stack(presence_masks), list(texts), list(scene_prompts))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train-annotations",required=True)
    ap.add_argument("--val-annotations",required=True)
    ap.add_argument("--train-triplets",required=True)
    ap.add_argument("--val-triplets",required=True)
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--lr",type=float,default=2e-4)
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--clip-model",default="openai/clip-vit-base-patch32")
    ap.add_argument("--presence-weight",type=float,default=0.25)
    ap.add_argument("--brand-aggregation",choices=["attention","mean"],default="attention",
                    help="Learned permutation-invariant set encoder or arithmetic-mean ablation.")
    args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for planner training; no CPU fallback is used.")
    device=torch.device("cuda")
    train=TripletLayoutDataset(args.train_annotations,args.train_triplets,args.image_root,"train")
    val=TripletLayoutDataset(args.val_annotations,args.val_triplets,args.image_root,"validation")
    loader_generator=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate,generator=loader_generator)
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,collate_fn=collate)
    clip=CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor=CLIPProcessor.from_pretrained(args.clip_model)
    for p in clip.parameters(): p.requires_grad_(False)
    embed_dim=clip.config.projection_dim
    brand_adapter=FeatureAdapter(embed_dim,embed_dim).to(device)
    product_adapter=FeatureAdapter(embed_dim,embed_dim).to(device)
    scene_adapter=FeatureAdapter(embed_dim,embed_dim).to(device)
    text_adapter=FeatureAdapter(embed_dim,embed_dim).to(device)
    model=SemanticLayoutPlanner(embed_dim=embed_dim,num_classes=len(SEMANTIC_CLASSES)).to(device)
    brand_set_aggregator=(BrandSetAggregator(embed_dim=embed_dim).to(device)
                          if args.brand_aggregation=="attention" else None)
    trainable=list(model.parameters())+(list(brand_set_aggregator.parameters()) if brand_set_aggregator is not None else [])+list(brand_adapter.parameters())+list(product_adapter.parameters())+list(scene_adapter.parameters())+list(text_adapter.parameters())
    optimizer=torch.optim.AdamW(trainable,lr=args.lr)
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    best=float("inf"); history=[]

    def image_features(images):
        inputs=processor(images=images,return_tensors="pt").to(device)
        with torch.no_grad():
            return clip.get_image_features(**inputs)

    def text_features(texts):
        tokens=processor(text=texts,padding=True,truncation=True,return_tensors="pt").to(device)
        with torch.no_grad():
            return clip.get_text_features(**tokens)

    def brand_set_features(reference_sets):
        flat=[image for refs in reference_sets for image in refs]
        features=image_features(flat)
        sets=[]; offset=0
        for refs in reference_sets:
            count=len(refs); sets.append(features[offset:offset+count]); offset+=count
        return sets

    for epoch in range(args.epochs):
        model.train()
        if brand_set_aggregator is not None: brand_set_aggregator.train()
        brand_adapter.train(); product_adapter.train(); scene_adapter.train(); text_adapter.train(); train_losses=[]
        for targets,brands,products,boxes,mask,presence,presence_mask,texts,scene_prompts in train_loader:
            target_raw=text_features(scene_prompts)
            brand_sets=brand_set_features(brands)
            brand_raw=(brand_set_aggregator(brand_sets) if brand_set_aggregator is not None
                       else torch.stack([refs.mean(dim=0) for refs in brand_sets]))
            product_raw=image_features(products)
            text_raw=text_features(texts)
            scene_feat=scene_adapter(target_raw)
            brand_feat=brand_adapter(brand_raw)
            product_feat=product_adapter(product_raw)
            text_feat=text_adapter(text_raw)
            boxes=boxes.to(device); mask=mask.to(device)
            presence=presence.to(device); presence_mask=presence_mask.to(device)
            if not mask.any() and not presence_mask.any(): continue
            pred,presence_logits=model(brand_feat,product_feat,text_feat,scene_feat,return_presence=True)
            layout_loss,_=masked_layout_loss(pred,boxes,mask) if mask.any() else (torch.zeros((),device=device),None)
            presence_loss=masked_presence_loss(presence_logits,presence,presence_mask) if presence_mask.any() else torch.zeros((),device=device)
            loss=layout_loss+args.presence_weight*presence_loss
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.0)
            optimizer.step(); train_losses.append(float(loss.detach().cpu()))

        model.eval()
        if brand_set_aggregator is not None: brand_set_aggregator.eval()
        brand_adapter.eval(); product_adapter.eval(); scene_adapter.eval(); text_adapter.eval(); val_losses=[]; val_ious=[]; presence_correct=[]; presence_tp=presence_fp=presence_fn=0
        with torch.no_grad():
            for targets,brands,products,boxes,mask,presence,presence_mask,texts,scene_prompts in val_loader:
                target_raw=text_features(scene_prompts)
                brand_sets=[image_features(refs) for refs in brands]
                brand_raw=(brand_set_aggregator(brand_sets) if brand_set_aggregator is not None
                           else torch.stack([refs.mean(dim=0) for refs in brand_sets]))
                product_raw=image_features(products)
                text_raw=text_features(texts)
                target_feat=scene_adapter(target_raw)
                brand_feat=brand_adapter(brand_raw)
                product_feat=product_adapter(product_raw)
                text_feat=text_adapter(text_raw)
                boxes=boxes.to(device); mask=mask.to(device)
                presence=presence.to(device); presence_mask=presence_mask.to(device)
                if not mask.any() and not presence_mask.any(): continue
                pred,presence_logits=model(brand_feat,product_feat,text_feat,target_feat,return_presence=True)
                layout_loss,ious=masked_layout_loss(pred,boxes,mask) if mask.any() else (torch.zeros((),device=device),None)
                presence_loss=masked_presence_loss(presence_logits,presence,presence_mask) if presence_mask.any() else torch.zeros((),device=device)
                val_losses.append(float((layout_loss+args.presence_weight*presence_loss).cpu()))
                if ious is not None: val_ious.extend(ious[mask].cpu().tolist())
                known=presence_mask
                if known.any():
                    predicted_present=presence_logits.sigmoid() >= 0.5
                    true_present=presence >= 0.5
                    presence_correct.extend((predicted_present[known] == true_present[known]).cpu().tolist())
                    presence_tp += int((predicted_present[known] & true_present[known]).sum().item())
                    presence_fp += int((predicted_present[known] & ~true_present[known]).sum().item())
                    presence_fn += int((~predicted_present[known] & true_present[known]).sum().item())
        if not train_losses or not val_losses:
            raise RuntimeError("No valid annotated boxes in train or validation batches.")
        record={"epoch":epoch+1,"train_loss":float(np.mean(train_losses)),
                "val_loss":float(np.mean(val_losses)),
                "val_mean_iou":float(np.mean(val_ious)) if val_ious else None,
                "presence_accuracy":float(np.mean(presence_correct)) if presence_correct else None,
                "presence_precision":presence_tp/max(presence_tp+presence_fp,1),
                "presence_recall":presence_tp/max(presence_tp+presence_fn,1),
                "n_train_batches":len(train_losses),"n_val_batches":len(val_losses)}
        history.append(record); print(json.dumps(record))
        if record["val_loss"] < best:
            best=record["val_loss"]
            torch.save({"model":model.state_dict(),
                        "adapters":{"brand":brand_adapter.state_dict(),"product":product_adapter.state_dict(),
                                    "scene":scene_adapter.state_dict(),"text":text_adapter.state_dict()},
                        "brand_set_aggregator":brand_set_aggregator.state_dict() if brand_set_aggregator is not None else None,
                        "brand_aggregation":args.brand_aggregation,
                        "optimizer":optimizer.state_dict(),"epoch":epoch+1,"seed":args.seed,
                        "presence_weight":args.presence_weight,"loader_generator_state":loader_generator.get_state(),
                        "classes":list(SEMANTIC_CLASSES),"clip_model":args.clip_model,
                        "history":history},output/"best_semantic_layout_planner.pt")
    (output/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    print(f"Best validation loss: {best:.6f}; checkpoint: {output/'best_semantic_layout_planner.pt'}")


if __name__=="__main__": main()
