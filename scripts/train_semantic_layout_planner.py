#!/usr/bin/env python3
"""Train a semantic layout planner from verified annotations and independent refs."""
from __future__ import annotations
import argparse, csv, json, random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor

from bacag.semantic_layout_data import VerifiedSemanticLayoutDataset, SEMANTIC_CLASSES
from bacag.semantic_layout_model import SemanticLayoutPlanner, FeatureAdapter, masked_layout_loss


class TripletLayoutDataset(Dataset):
    def __init__(self, annotations_jsonl, triplets_csv, image_root, expected_target_split):
        self.root = Path(image_root)
        verified = VerifiedSemanticLayoutDataset(annotations_jsonl, image_root, require_verified=True)
        annotation_by_path = {str(row[0].resolve()): (row[2], row[3], row[1]) for row in verified.rows}
        self.rows = []
        with open(triplets_csv, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                target = (self.root / row["target_image"]).resolve()
                brand_ref = (self.root / row["brand_reference_image"]).resolve()
                product_ref = (self.root / row["product_reference_image"]).resolve()
                if row.get("target_split") != expected_target_split:
                    raise ValueError(f"Expected target split {expected_target_split}, found {row.get('target_split')}")
                if row.get("brand_reference_split") != "train" or row.get("product_reference_split") != "train":
                    raise ValueError("Reference images must be from the training split")
                if row.get("brand_reference_brand_id") != row.get("brand_id"):
                    raise ValueError("Brand reference brand_id mismatch")
                if row.get("product_reference_brand_id") != row.get("brand_id") or row.get("product_reference_product_id") != row.get("product_id"):
                    raise ValueError("Product reference brand/product identity mismatch")
                if len({target, brand_ref, product_ref}) != 3:
                    raise ValueError("Target, brand and product reference images must be distinct")
                if str(target) not in annotation_by_path:
                    raise ValueError(f"No verified semantic annotation for target: {target}")
                boxes, mask, image_id = annotation_by_path[str(target)]
                texts = []
                for line in Path(annotations_jsonl).read_text(encoding="utf-8").splitlines():
                    if not line.strip(): continue
                    item = json.loads(line)
                    if item["image_id"] == image_id:
                        texts = [r.get("text") or "" for r in item.get("regions", []) if r.get("text")]
                        break
                scene_prompt=(row.get("scene_prompt") or "").strip()
                if not scene_prompt:
                    raise ValueError(f"Missing human-curated scene_prompt for target {target}")
                self.rows.append((target, brand_ref, product_ref, boxes, mask, " ".join(texts) or "advertisement", scene_prompt))
        if not self.rows:
            raise ValueError("No matched verified annotation/reference triplets")

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        target, brand, product, boxes, mask, text, scene_prompt = self.rows[index]
        return (Image.open(target).convert("RGB"), Image.open(brand).convert("RGB"),
                Image.open(product).convert("RGB"), boxes, mask, text, scene_prompt)


def collate(batch):
    target, brand, product, boxes, masks, texts, scene_prompts = zip(*batch)
    return list(target), list(brand), list(product), torch.stack(boxes), torch.stack(masks), list(texts), list(scene_prompts)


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
    args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for planner training; no CPU fallback is used.")
    device=torch.device("cuda")
    train=TripletLayoutDataset(args.train_annotations,args.train_triplets,args.image_root,"train")
    val=TripletLayoutDataset(args.val_annotations,args.val_triplets,args.image_root,"validation")
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate)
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
    trainable=list(model.parameters())+list(brand_adapter.parameters())+list(product_adapter.parameters())+list(scene_adapter.parameters())+list(text_adapter.parameters())
    optimizer=torch.optim.AdamW(trainable,lr=args.lr)
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    best=float("inf"); history=[]

    def embeddings(images, texts):
        inputs=processor(images=images,return_tensors="pt").to(device)
        tokens=processor(text=texts,padding=True,truncation=True,return_tensors="pt").to(device)
        with torch.no_grad():
            image_features=clip.get_image_features(**inputs)
            text_features=clip.get_text_features(**tokens)
        return image_features, text_features

    for epoch in range(args.epochs):
        model.train(); brand_adapter.train(); product_adapter.train(); scene_adapter.train(); text_adapter.train(); train_losses=[]
        for targets,brands,products,boxes,mask,texts,scene_prompts in train_loader:
            _,target_raw=embeddings(targets,scene_prompts)
            brand_raw,_=embeddings(brands,texts)
            product_raw,_=embeddings(products,texts)
            _,text_raw=embeddings(targets,texts)
            scene_feat=scene_adapter(target_raw)
            brand_feat=brand_adapter(brand_raw)
            product_feat=product_adapter(product_raw)
            text_feat=text_adapter(text_raw)
            boxes=boxes.to(device); mask=mask.to(device)
            if not mask.any(): continue
            pred=model(brand_feat,product_feat,text_feat,scene_feat)
            loss,_=masked_layout_loss(pred,boxes,mask)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.0)
            optimizer.step(); train_losses.append(float(loss.detach().cpu()))

        model.eval(); brand_adapter.eval(); product_adapter.eval(); scene_adapter.eval(); text_adapter.eval(); val_losses=[]; val_ious=[]
        with torch.no_grad():
            for targets,brands,products,boxes,mask,texts,scene_prompts in val_loader:
                _,target_raw=embeddings(targets,scene_prompts)
                brand_raw,_=embeddings(brands,texts)
                product_raw,_=embeddings(products,texts)
                _,text_raw=embeddings(targets,texts)
                target_feat=scene_adapter(target_raw)
                brand_feat=brand_adapter(brand_raw)
                product_feat=product_adapter(product_raw)
                text_feat=text_adapter(text_raw)
                boxes=boxes.to(device); mask=mask.to(device)
                if not mask.any(): continue
                pred=model(brand_feat,product_feat,text_feat,target_feat)
                loss,ious=masked_layout_loss(pred,boxes,mask)
                val_losses.append(float(loss.cpu()))
                val_ious.extend(ious[mask].cpu().tolist())
        if not train_losses or not val_losses:
            raise RuntimeError("No valid annotated boxes in train or validation batches.")
        record={"epoch":epoch+1,"train_loss":float(np.mean(train_losses)),
                "val_loss":float(np.mean(val_losses)),
                "val_mean_iou":float(np.mean(val_ious)) if val_ious else None,
                "n_train_batches":len(train_losses),"n_val_batches":len(val_losses)}
        history.append(record); print(json.dumps(record))
        if record["val_loss"] < best:
            best=record["val_loss"]
            torch.save({"model":model.state_dict(),
                        "adapters":{"brand":brand_adapter.state_dict(),"product":product_adapter.state_dict(),
                                    "scene":scene_adapter.state_dict(),"text":text_adapter.state_dict()},
                        "optimizer":optimizer.state_dict(),"epoch":epoch+1,"seed":args.seed,
                        "classes":list(SEMANTIC_CLASSES),"clip_model":args.clip_model,
                        "history":history},output/"best_semantic_layout_planner.pt")
    (output/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    print(f"Best validation loss: {best:.6f}; checkpoint: {output/'best_semantic_layout_planner.pt'}")


if __name__=="__main__": main()
