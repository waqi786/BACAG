#!/usr/bin/env python3
"""Build frozen DINOv2 brand/product retrieval rankings for generated creatives.

Input JSONL contains one episode per generated output:
{
 "query_id":"q001","cluster_id":"brand_01","method":"BACAG",
 "brand_crop":"generated/brand_region.png",
 "product_crop":"generated/product_region.png",
 "brand_gallery":[{"id":"brand_01","path":"gallery/brand_01/logo_crop.png"}],
 "product_gallery":[{"id":"product_09","path":"gallery/product_09/crop_a.png"}],
 "brand_relevant_ids":["brand_01"],"product_relevant_ids":["product_09"]
}
Gallery IDs must come from independently verified identity labels. DINOv2 scores
rank candidates; they do not create or verify ground-truth identities.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

def resolve_image(root: Path, relative: str) -> Path:
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"image path escapes image root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path

def rank_gallery(query_embedding, gallery_embeddings, gallery_ids):
    if len(gallery_ids)!=len(gallery_embeddings) or not gallery_ids:
        raise ValueError("gallery IDs and embeddings must be non-empty and aligned")
    if len(gallery_ids)!=len(set(gallery_ids)):
        raise ValueError("gallery IDs must be unique within a gallery")
    q=np.asarray(query_embedding,dtype=np.float32).reshape(-1)
    g=np.asarray(gallery_embeddings,dtype=np.float32)
    if g.ndim!=2 or g.shape[1]!=q.shape[0]:
        raise ValueError("query/gallery embedding dimensions do not match")
    q=q/(np.linalg.norm(q)+1e-12)
    g=g/(np.linalg.norm(g,axis=1,keepdims=True)+1e-12)
    scores=g@q
    order=np.argsort(-scores,kind="stable")
    return [{"id":gallery_ids[int(i)],"score":float(scores[int(i)])} for i in order]

def embed_paths(paths, model_name="facebook/dinov2-base", batch_size=16, device="auto"):
    if batch_size<1: raise ValueError("batch_size must be positive")
    if device=="auto": device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    from transformers import AutoImageProcessor,AutoModel
    processor=AutoImageProcessor.from_pretrained(model_name)
    model=AutoModel.from_pretrained(model_name).to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    features={}
    with torch.inference_mode():
        for start in range(0,len(paths),batch_size):
            batch=paths[start:start+batch_size]
            images=[]
            for path in batch:
                with Image.open(path) as im: images.append(im.convert("RGB"))
            inputs=processor(images=images,return_tensors="pt").to(device)
            vec=F.normalize(model(**inputs).last_hidden_state[:,0,:].float(),dim=-1)
            for path,embedding in zip(batch,vec.cpu().numpy()):
                features[path]=embedding
    return features,device

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes",required=True)
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--model",default="facebook/dinov2-base")
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=ap.parse_args()
    root=Path(args.image_root).resolve()
    episodes=[]
    with Path(args.episodes).open(encoding="utf-8") as f:
        for line_no,line in enumerate(f,1):
            if not line.strip(): continue
            row=json.loads(line)
            for key in ("query_id","cluster_id","method","brand_crop","product_crop",
                        "brand_gallery","product_gallery","brand_relevant_ids","product_relevant_ids"):
                if key not in row: raise ValueError(f"line {line_no}: missing {key}")
            if not row["brand_gallery"] or not row["product_gallery"]:
                raise ValueError(f"line {line_no}: both identity galleries must be non-empty")
            episodes.append(row)
    if not episodes: raise SystemExit("No retrieval episodes")
    paths=set()
    resolved=[]
    for row in episodes:
        item={"row":row}
        item["generation_status"]=row.get("generation_status","success")
        for key in ("brand_crop","product_crop"):
            value=row.get(key)
            item[key]=resolve_image(root,value) if value else None
            if item[key] is not None: paths.add(item[key])
        for channel in ("brand","product"):
            gallery=row[f"{channel}_gallery"]
            ids=[str(x["id"]) for x in gallery]
            if len(ids)!=len(set(ids)): raise ValueError(f"{row['query_id']}: duplicate {channel} gallery IDs")
            item[f"{channel}_gallery"]=[]
            for entry in gallery:
                path=resolve_image(root,entry["path"]); paths.add(path)
                item[f"{channel}_gallery"].append((str(entry["id"]),path))
            relevant=set(map(str,row[f"{channel}_relevant_ids"]))
            if not relevant or not relevant.issubset(set(ids)):
                raise ValueError(f"{row['query_id']}: relevant {channel} IDs must be non-empty and present in gallery")
        resolved.append(item)
    ordered=sorted(paths)
    embeddings,device=embed_paths(ordered,args.model,args.batch_size,args.device) if ordered else ({},args.device if args.device!="auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    output=[]
    for item in resolved:
        row=item["row"]; result={k:row[k] for k in ("query_id","cluster_id","method")}
        result["generation_status"]=item["generation_status"]
        for channel in ("brand","product"):
            gallery=item[f"{channel}_gallery"]
            ids=[x[0] for x in gallery]
            crop_key=f"{channel}_crop"
            if item[crop_key] is None:
                ranked=[]
            else:
                ranked=rank_gallery(embeddings[item[crop_key]],
                                    np.stack([embeddings[p] for _,p in gallery]),ids)
            result[channel]={"ranked_ids":[x["id"] for x in ranked],
                "ranked_scores":[x["score"] for x in ranked],
                "relevant_ids":list(map(str,row[f"{channel}_relevant_ids"])),
                "crop_missing":item[crop_key] is None}
        result["evaluator"]={"model":args.model,"device":device,
            "warning":"Frozen DINOv2 similarity is a retrieval diagnostic; human-verified gallery identities are the ground truth."}
        output.append(result)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in output),encoding="utf-8")
    print(json.dumps({"episodes":len(output),"unique_images_embedded":len(embeddings),
      "model":args.model,"device":device,"output":str(out),
      "claim_boundary":"No product or brand identity is assigned by this script."},indent=2))

if __name__=="__main__": main()
