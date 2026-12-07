#!/usr/bin/env python3
"""Measure inter-annotator agreement for BACAG semantic boxes and text.

Annotations must be exported as JSONL with one record per image and the
schema used by scripts/validate_annotations.py. Matching is greedy within
(image_id, class) using IoU; report mean matched IoU and unmatched counts.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path


def iou(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(area_a+area_b-inter) if area_a+area_b-inter else 0.0


def load(path):
    out=defaultdict(list)
    for line_no,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        for region in row.get("regions",[]):
            out[(row["image_id"],region["class"])].append(region)
    return out


def compare(a,b):
    keys=set(a)|set(b); class_stats=defaultdict(lambda:{"matches":0,"iou_sum":0.0,"unmatched_a":0,"unmatched_b":0,"text_exact":0,"text_pairs":0})
    all_ious=[]
    for key in sorted(keys):
        left=list(a.get(key,[])); right=list(b.get(key,[])); cls=key[1]
        candidates=sorted(((iou(x["bbox_xyxy_norm"],y["bbox_xyxy_norm"]),i,j) for i,x in enumerate(left) for j,y in enumerate(right)),reverse=True)
        used_l=set(); used_r=set(); st=class_stats[cls]
        for score,i,j in candidates:
            if i in used_l or j in used_r: continue
            used_l.add(i); used_r.add(j); st["matches"]+=1; st["iou_sum"]+=score; all_ious.append(score)
            tx=(left[i].get("text") or "").strip(); ty=(right[j].get("text") or "").strip()
            if tx or ty:
                st["text_pairs"]+=1; st["text_exact"]+=int(tx==ty)
        st["unmatched_a"]+=len(left)-len(used_l); st["unmatched_b"]+=len(right)-len(used_r)
    summary={}
    for cls,st in class_stats.items():
        summary[cls]={**st,"mean_matched_iou":st["iou_sum"]/st["matches"] if st["matches"] else None,
                      "text_exact_match":st["text_exact"]/st["text_pairs"] if st["text_pairs"] else None}
    return {"classes":summary,"overall_mean_matched_iou":sum(all_ious)/len(all_ious) if all_ious else None,
            "matched_regions":len(all_ious),"warning":"Greedy box matching; report annotator protocol and adjudication separately."}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--annotator-a",required=True); ap.add_argument("--annotator-b",required=True)
    ap.add_argument("--output",required=True); args=ap.parse_args()
    report=compare(load(args.annotator_a),load(args.annotator_b))
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
