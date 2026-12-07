#!/usr/bin/env python3
"""Class-wise semantic layout and presence evaluation with image-cluster bootstrap.

Input JSONL must contain one row for every evaluated image x semantic class:
{"image_id":"...", "class":"product", "gt":[x1,y1,x2,y2] or null,
 "pred":[x1,y1,x2,y2] or null, "presence_score":0.91}
Coordinates are normalized xyxy. Null GT is allowed only when the class was
explicitly reviewed absent; unreviewed classes must be omitted from the
evaluation manifest. A prediction is present when presence_score >= threshold.
"""
from __future__ import annotations
import argparse, json, math, random
from collections import defaultdict
from pathlib import Path

DEFAULT_CLASSES = ("product","logo","headline","body_copy","price","call_to_action","background")

def iou(a,b):
    if a is None or b is None: return 0.0
    x1,y1=max(a[0],b[0]),max(a[1],b[1])
    x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0.0,x2-x1)*max(0.0,y2-y1)
    aa=max(0.0,a[2]-a[0])*max(0.0,a[3]-a[1])
    ab=max(0.0,b[2]-b[0])*max(0.0,b[3]-b[1])
    union=aa+ab-inter
    return inter/union if union>0 else 0.0

def center_error(a,b):
    if a is None or b is None: return math.sqrt(2.0)
    return math.dist(((a[0]+a[2])/2,(a[1]+a[3])/2),((b[0]+b[2])/2,(b[1]+b[3])/2))

def validate_box(box,name):
    if box is None: return
    if not isinstance(box,list) or len(box)!=4 or any(not isinstance(v,(int,float)) for v in box):
        raise ValueError(f"{name} must be null or four numeric xyxy values")
    if not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
        raise ValueError(f"{name} must be a non-empty normalized xyxy box: {box}")

def _metrics(rows, threshold, iou_threshold):
    tp=fp=fn=0; matched_ious=[]; center_errors=[]
    for row in rows:
        gt=row["gt"]
        predicted_present=row["presence_score"]>=threshold
        predicted_box=row["pred"] if predicted_present else None
        overlap=iou(gt,predicted_box)
        if gt is not None and predicted_present and predicted_box is not None and overlap>=iou_threshold:
            tp+=1; matched_ious.append(overlap); center_errors.append(center_error(gt,predicted_box))
        else:
            if predicted_present: fp+=1
            if gt is not None:
                fn+=1; matched_ious.append(0.0); center_errors.append(center_error(gt,None))
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"precision":precision,"recall":recall,"f1":f1,
            "mean_iou_on_gt":sum(matched_ious)/len(matched_ious) if matched_ious else None,
            "mean_center_error_on_gt":sum(center_errors)/len(center_errors) if center_errors else None,
            "tp":tp,"fp":fp,"fn":fn,"n_gt":tp+fn}

def evaluate(records, bootstrap=2000, seed=2026, threshold=0.5, iou_threshold=0.5):
    if bootstrap<100: raise ValueError("Use at least 100 bootstrap replicates for interval estimation")
    if not 0<=threshold<=1 or not 0<=iou_threshold<=1:
        raise ValueError("presence and IoU thresholds must be in [0,1]")
    by_class=defaultdict(list); seen=set()
    for row in records:
        if row["class"] not in DEFAULT_CLASSES:
            raise ValueError(f"unknown semantic class: {row['class']}")
        key=(row["image_id"],row["class"])
        if key in seen: raise ValueError(f"duplicate image/class record: {key}")
        seen.add(key); by_class[row["class"]].append(row)
    image_ids=sorted({r["image_id"] for r in records})
    if len(image_ids)<2: raise ValueError("At least two independent image IDs are required for bootstrap CIs")
    rng=random.Random(seed); report={"n_images":len(image_ids),"n_image_class_records":len(records),
        "presence_threshold":threshold,"iou_threshold":iou_threshold,"bootstrap_replicates":bootstrap,"classes":{}}
    for cls,rows in sorted(by_class.items()):
        point=_metrics(rows,threshold,iou_threshold)
        by_image=defaultdict(list)
        for row in rows: by_image[row["image_id"]].append(row)
        samples={k:[] for k in ("precision","recall","f1","mean_iou_on_gt","mean_center_error_on_gt")}
        available=sorted(by_image)
        if len(available) >= 2:
            for _ in range(bootstrap):
                picked=[rng.choice(available) for _ in range(len(available))]
                sample_rows=[r for image_id in picked for r in by_image[image_id]]
                m=_metrics(sample_rows,threshold,iou_threshold)
                for key in samples:
                    if m[key] is not None: samples[key].append(m[key])
        intervals={}
        for key,values in samples.items():
            if len(available) < 2 or not values: intervals[key]=None; continue
            values.sort()
            lo=values[int(0.025*(len(values)-1))]
            hi=values[int(0.975*(len(values)-1))]
            intervals[key]=[lo,hi]
        report["classes"][cls]={**point,"bootstrap_95ci":intervals,"n_images":len(available)}
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--bootstrap",type=int,default=2000)
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--presence-threshold",type=float,default=0.5)
    ap.add_argument("--iou-threshold",type=float,default=0.5)
    args=ap.parse_args()
    records=[]
    with open(args.predictions,encoding="utf-8") as stream:
        for line_no,line in enumerate(stream,1):
            if not line.strip(): continue
            row=json.loads(line)
            for key in ("image_id","class","gt","pred","presence_score"):
                if key not in row: raise ValueError(f"line {line_no}: missing {key}")
            validate_box(row["gt"],"gt"); validate_box(row["pred"],"pred")
            score=row["presence_score"]
            if not isinstance(score,(int,float)) or not 0<=score<=1: raise ValueError(f"line {line_no}: presence_score must be in [0,1]")
            records.append(row)
    if not records: raise SystemExit("No prediction records found")
    report=evaluate(records,args.bootstrap,args.seed,args.presence_threshold,args.iou_threshold)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
