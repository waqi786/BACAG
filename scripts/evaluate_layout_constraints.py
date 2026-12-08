#!/usr/bin/env python3
"""Export per-query spatial constraint, missing-region, and text-overflow metrics."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from bacag.evaluation import layout_constraint_violations

DEFAULT_REQUIRED=("product","logo","headline","body_copy","call_to_action")
DEFAULT_TEXT=("headline","body_copy","price","call_to_action")
PROTECTED=(("product","headline"),("product","body_copy"),("product","price"),("product","call_to_action"))

def evaluate_record(row,safe_margin=.03,max_overlap=.05):
    regions=row.get("regions",{})
    if not isinstance(regions,dict): raise ValueError("regions must be an object")
    required=list(row.get("required_regions",DEFAULT_REQUIRED))
    required_text=list(row.get("required_text_fields",DEFAULT_TEXT))
    missing=[name for name in required if regions.get(name) is None]
    present={name:box for name,box in regions.items() if box is not None}
    violations=layout_constraint_violations(present,safe_margin=safe_margin,max_overlap=max_overlap,
                                             protected_pairs=PROTECTED)
    safe_checks=len(present)
    safe_bad=sum(x["type"]=="safe_margin" for x in violations)
    applicable_pairs=[(a,b) for a,b in PROTECTED if a in present and b in present]
    overlap_bad=sum(x["type"]=="protected_overlap" for x in violations)
    text_overflow=row.get("text_overflow",{})
    if not isinstance(text_overflow,dict): raise ValueError("text_overflow must be an object")
    overflow_bad=sum(bool(text_overflow.get(name,False)) for name in required_text)
    total_checks=safe_checks+len(applicable_pairs)+len(missing)+len(required_text)
    total_bad=safe_bad+overlap_bad+len(missing)+overflow_bad
    return {
      "layout_constraint_violation_count":total_bad,
      "layout_constraint_violation_rate":total_bad/max(1,total_checks),
      "safe_margin_violation_rate":safe_bad/max(1,safe_checks),
      "product_text_overlap_rate":overlap_bad/max(1,len(applicable_pairs)),
      "missing_region_rate":len(missing)/max(1,len(required)),
      "text_overflow_rate":overflow_bad/max(1,len(required_text)),
      "missing_regions":missing,
      "violations":violations,
      "text_overflow_fields":[name for name in required_text if text_overflow.get(name,False)],
      "n_constraint_checks":total_checks
    }

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",required=True)
    ap.add_argument("--output-jsonl",required=True)
    ap.add_argument("--summary",required=True)
    ap.add_argument("--safe-margin",type=float,default=.03)
    ap.add_argument("--max-overlap",type=float,default=.05)
    args=ap.parse_args()
    rows=[]; output=[]
    for line_no,line in enumerate(Path(args.predictions).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        for key in ("query_id","cluster_id","method","regions"):
            if key not in row: raise ValueError(f"line {line_no}: missing {key}")
        metrics=evaluate_record(row,args.safe_margin,args.max_overlap)
        rows.append(metrics)
        for metric in ("layout_constraint_violation_count","layout_constraint_violation_rate",
                       "safe_margin_violation_rate","product_text_overlap_rate",
                       "missing_region_rate","text_overflow_rate"):
            output.append({"query_id":str(row["query_id"]),"cluster_id":str(row["cluster_id"]),
                           "method":str(row["method"]),"metric":metric,"value":metrics[metric]})
    if not rows: raise SystemExit("No layout prediction records")
    out=Path(args.output_jsonl); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(json.dumps(x)+"\n" for x in output),encoding="utf-8")
    summary={"n_queries":len(rows),"metric_records":len(output),
      "mean_constraint_violation_rate":sum(x["layout_constraint_violation_rate"] for x in rows)/len(rows),
      "mean_product_text_overlap_rate":sum(x["product_text_overlap_rate"] for x in rows)/len(rows),
      "mean_missing_region_rate":sum(x["missing_region_rate"] for x in rows)/len(rows),
      "mean_text_overflow_rate":sum(x["text_overflow_rate"] for x in rows)/len(rows),
      "note":"Per-query outcomes; compare methods on identical query IDs and claim-appropriate clusters."}
    Path(args.summary).parent.mkdir(parents=True,exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
