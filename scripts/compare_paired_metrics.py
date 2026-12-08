#!/usr/bin/env python3
"""Paired, cluster-aware comparisons for BACAG generation metrics.

Input JSONL: {query_id, cluster_id, method, metric, value}.
The independent resampling unit is cluster_id.
"""
from __future__ import annotations
import argparse, itertools, json, math, random
from collections import defaultdict
from pathlib import Path

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def quantile(xs, q):
    ys = sorted(xs)
    if not ys: return None
    pos=(len(ys)-1)*q; lo=math.floor(pos); hi=math.ceil(pos)
    return ys[lo] if lo==hi else ys[lo]*(hi-pos)+ys[hi]*(pos-lo)

def holm_adjust(p_values):
    order=sorted(range(len(p_values)),key=lambda i:p_values[i])
    adjusted=[0.0]*len(p_values); running=0.0; m=len(p_values)
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p_values[idx]); adjusted[idx]=min(1.0,running)
    return adjusted

def _signflip_p(deltas, permutations, rng):
    observed=abs(mean(deltas)); n=len(deltas)
    if n<=16:
        values=(abs(mean([d*s for d,s in zip(deltas,ss)]))
                for ss in itertools.product((-1.0,1.0),repeat=n))
        values=list(values)
        return sum(v>=observed-1e-15 for v in values)/len(values),"exact"
    hits=0
    for _ in range(permutations):
        statistic=abs(mean([d*rng.choice((-1.0,1.0)) for d in deltas]))
        hits += statistic>=observed-1e-15
    return (hits+1)/(permutations+1),"monte_carlo"

def compare(records, baseline, candidate, direction="higher", bootstrap=5000,
            permutations=20000, seed=2026, metric_directions=None):
    if baseline == candidate: raise ValueError("baseline and candidate must be different methods")
    if direction not in {"higher","lower"}: raise ValueError("direction must be higher or lower")
    if bootstrap < 100 or permutations < 100: raise ValueError("bootstrap and permutations must be >= 100")
    table=defaultdict(dict); clusters={}
    for r in records:
        key=(str(r["query_id"]),str(r["metric"])); method=str(r["method"])
        cluster=str(r["cluster_id"]).strip()
        if not key[0].strip() or not cluster or not method.strip():
            raise ValueError("query_id, cluster_id, and method must be non-empty")
        if method in table[key]: raise ValueError(f"duplicate method/query/metric row: {key}/{method}")
        if key in clusters and clusters[key] != cluster:
            raise ValueError(f"cluster_id mismatch across paired methods for {key}")
        val=float(r["value"])
        if not math.isfinite(val): raise ValueError(f"non-finite metric value for {key}/{method}")
        table[key][method]=val; clusters[key]=cluster
    by_metric=defaultdict(list)
    for (query,metric),vals in table.items():
        if baseline not in vals or candidate not in vals: continue
        delta=vals[candidate]-vals[baseline]
        by_metric[metric].append((query,clusters[(query,metric)],delta))
    incomplete = [(query, metric) for (query, metric), vals in table.items()
                  if (baseline in vals) != (candidate in vals)]
    if incomplete:
        raise ValueError(f"incomplete paired design; missing baseline/candidate rows: {incomplete[:10]}")
    if not by_metric: raise ValueError("no paired query/metric observations for both methods")
    rng=random.Random(seed); results=[]
    metric_directions = metric_directions or {}
    for metric,rows in sorted(by_metric.items()):
        metric_direction = metric_directions.get(metric, direction)
        if metric_direction not in {"higher", "lower"}:
            raise ValueError(f"invalid direction for {metric}: {metric_direction}")
        by_cluster=defaultdict(list)
        for query,cluster,delta in rows: by_cluster[cluster].append(delta)
        names=sorted(by_cluster)
        if len(names)<2: raise ValueError(f"{metric}: at least two independent clusters required")
        if metric_direction == "lower":
            by_cluster = defaultdict(list, {c: [-v for v in vals] for c, vals in by_cluster.items()})
        cluster_deltas=[mean(by_cluster[c]) for c in names]; estimate=mean(cluster_deltas)
        boot=[]
        for _ in range(bootstrap):
            picked=[rng.choice(names) for _ in names]
            boot.append(mean([mean(by_cluster[c]) for c in picked]))
        p,test=_signflip_p(cluster_deltas,permutations,rng)
        sd=math.sqrt(sum((x-estimate)**2 for x in cluster_deltas)/(len(cluster_deltas)-1))
        min_attainable_p = min(1.0, 2.0 / (2 ** len(names)))
        warnings=[]
        if min_attainable_p > 0.05:
            warnings.append("Too few independent clusters for a two-sided exact sign-flip p-value below 0.05.")
        if len(names) < 10:
            warnings.append("Cluster-bootstrap intervals are exploratory with fewer than 10 independent clusters.")
        results.append({"metric":metric,"baseline":baseline,"candidate":candidate,
          "direction":metric_direction,"n_queries":len(rows),"n_clusters":len(names),
          "mean_paired_improvement":estimate,
          "cluster_bootstrap_95ci":[quantile(boot,.025),quantile(boot,.975)],
          "paired_cluster_sign_flip_p":p,"permutation_mode":test,
          "minimum_attainable_two_sided_p":min_attainable_p,
          "can_resolve_alpha_0_05":min_attainable_p <= 0.05,
          "warnings":warnings,
          "paired_cluster_effect_dz":estimate/sd if sd>0 else None,"cluster_delta_sd":sd})
    adjusted=holm_adjust([r["paired_cluster_sign_flip_p"] for r in results])
    for row,p_adj in zip(results,adjusted): row["holm_adjusted_p"]=p_adj
    return {"baseline":baseline,"candidate":candidate,"seed":seed,
      "bootstrap_replicates":bootstrap,"permutation_budget":permutations,
      "inference_unit":"cluster_id; equal cluster weighting",
      "interpretation":"Positive improvement favours candidate after direction normalization.",
      "comparisons":results}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True); ap.add_argument("--baseline",required=True)
    ap.add_argument("--candidate",required=True); ap.add_argument("--direction",choices=("higher","lower"),default="higher")
    ap.add_argument("--output",required=True); ap.add_argument("--bootstrap",type=int,default=5000)
    ap.add_argument("--permutations",type=int,default=20000); ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--lower-is-better",nargs="*",default=[],
                    help="Metric names such as headline_text_cer and headline_text_wer; overrides --direction.")
    args=ap.parse_args()
    if args.bootstrap<100 or args.permutations<100: raise SystemExit("Use at least 100 bootstrap and permutation replicates.")
    rows=[json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    for i,row in enumerate(rows,1):
        missing={"query_id","cluster_id","method","metric","value"}-row.keys()
        if missing: raise SystemExit(f"line {i}: missing fields {sorted(missing)}")
    report=compare(rows,args.baseline,args.candidate,args.direction,args.bootstrap,args.permutations,args.seed,
                   metric_directions={name:"lower" for name in args.lower_is_better})
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8"); print(json.dumps(report,indent=2))

if __name__=="__main__": main()
