"""Агрегация фактического журнала по всем запускам, включая ошибки."""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from context_search import ROOT

def load_lines(path):
    if not path.exists(): return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def quantile(values,p):
    """Линейная интерполяция type 7: h=(n-1)*p; положение 0-based."""
    vals=sorted(x for x in values if x is not None)
    if not vals: return None
    h=(len(vals)-1)*p
    lo, hi=math.floor(h), math.ceil(h)
    return vals[lo]+(h-lo)*(vals[hi]-vals[lo])

METRICS = ["duration_s","input_tokens","output_tokens","total_tokens"]

def summarize(runs, model_keys):
    summary, quantiles=[],[]
    for key in model_keys:
        rows=[x for x in runs if x["model_key"]==key]
        n=len(rows); solved=sum(x["solved"] for x in rows)
        modes=sorted(set(x["mode"] for x in rows))
        missing_cost=sum(x.get("api_cost_rub") is None for x in rows)
        missing_usage=sum(x.get("total_tokens") is None for x in rows)
        known_cost=sum(x.get("known_cost_rub") or 0 for x in rows) if n and modes==["api"] else None
        cost=sum(x["api_cost_rub"] for x in rows) if n and not missing_cost and modes==["api"] else None
        summary.append({"model_key":key,"mode":",".join(modes) or "no_runs","runs":n,"solved":solved,
            "not_solved":sum(x["status"]=="not_solved" for x in rows),"technical_errors":sum(x["status"]=="error" for x in rows),
            "runs_with_missing_cost":missing_cost,"runs_with_missing_tokens":missing_usage,
            "calls":sum(x["calls"] for x in rows),"failed_calls":sum(x["failed_calls"] for x in rows),
            "missing_cost_calls":sum(x["missing_cost_calls"] for x in rows),"missing_usage_calls":sum(x["missing_usage_calls"] for x in rows),
            "known_api_cost_rub_lower_bound":known_cost,"total_api_cost_rub":cost,
            "api_cost_per_solved_rub":cost/solved if cost is not None and solved else None})
        for metric in METRICS:
            vals=[x.get(metric) for x in rows]
            quantiles.append({"model_key":key,"mode":",".join(modes) or "no_runs","metric":metric,
                "n_all":n,"n_measured":sum(x is not None for x in vals),"n_missing":sum(x is None for x in vals),
                "p50":quantile(vals,.5),"p90":quantile(vals,.9),"p95":quantile(vals,.95)})
    return summary,quantiles

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=ROOT/"results/api")
    args=p.parse_args()
    d=args.dir
    runs=load_lines(d/"runs.jsonl"); calls=load_lines(d/"calls.jsonl")
    if len({r["run_id"] for r in runs})!=len(runs): raise SystemExit("Duplicate run_id")
    if len({(c["run_id"],c["attempt"]) for c in calls})!=len(calls): raise SystemExit("Duplicate API call")
    if runs and len({r["mode"] for r in runs})!=1: raise SystemExit("Modes must not be mixed")
    metadata=d/"metadata.json"
    if metadata.exists():
        keys=json.loads(metadata.read_text(encoding="utf-8"))["selected_models"]
    else:
        keys=[m["key"] for m in json.loads((ROOT/"config/models.json").read_text(encoding="utf-8"))["models"]]
    summary,q=summarize(runs,keys)
    write_csv(d/"model_summary.csv",summary)
    write_csv(d/"quantiles.csv",q)
    write_csv(d/"runs.csv",runs,["mode","run_id","case_id","category","model_key","model_id","requested_provider","actual_providers","returned_models","repeat","started_at_utc","status","solved","outcome","reason","search_status","found_ids","used_ids","duration_s","search_duration_s","calls","failed_calls","input_tokens","output_tokens","total_tokens","api_cost_rub","known_cost_rub","missing_cost_calls","missing_usage_calls"])
    write_csv(d/"calls.csv",calls,["run_id","case_id","model_key","repeat","attempt","started_at","requested_model","returned_model","requested_provider","actual_provider","generation_id","http_status","api_duration_s","error","retryable","finish_reason","input_tokens","output_tokens","total_tokens","cached_read_tokens","cache_write_tokens","reasoning_tokens","reported_cost_credits","rub_per_credit","billed_api_rub","tariff_check_rub","cost_source","input_breakdown_reported","usage_tokens"])
    write_csv(d/"errors_and_missing.csv",[x for x in runs if x["status"]!="solved" or x["missing_cost_calls"] or x["missing_usage_calls"]],
       ["run_id","case_id","model_key","mode","status","reason","calls","failed_calls","missing_cost_calls","missing_usage_calls","api_cost_rub","known_cost_rub"])
    orphan=[c for c in calls if c["run_id"] not in {r["run_id"] for r in runs}]
    write_csv(d/"orphan_calls.csv",orphan,["run_id","case_id","model_key","attempt","generation_id","billed_api_rub","error"])
    # A partial run caused by Ctrl-C has a paid orphan; never silently treat as complete.
    (d/"journal_check.txt").write_text(f"runs={len(runs)}; calls={len(calls)}; orphan_calls={len(orphan)}\n",encoding="utf-8")
    if runs:
        for s in summary: print(s)
    else: print("Фактических запусков нет; записаны таблицы с n=0, без вымышленных значений.")
    if orphan: print("ВНИМАНИЕ: найдены незавершённые запуски. Экономику фактического набора не рассчитывать до их учёта.")

if __name__=="__main__":
    main()
