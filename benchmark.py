"""Прогон идентичных тестовых входов через OpenRouter. Python 3.10+."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import socket
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from context_search import ROOT, load_materials
from pipeline import prepare, parse_result, shape_check, judge, smoke_result, render_draft

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def append_jsonl(path, obj):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()

def read_env(key_name="OPENROUTER_API_KEY"):
    """Только объявленный ключ OpenRouter из переменной или .env, без печати."""
    key = os.environ.get(key_name, "")
    if not key and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
            k, eq, v = line.strip().partition("=")
            if eq and k.strip() == key_name:
                key = v.strip().strip('"').strip("'")
                break
    if not key:
        raise SystemExit(f"{key_name} не задан. Создайте локальный .env из .env.example. Для проверки без ключа: python benchmark.py --mode smoke")
    return key

def safe_error(value, key):
    """Не сохраняем headers, ключ или полный исходный exception dump."""
    s = str(value).replace(key, "[REDACTED]") if key else str(value)
    return s.replace("\n", " ")[:400]

def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return value
    return None

def usage_fields(usage, rub_per_credit):
    usage = usage if isinstance(usage, dict) else {}
    p = number(usage.get("prompt_tokens"))
    c = number(usage.get("completion_tokens"))
    details = usage.get("prompt_tokens_details") or {}
    out_details = usage.get("completion_tokens_details") or {}
    credits = number(usage.get("cost"))
    return {
        "input_tokens": p, "output_tokens": c,
        "total_tokens": p+c if p is not None and c is not None else None,
        "cached_read_tokens": number(details.get("cached_tokens")),
        "cache_write_tokens": number(details.get("cache_write_tokens")),
        "reasoning_tokens": number(out_details.get("reasoning_tokens")),
        "reported_cost_credits": credits,
        "rub_per_credit": rub_per_credit,
        "billed_api_rub": credits * rub_per_credit if credits is not None else None
    }

def tariff_cost(fields, model):
    """Проверочный расчёт, не подмена списания. Cache read/write — подмножество input."""
    p, c = fields["input_tokens"], fields["output_tokens"]
    if p is None or c is None or model.get("input_per_m_rub") is None or model.get("output_per_m_rub") is None:
        return None
    r, w = fields["cached_read_tokens"], fields["cache_write_tokens"]
    # Отсутствие breakdown не доказывает наличие/отсутствие кэша.
    # Если usage сообщает цену, используем её. Расчёт ниже помечен как no-breakdown estimate.
    r, w = r or 0, w or 0
    if r + w > p:
        return None
    pr = model.get("cache_read_per_m_rub")
    pw = model.get("cache_write_per_m_rub")
    # Неизвестный тариф ненулевого кэша — не делаем предположений.
    if (r and pr is None) or (w and pw is None):
        return None
    return ((p-r-w)*model["input_per_m_rub"] + r*(pr or 0) + w*(pw or 0) + c*model["output_per_m_rub"])/1_000_000

def call_api(model, settings, messages, key):
    payload = {
        "model": model["id"], "messages": messages,
        "temperature": settings["temperature"], "max_tokens": settings["max_tokens"],
        "stream": False,
    }
    if settings.get("gateway", "openrouter") == "openrouter":
        payload["service_tier"] = "default"
        payload["provider"] = {"only": [model["provider_slug"]], "order": [model["provider_slug"]], "allow_fallbacks": False}
    if model.get("reasoning"):
        payload["reasoning"] = model["reasoning"]
    req = urllib.request.Request(settings["api_base"], data=json.dumps(payload,ensure_ascii=False).encode("utf-8"),
        headers={"Authorization":f"Bearer {key}","Content-Type":"application/json","X-Title":"Checkpoint 3 education"}, method="POST")
    start = time.perf_counter()
    status, error, retryable, data = None, None, False, {}
    try:
        with urllib.request.urlopen(req, timeout=settings["timeout_s"]) as response:
            status = response.status
            data = json.loads(response.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("response_not_object")
    except urllib.error.HTTPError as exc:
        status = exc.code
        retryable = status in (408, 429, 500, 502, 503, 504)
        try:
            data = json.loads(exc.read().decode("utf-8"))
            if not isinstance(data, dict): data = {}
        except Exception:
            data = {}
        error = f"HTTP_{status}"
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        error, retryable = "network_or_timeout:" + safe_error(exc, key), True
    except (ValueError, OSError) as exc:
        error, retryable = "response_error:" + safe_error(exc, key), True
    fields = usage_fields(data.get("usage"), settings["rub_per_credit"])
    if data.get("error") and not error:
        error = "provider_error"
        retryable = True
    choices = data.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0],dict) else {}
    msg = choice.get("message") or {}
    content = msg.get("content") if isinstance(msg,dict) else None
    if not error and not isinstance(content,str):
        error, retryable = "missing_content", True
    actual_provider = data.get("provider")
    # A fallback is disallowed in request, and explicitly flagged if provider differs.
    if settings.get("gateway", "openrouter") == "openrouter" and isinstance(actual_provider,str) and model["provider"].casefold() not in actual_provider.casefold():
        error, retryable = "unexpected_provider", False
    raw_tariff = tariff_cost(fields, model)
    bill = fields["billed_api_rub"]
    # Prefer billed; only a tariff estimate when provider actual identity and usage confirm pricing.
    # Missing charge remains unknown; never quietly substitute zero or estimate in actual cost.
    entry = {
        "http_status":status, "api_duration_s":time.perf_counter()-start,
        "requested_provider":model["provider"], "actual_provider":actual_provider,
        "requested_model":model["id"], "returned_model":data.get("model"),
        "generation_id":data.get("id"), "finish_reason":choice.get("finish_reason"),
        "error":error, "retryable":retryable, "usage_tokens":{k:v for k,v in (data.get("usage") or {}).items() if k in ("prompt_tokens","completion_tokens","total_tokens","prompt_tokens_details","completion_tokens_details","is_byok")},
        **fields,
        "tariff_check_rub":raw_tariff, "cost_source":"usage.cost × rub_per_credit" if bill is not None else "missing",
        "input_breakdown_reported":fields["cached_read_tokens"] is not None or fields["cache_write_tokens"] is not None,
    }
    return content, entry

def total_complete(values):
    return sum(values) if all(v is not None for v in values) else None

def run_case(case, model, settings, materials, mode, key, run_id, rep, sink):
    start = time.perf_counter()
    started_at = utcnow()
    ctx, messages = prepare(case["request"], materials)
    search_s = time.perf_counter()-start
    result, attempts, technical_error = None, [], None
    if mode == "smoke":
        result = smoke_result(ctx)
    else:
        for i in range(1, settings["max_attempts"]+1):
            call_started_at=utcnow()
            content, call = call_api(model, settings, messages, key)
            call.update({"run_id":run_id,"case_id":case["id"],"model_key":model["key"],"repeat":rep,"attempt":i,"started_at":call_started_at})
            if not call["error"]:
                try:
                    candidate = parse_result(content)
                    ok, why, _ = shape_check(candidate, ctx)
                    if not ok: raise ValueError(why)
                    result = candidate
                except (ValueError,TypeError) as exc:
                    call["error"] = f"invalid_result:{safe_error(exc, key)}"
                    call["retryable"] = True
            # Do not store hidden reasoning or any headers; save only public output on success.
            attempts.append(call)
            append_jsonl(sink, call)
            if result is not None:
                technical_error = None
                break
            technical_error = call["error"]
            if not call["retryable"] or i == settings["max_attempts"]:
                break
            time.sleep(settings["retry_delay_s"] * 2**(i-1))
    if result is None:
        solved, why, used = False, technical_error or "no_result", []
        status="error"
    else:
        solved, why, used = judge(case,ctx,result)
        status="solved" if solved else "not_solved"
    total_in = total_complete([a["input_tokens"] for a in attempts]) if attempts else None
    total_out = total_complete([a["output_tokens"] for a in attempts]) if attempts else None
    total_api = total_complete([a["billed_api_rub"] for a in attempts]) if attempts else None
    known_sum = sum(a["billed_api_rub"] for a in attempts if a["billed_api_rub"] is not None)
    draft = render_draft(result) if result else ""
    elapsed = time.perf_counter()-start
    return {
        "mode":mode, "run_id":run_id, "case_id":case["id"],"category":case["category"],
        "model_key":model["key"], "model_id":model["id"], "requested_provider":model["provider"],
        "actual_providers":sorted({str(a["actual_provider"]) for a in attempts if a["actual_provider"]}),
        "returned_models":sorted({str(a["returned_model"]) for a in attempts if a["returned_model"]}),
        "repeat":rep,"started_at_utc":started_at,"status":status,"solved":solved,
        "outcome":result.get("status") if result else None,"expected_outcome":case["expected_status"],
        "reason":why,"search_status":ctx["status"],"found_ids":[d["id"] for d in ctx["documents"]],
        "used_ids":used,"duration_s":elapsed,"search_duration_s":search_s,
        "calls":len(attempts),"failed_calls":sum(bool(a["error"]) for a in attempts),
        "input_tokens":total_in,"output_tokens":total_out,
        "total_tokens":total_in+total_out if total_in is not None and total_out is not None else None,
        "api_cost_rub":total_api,"known_cost_rub":known_sum if attempts else None,
        "missing_cost_calls":sum(a["billed_api_rub"] is None for a in attempts),
        "missing_usage_calls":sum(a["input_tokens"] is None or a["output_tokens"] is None for a in attempts),
        "result":result,"draft_text":draft
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["api","smoke"],default="api")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--models",nargs="+",help="Модель по ключу из config/models.json")
    p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--gateway", choices=["openrouter", "disputa"], default="openrouter")
    args=p.parse_args()
    if args.repeats<1: p.error("repeats must be >= 1")
    settings_path = "config/models_disputa.json" if args.gateway == "disputa" else "config/models.json"
    settings=read_json(ROOT/settings_path)
    econ=read_json(ROOT/"config/economics.json")
    if args.gateway == "disputa":
        econ.update(credit_fee_fraction=0, credit_min_fee_rub=0)
    cases=read_json(ROOT/"tests/cases.json")
    selected=[m for m in settings["models"] if not args.models or m["key"] in args.models]
    if not selected or (args.models and set(args.models)!={m["key"] for m in selected}): p.error("Неизвестный ключ модели")
    key=read_env(settings.get("key_env", "OPENROUTER_API_KEY")) if args.mode=="api" else ""
    out=args.out or ROOT/"results"/("api" if args.mode=="api" else "smoke")
    out.mkdir(parents=True,exist_ok=True)
    for name in ("runs.jsonl","calls.jsonl"):
        if (out/name).exists(): p.error(f"{out/name} уже существует. Укажите новый --out, чтобы не перезаписать журнал.")
        (out/name).touch()
    job=uuid.uuid4().hex[:12]
    meta={"job_id":job,"mode":args.mode,"date_utc":utcnow(),"repeats":args.repeats,
          "cases":len(cases),"requested_runs":len(cases)*args.repeats*len(selected),
          "seed":args.seed,"settings":settings,"economics_snapshot":econ,"selected_models":[m["key"] for m in selected],
          "file_sha256":{name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                         for name in ("benchmark.py","pipeline.py","context_search.py","data/materials.json","tests/cases.json",settings_path,"config/economics.json")}}
    (out/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    mats=load_materials()
    # Interleaving models, cases and repeats avoids confounding by changing API load.
    jobs=[(rep,case,model) for rep in range(1,args.repeats+1) for case in cases for model in selected]
    random.Random(args.seed).shuffle(jobs)
    for i,(rep,case,model) in enumerate(jobs,1):
        rid=f"{job}-{model['key']}-{case['id']}-r{rep}"
        run=run_case(case,model,settings,mats,args.mode,key,rid,rep,out/"calls.jsonl")
        append_jsonl(out/"runs.jsonl",run)
        print(f"[{i}/{len(jobs)}] {model['key']} {case['id']} r{rep} {run['status']} {run['duration_s']:.3f}s calls={run['calls']}",flush=True)
    print("Готово:",out)

if __name__=="__main__":
    main()
