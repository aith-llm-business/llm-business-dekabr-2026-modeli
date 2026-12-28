"""Сценарный расчёт или перерасчёт фактического журнала; модель расходов в RUB."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from statistics import mean
from context_search import ROOT, load_materials
from pipeline import prepare
from benchmark import read_json
from summarize import quantile, write_csv, load_lines, summarize

def fee_fraction(e):
    # Распределяем комиссию покупки кредитов по их потреблению: не двойной счёт cash topup.
    return max(e["credit_fee_fraction"], e["credit_min_fee_rub"]/e["credit_purchase_rub"])

def scenario_data(models,e):
    """НЕ журнал API: расчёт на основе предъявляемого промпта и явно заданных допущений."""
    cases=read_json(ROOT/"tests/cases.json"); materials=load_materials(); rows=[]
    for case in cases:
        ctx,messages=prepare(case["request"],materials)
        chars=sum(len(m["content"]) for m in messages)
        expected_success=(ctx["status"]==case["expected_status"] and set(case["expected_ids"])<=
                          {d["id"] for d in ctx["documents"]} and not set(case["forbidden_ids"])&
                          {d["id"] for d in ctx["documents"]})
        for model in models:
            p=math.ceil(chars/e["scenario_chars_per_token"])+12  # оценка обвязки сообщений
            out=(e["scenario_draft_output_tokens"] if ctx["status"]=="ok" else e["scenario_brief_output_tokens"])
            reasoning=round(model["reasoning_tokens_estimate"]*e["scenario_reasoning_tokens_multiplier"])
            c=out+reasoning
            a=e["scenario_calls_per_run"]
            api=(p*model["input_per_m_rub"]+c*model["output_per_m_rub"])/1_000_000*a
            t=(model["ttft_s"]+c/model["decode_tok_s"]+e["scenario_api_overhead_s_per_attempt"])*a
            # Expected backoff for extra paid attempts, separate from service computation.
            t+=(a-1)*2
            rows.append({"data_type":"SCENARIO_NOT_MEASURED","case_id":case["id"],"model_key":model["key"],
                "retrieval_status":ctx["status"],"found_ids": [d["id"] for d in ctx["documents"]],
                "optimistic_solved":expected_success,"prompt_chars":chars,
                "estimated_input_per_attempt":p,"estimated_visible_output_per_attempt":out,
                "estimated_reasoning_per_attempt":reasoning,"estimated_output_per_attempt":c,
                "expected_calls_per_run":a,"estimated_input_per_run":p*a,"estimated_output_per_run":c*a,
                "estimated_total_per_run":(p+c)*a,
                "estimated_time_s":t,"estimated_api_cost_rub":api})
    return rows

def scenario_aggregates(rows,models,e):
    summaries,quantiles=[],[]
    for m in models:
        r=[x for x in rows if x["model_key"]==m["key"]]; n=len(r); solved=sum(x["optimistic_solved"] for x in r)
        raw=sum(x["estimated_api_cost_rub"] for x in r)
        fee=raw*fee_fraction(e)
        ext=n*e["external_per_run_rub"]
        cost=raw+fee+ext
        summaries.append({"dataset":"SCENARIO_NOT_MEASURED","model_key":m["key"],"model":m["name"],"provider":m["provider"],
                          "runs":n,"solved":solved,"api_cost_set_rub":raw,"credit_fee_set_rub":fee,
                          "external_cost_set_rub":ext,"cost_set_rub":cost,"variable_per_solved_rub":cost/solved if solved else None,
                          "mean_calls_per_run":mean(x["expected_calls_per_run"] for x in r),
                          "mean_input_per_run":mean(x["estimated_input_per_run"] for x in r),
                          "mean_output_per_run":mean(x["estimated_output_per_run"] for x in r),
                          "mean_time_s":mean(x["estimated_time_s"] for x in r),
                          "p95_time_s":quantile([x["estimated_time_s"] for x in r],.95)})
        for label,k in (("duration_s","estimated_time_s"),("input_tokens","estimated_input_per_run"),
                        ("output_tokens","estimated_output_per_run"),("total_tokens","estimated_total_per_run")):
            vals=[x[k] for x in r]
            quantiles.append({"dataset":"SCENARIO_NOT_MEASURED","model_key":m["key"],"metric":label,"n_cases":n,
                              "p50":quantile(vals,.5),"p90":quantile(vals,.9),"p95":quantile(vals,.95)})
    return summaries,quantiles

def actual_aggregates(runs_dir,models,e):
    runs=load_lines(runs_dir/"runs.jsonl"); calls=load_lines(runs_dir/"calls.jsonl")
    if not runs or any(r["mode"]!="api" for r in runs):
        raise SystemExit("Требуется фактический API-журнал (не smoke).")
    if len({r["run_id"] for r in runs})!=len(runs): raise SystemExit("duplicate runs")
    if len({(c["run_id"],c["attempt"]) for c in calls})!=len(calls): raise SystemExit("duplicate calls")
    if any(c["run_id"] not in {r["run_id"] for r in runs} for c in calls):
        raise SystemExit("Незавершённые запуски: учтите оплаченные orphan calls до пересчёта.")
    meta=read_json(runs_dir/"metadata.json")
    # Preserve apples-to-apples: require every model with same planned cases/repeats.
    if meta.get("requested_runs")!=len(runs):
        raise SystemExit("Журнал неполный: ожидалось больше запусков.")
    groups=[sorted((r["case_id"],r["repeat"]) for r in runs if r["model_key"]==m["key"]) for m in models]
    if any(not g or g!=groups[0] for g in groups): raise SystemExit("Наборы моделей должны совпадать.")
    for run in runs:
        attempts=[c for c in calls if c["run_id"]==run["run_id"]]
        if len(attempts)!=run["calls"]: raise SystemExit("Журнал вызовов не совпадает с runs.jsonl")
        for k1,k2 in (("input_tokens","input_tokens"),("output_tokens","output_tokens"),("api_cost_rub","billed_api_rub")):
            values=[a.get(k2) for a in attempts]
            computed=sum(values) if values and all(v is not None for v in values) else None
            stored=run.get(k1)
            if computed is None and stored is None: continue
            if computed is None or stored is None or not math.isclose(computed,stored,rel_tol=1e-9,abs_tol=1e-12):
                raise SystemExit("Несогласованные итоги вызовов: "+run["run_id"])
    summaries,quantiles=summarize(runs,[m["key"] for m in models]); out=[]
    for m,s in zip(models,summaries):
        subset=[r for r in runs if r["model_key"]==m["key"]]
        n,solved=s["runs"],s["solved"]
        raw=s["total_api_cost_rub"]
        fee=raw*fee_fraction(e) if raw is not None else None
        ext=n*e["external_per_run_rub"]
        cost=raw+fee+ext if raw is not None else None
        out.append({"dataset":"ACTUAL_API","model_key":m["key"],"model":m["name"],"provider":m["provider"],"runs":n,
                    "solved":solved,"api_cost_set_rub":raw,"credit_fee_set_rub":fee,"external_cost_set_rub":ext,
                    "cost_set_rub":cost,"variable_per_solved_rub":cost/solved if cost is not None and solved else None,
                    "mean_calls_per_run":mean(x["calls"] for x in subset),
                    "mean_input_per_run":mean(x["input_tokens"] for x in subset) if all(x["input_tokens"] is not None for x in subset) else None,
                    "mean_output_per_run":mean(x["output_tokens"] for x in subset) if all(x["output_tokens"] is not None for x in subset) else None,
                    "mean_time_s":mean(x["duration_s"] for x in subset),
                    "p95_time_s":quantile([x["duration_s"] for x in subset],.95),
                    "known_api_cost_lower_bound":s["known_api_cost_rub_lower_bound"],"runs_missing_cost":s["runs_with_missing_cost"]})
    return out,quantiles

def local_cost(oss,e):
    """Те же средние входы, выходы, число попыток и доля решения; оценка, не замер сервера."""
    n,solved=oss["runs"],oss["solved"]
    if not solved or oss["mean_input_per_run"] is None or oss["mean_output_per_run"] is None: return None
    y=solved/n
    service=oss["mean_input_per_run"]/e["local_prefill_tok_s"]+oss["mean_output_per_run"]/e["local_decode_tok_s"]+oss["mean_calls_per_run"]*e["local_overhead_s_per_attempt"]
    solved_capacity=math.floor(e["work_days_month"]*e["work_hours_day"]*3600*e["target_peak_utilization"]/e["peak_factor"]/service*y)
    depreciation=e["server_price_rub"]/e["lifetime_months"]
    idle=e["idle_kw"]*e["server_on_hours_month"]*e["electricity_rub_kwh"]
    fixed=depreciation+idle+e["space_month_rub"]+e["maintenance_month_rub"]+e["external_fixed_month_rub"]
    electricity=(e["active_kw"]-e["idle_kw"])*e["electricity_rub_kwh"]*service/3600/y
    variable=electricity+e["external_per_run_rub"]/y
    return {"model_key":"gpt_oss_20b_local","solved_rate":y,"service_seconds_per_run":service,"mean_calls_per_run":oss["mean_calls_per_run"],
            "mean_input_tokens_per_run":oss["mean_input_per_run"],"mean_output_tokens_per_run":oss["mean_output_per_run"],
            "capacity_solved_month":solved_capacity,"depreciation_month_rub":depreciation,"idle_electricity_month_rub":idle,
            "placement_month_rub":e["space_month_rub"],"maintenance_month_rub":e["maintenance_month_rub"],
            "external_fixed_month_rub":e["external_fixed_month_rub"],"fixed_month_rub":fixed,
            "electricity_variable_per_solved_rub":electricity,"external_variable_per_solved_rub":e["external_per_run_rub"]/y,
            "variable_per_solved_rub":variable,"work_hours":e["work_days_month"]*e["work_hours_day"],
            "server_on_hours":e["server_on_hours_month"],"peak_factor":e["peak_factor"],"target_peak_utilization":e["target_peak_utilization"]}

def compare(aggregates,local,e):
    api_fixed=e["api_fixed_month_rub"]+e["external_fixed_month_rub"]; N=e["expected_solved_month"]
    months=[]
    for a in aggregates:
        v=a["variable_per_solved_rub"]
        months.append({"model_key":a["model_key"],"model":a["model"],"provider":a["provider"],"dataset":a["dataset"],
           "solved_month":N,"fixed_month_rub":api_fixed,"variable_per_solved_rub":v,
           "total_month_rub":api_fixed+N*v if v is not None else None,
           "full_per_solved_rub":(api_fixed+N*v)/N if v is not None and N else None,"capacity_solved_month":None})
    if local:
        v=local["variable_per_solved_rub"]; f=local["fixed_month_rub"]; cap=local["capacity_solved_month"]
        months.append({"model_key":"gpt_oss_20b_local","model":"gpt-oss-20b (свой RTX 5090)","provider":"Собственное оборудование","dataset":"LOCAL_ESTIMATE",
             "solved_month":N,"fixed_month_rub":f,"variable_per_solved_rub":v,
             "total_month_rub":f+N*v if N<=cap else None,
             "full_per_solved_rub":(f+N*v)/N if N and N<=cap else None,"capacity_solved_month":cap})
    comparisons=[]
    for a in months[:-1] if local else months:
        if not local or a["variable_per_solved_rub"] is None: continue
        slope=a["variable_per_solved_rub"]-local["variable_per_solved_rub"]
        f_delta=local["fixed_month_rub"]-a["fixed_month_rub"]
        # Linear costs. Evaluate inequality over integer N>=1 and feasible cap.
        root=f_delta/slope if abs(slope)>1e-15 else None
        cap=local["capacity_solved_month"]
        lower,upper=1,cap
        if abs(slope)<=1e-15:
            if f_delta>=0: lower=cap+1
        elif slope>0:
            lower=max(lower,math.floor(root)+1)
        else:
            upper=min(upper,math.ceil(root)-1)
        feasible=lower<=upper
        comparisons.append({"api_model_key":a["model_key"],"api_variable_per_solved_rub":a["variable_per_solved_rub"],
                            "local_variable_per_solved_rub":local["variable_per_solved_rub"],
                            "theoretical_intersection_solved_month":root if root is not None and root>=0 else None,
                            "intersection_within_capacity":root is not None and 0<=root<=cap,
                            "server_cheaper_from":lower if feasible else None,"server_cheaper_to":upper if feasible else None,
                            "capacity_solved_month":cap,
                            "conclusion":"server_cheaper_in_range" if feasible else "no_server_savings_within_capacity"})
    return months,comparisons

def make_graph(monthly,comparisons,e,out,label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    N=e["expected_solved_month"]
    local=next((x for x in monthly if x["model_key"]=="gpt_oss_20b_local"),None)
    api=[x for x in monthly if x["model_key"]!="gpt_oss_20b_local" and x["variable_per_solved_rub"] is not None]
    if not local or not api: return
    cap=local["capacity_solved_month"]; xmax=max(cap*1.10,N*1.12,1000)
    colors=["#34699a","#319276","#bc6a2d"]
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#253445","xtick.color":"#253445","ytick.color":"#253445"})
    fig,ax=plt.subplots(figsize=(12,7.2),dpi=180)
    ax.set_facecolor("#fbfcfe"); fig.patch.set_facecolor("white")
    fmt=FuncFormatter(lambda x,_: f"{x:,.0f}".replace(","," "))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f"{y:,.0f}".replace(","," ")+" ₽"))
    for i,a in enumerate(api):
        ax.plot([0,xmax],[a["fixed_month_rub"],a["fixed_month_rub"]+xmax*a["variable_per_solved_rub"]],
                lw=2.6,color=colors[i%len(colors)],label=a["model"].split(" (")[0]+" / API")
    lf,lv=local["fixed_month_rub"],local["variable_per_solved_rub"]
    ax.plot([0,cap],[lf,lf+cap*lv],color="#a23e49",lw=3.2,label="gpt-oss-20b / сервер")
    ax.scatter([cap],[lf+cap*lv],s=50,color="#a23e49",zorder=5)
    ax.axvline(cap,color="#a23e49",ls="--",lw=1.4)
    ax.axvline(N,color="#334155",ls=":",lw=1.6)
    ax.annotate(f"Предел: {cap:,}".replace(","," "),xy=(cap,lf+cap*lv),xytext=(-12,14),
                textcoords="offset points",ha="right",color="#a23e49",fontsize=10)
    ax.annotate(f"Пилот: {N}",xy=(N,0),xytext=(10,30),textcoords="offset points",color="#334155",fontsize=10)
    for c in comparisons:
        if c["intersection_within_capacity"]:
            x=c["theoretical_intersection_solved_month"]; y=lf+lv*x
            ax.scatter([x],[y],marker="D",s=40,color="#202c38",zorder=6)
            ax.annotate(f"{x:,.0f}".replace(","," "),xy=(x,y),xytext=(8,16),textcoords="offset points")
    if not any(c["intersection_within_capacity"] for c in comparisons):
        ax.text(.025,.69,"В пределах мощности\nпересечений нет",transform=ax.transAxes,color="#a23e49",fontsize=12,weight="bold")
    ax.set(xlim=(0,xmax),ylim=(0,max(lf+cap*lv,max(a["fixed_month_rub"]+xmax*a["variable_per_solved_rub"] for a in api))*1.16),
           xlabel="Решённые задачи в месяц",ylabel="Полные расходы за месяц, ₽")
    ax.grid(axis="y",alpha=.18); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=10)
    # Keep the inset clear of intersections on the main axes.
    has_intersection = any(c["intersection_within_capacity"] for c in comparisons)
    api_end = [a["fixed_month_rub"] + cap*a["variable_per_solved_rub"] for a in api]
    lower_cost_indices = [i for i, value in enumerate(api_end) if value < max(api_end)*.2]
    focus = lower_cost_indices if len(lower_cost_indices) >= 2 else list(range(len(api)))
    location = "upper left" if has_intersection else "center right"
    ins=inset_axes(ax,width="44%",height="28%",loc=location,borderpad=4.2 if has_intersection else 2.2)
    for i in focus:
        a = api[i]
        ins.plot([0,cap],[a["fixed_month_rub"],api_end[i]],color=colors[i%len(colors)],lw=1.8)
    inset_title = "Более дешёвые API, ₽" if len(focus)<len(api) else "API — увеличенный масштаб, ₽"
    ins.set_title(inset_title,fontsize=9)
    ins.xaxis.set_major_formatter(fmt); ins.tick_params(labelsize=8); ins.grid(alpha=.2)
    fig.suptitle("Экономика LLM-пайплайна",fontsize=21,weight="bold",x=.09,ha="left",y=.97,color="#182637")
    fig.text(.09,.915,label,fontsize=11,color="#526477")
    fig.subplots_adjust(left=.09,right=.96,bottom=.19,top=.85)
    fig.savefig(out,bbox_inches="tight",facecolor="white"); plt.close(fig)

def generate_actual_example(runs_dir,out,e):
    runs=load_lines(runs_dir/"runs.jsonl"); calls=load_lines(runs_dir/"calls.jsonl")
    run=next((r for r in runs if r["case_id"]=="T01" and r["api_cost_rub"] is not None),None)
    if not run:
        (out/"example_cost.md").write_text("# Пример по журналу\n\nНет T01 с полными сведениями о начислениях; стоимость не подменяется оценкой.\n",encoding="utf-8")
        return
    rows=[c for c in calls if c["run_id"]==run["run_id"]]
    content=["# Фактический пример расчёта одного запуска", "",
        f"Run ID: {run['run_id']}; статус: {run['status']}; вызовов: {run['calls']}; время: {run['duration_s']:.3f} с.",
        "", "| Попытка | Input | Output (включая reasoning) | Cache read | Cache write | Начисление API, ₽ | Проверка по тарифу, ₽ |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for c in rows:
        content.append("| "+" | ".join(str(c.get(k)) if c.get(k) is not None else "нет данных" for k in ("attempt","input_tokens","output_tokens","cached_read_tokens","cache_write_tokens","billed_api_rub","tariff_check_rub"))+" |")
    raw=run["api_cost_rub"]
    content += ["",f"Сумма начислений API после пересчёта = {raw:.10f} ₽. В calls.jsonl сохранены исходное значение usage.cost и курс пересчёта. Тарифная проверка вычисляется как (обычный input × P_in + cached read × P_read + cache write × P_write + output × P_out) / 1e6.",
        "Токены reasoning уже включены в output, начисления upstream не суммируются второй раз.",
        f"Расходы с распределённой комиссией пополнения и внешними сервисами: {raw:.10f} × (1 + {fee_fraction(e):.4f}) + {e['external_per_run_rub']:.6f} = {raw*(1+fee_fraction(e))+e['external_per_run_rub']:.10f} ₽.",
        "Источник фактических начислений: calls.jsonl; причины расхождения тарифа и usage.cost проверяются по данным выбранного шлюза. При отсутствии сведений о кэше тарифная проверка ориентировочная."]
    (out/"example_cost.md").write_text("\n".join(content)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["scenario","actual"],default="scenario")
    p.add_argument("--runs-dir",type=Path,default=ROOT/"results/api")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    settings=read_json(ROOT/"config/models.json"); e=read_json(ROOT/"config/economics.json"); models=settings["models"]
    out=args.out or (ROOT/"results/scenario" if args.mode=="scenario" else args.runs_dir)
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=="scenario":
        cases=scenario_data(models,e)
        aggregates,q=scenario_aggregates(cases,models,e)
        write_csv(out/"scenario_cases.csv",cases)
    else:
        meta=read_json(args.runs_dir/"metadata.json")
        # Reuse model configuration snapshot from the run; do not silently mix versions.
        models=[m for m in meta["settings"]["models"] if m["key"] in meta["selected_models"]]
        e=meta["economics_snapshot"]
        aggregates,q=actual_aggregates(args.runs_dir,models,e)
        generate_actual_example(args.runs_dir,out,e)
    write_csv(out/"cost_summary.csv",aggregates)
    write_csv(out/"cost_quantiles.csv",q)
    local=local_cost(next(x for x in aggregates if x["model_key"]=="gpt_oss_20b"),e)
    monthly,comparisons=compare(aggregates,local,e)
    write_csv(out/"monthly_budget.csv",monthly)
    write_csv(out/"break_even.csv",comparisons,["api_model_key","api_variable_per_solved_rub","local_variable_per_solved_rub","theoretical_intersection_solved_month","intersection_within_capacity","server_cheaper_from","server_cheaper_to","capacity_solved_month","conclusion"])
    if local:
        (out/"server_model.json").write_text(json.dumps(local,ensure_ascii=False,indent=2),encoding="utf-8")
        label="Расчётный сценарий, НЕ результаты API-эксперимента" if args.mode=="scenario" else "Фактические API-затраты; собственный сервер — оценка"
        make_graph(monthly,comparisons,e,out/"cost_comparison.png",label)
        # Points for reproduction, with server line blank after capacity.
        cap=local["capacity_solved_month"]; max_n=max(cap*1.1,e["expected_solved_month"]*1.1)
        points=sorted(set([0,e["expected_solved_month"],cap]+[round(max_n*i/100) for i in range(101)]))
        table=[]
        for n in points:
            row={"solved_tasks_month":n}
            for a in monthly:
                v=a["variable_per_solved_rub"]; limit=a["capacity_solved_month"]
                row[a["model_key"]+"_rub"]=a["fixed_month_rub"]+n*v if v is not None and (limit is None or n<=limit) else None
            table.append(row)
        write_csv(out/"graph_data.csv",table)
        sens=[]
        for n in sorted(set([100,e["expected_solved_month"],1000,10000,50000,cap])):
            row={"solved_tasks_month":n}
            for a in monthly:
                v=a["variable_per_solved_rub"]; limit=a["capacity_solved_month"]
                row[a["model_key"]+"_rub"]=a["fixed_month_rub"]+n*v if v is not None and (limit is None or n<=limit) else None
            sens.append(row)
        write_csv(out/"sensitivity.csv",sens)
    if not local:
        print("Локальная ёмкость не рассчитывается: нет полных входных/выходных токенов или решённых задач gpt-oss.")
    if any(a["variable_per_solved_rub"] is None for a in aggregates):
        print("Есть пропуски стоимости или ноль решённых задач: не делайте окончательный вывод по неполным данным.")
    print(json.dumps({"mode":args.mode,"monthly":monthly,"local":local,"comparisons":comparisons},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
