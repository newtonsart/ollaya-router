"""Benchmark-weighted Shadow routing; legacy verified Auto remains separate."""
from .policy import EFFORTS, LEVELS, level, reasoning_requirement
from .evidence import PANELS, profile_for, SOURCE

TASK_DIM={"conversation":"conversation","writing":"writing","coding":"coding",
          "research":"research","analysis":"reasoning","action":"agentic"}

def requirements(a,cfg):
    t=cfg["confidence_threshold"]
    r,reliable=reasoning_requirement(a,t)
    tools=level(a,"tools",LEVELS["tools"],t)
    context=level(a,"context",LEVELS["context"],t)
    risk=level(a,"precision",LEVELS["precision"],t)
    # Requirements are task-dependent weights, not benchmark-derived model ratings.
    task=TASK_DIM[a["task"]["value"]]
    w={task:1.0}
    probs=a["task"].get("probabilities",{})
    for k,v in probs.items():
        if k in TASK_DIM and k!=a["task"]["value"] and v>=.25:
            w[TASK_DIM[k]]=max(w.get(TASK_DIM[k],0),v)
    if r: w["reasoning"]=max(w.get("reasoning",0),r/5)
    if tools:
        w["tools"]=tools/2
        if tools==2: w["agentic"]=max(w.get("agentic",0),.5)
    if context: w["context"]=context/2
    if risk==2 or tools==2: r=max(r,2)
    # A wider quality tolerance for simple requests avoids always picking flagship.
    tolerance=.12 if r<=1 and risk==0 else .06 if r<=2 and risk<2 else .025
    return task,w,r,tools,context,tolerance

def quality(weights,panel,measurements):
    """Same metric per dimension for all contenders; never replace missing with zero."""
    total=sum(weights.values())
    present={d:measurements[m][0] for d,m in panel.items() if m in measurements}
    coverage=sum(weights[d] for d in present)/total
    if not present: return None,coverage
    return sum(weights[d]*v for d,v in present.items())/sum(weights[d] for d in present),coverage

def choose_benchmark(a,cfg,catalog,evidence,quota_hint=None):
    if not evidence: return None
    task,weights,r,tools,context,tolerance=requirements(a,cfg)
    eligible=[]
    for m in catalog.get("models",[]):
        quota=m.get("quota")
        if quota is None and m.get("quota_scope")=="unknown":
            quota=(quota_hint or {}).get(m["provider"])
        if quota is not None and not 0<quota<=100: continue
        if m.get("native_tools",m.get("tools",0))<tools: continue
        if m.get("native_context",m.get("context",0))<context: continue
        efforts=[e for e in m.get("efforts",[]) if e in EFFORTS and EFFORTS.index(e)>=r]
        if not efforts: continue
        p=profile_for(m,evidence["profiles"])
        if not p: continue
        eligible.append((m,p,quota,efforts))
    if not eligible: return None
    # Prefer the same benchmark across most eligible models. No per-model
    # benchmark cherry-picking. Missing dimensions are explicitly reported.
    panel={}
    for d in weights:
        counts=[(sum(metric in p["base"] for _,p,_,_ in eligible),-i,metric)
                for i,metric in enumerate(PANELS[d])]
        count,_,metric=max(counts)
        if count: panel[d]=metric
    if task not in panel: return None
    candidates=[]
    for m,p,quota,efforts in eligible:
        if panel[task] not in p["base"]: continue
        score,coverage=quality(weights,panel,p["base"])
        if score is None or coverage<.65: continue
        candidates.append((m,p,quota,efforts,score,coverage))
    if not candidates: return None
    # Compare only a common panel among contenders, so missing values cannot
    # artificially inflate their average. Report lost coverage.
    common={d:metric for d,metric in panel.items()
            if all(metric in p["base"] for _,p,_,_,_,_ in candidates)}
    if task not in common or sum(weights[d] for d in common)/sum(weights.values())<.65: return None
    ranked=[]
    for m,p,quota,efforts,_,_ in candidates:
        score,coverage=quality(weights,common,p["base"])
        effort=min(efforts,key=EFFORTS.index)
        # Compare actual effort variants only on identical benchmarks for this model.
        measured=[e for e in efforts if p["efforts"].get(e)]
        exact={d:metric for d in weights for metric in PANELS[d]
               if len(measured)>=2 and all(metric in p["efforts"][e] for e in measured)}
        effort_mode="requirement_floor"
        # Require the minimum admissible effort to be measured; avoid forcing
        # costly higher settings just because lower settings lack measurements.
        if effort in measured and task in exact and len(measured)>=2:
            scores={e:quality(weights,exact,p["efforts"][e])[0] for e in measured}
            top=max(scores.values())
            effort=min((e for e,s in scores.items() if s>=top-tolerance),key=EFFORTS.index)
            effort_mode="measured_variants"
        billing=m.get("billing","unknown")
        band=0 if billing in ("included","free","local") else 1 if billing=="metered" else 2
        cost=(m.get("input_price") or 0)+(m.get("output_price") or 0) if band==1 else 0
        # Quotas are percentages of separate pools, not comparable token budgets.
        # Rank remaining share continuously only among near-quality candidates.
        scarcity=1-quota/100 if quota is not None else (0 if billing in ("local","free") else 1)
        reference=p.get("reference_output_price",float("inf"))
        # For simple tasks prefer the least deliberate effort and public price
        # proxy before quota; on hard tasks conserve the most scarce pool.
        # Public API list price is a heuristic, not subscription billing.
        resources=(EFFORTS.index(effort),reference,scarcity) if r<=1 else (scarcity,EFFORTS.index(effort),reference)
        ranked.append((m,score,coverage,effort,effort_mode,quota,(band,cost,*resources,-score,m["provider"],m["id"])))
    top=max(row[1] for row in ranked)
    m,score,coverage,effort,effort_mode,quota,_=min((x for x in ranked if x[1]>=top-tolerance),key=lambda x:x[-1])
    return {"model":m["id"],"provider":m["provider"],"effort":effort,
            "verified_model":False,"confidence":"tentative","quota_remaining_percent":quota,
            "billing":m.get("billing"),"input_price":m.get("input_price"),"output_price":m.get("output_price"),
            "effort_source":m.get("effort_source"),"policy":"benchmark-weighted-v1",
            "benchmark_score":round(score,4),"benchmark_coverage":round(coverage,4),
            "benchmark_date":evidence["generated_at"],"benchmark_source":SOURCE,
            "benchmark_metrics":common,"effort_evidence":effort_mode}
