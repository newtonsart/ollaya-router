"""Quality-constrained model/effort optimisation (Shadow only)."""
import math
from statistics import median
from .policy import EFFORTS, LEVELS, level, reasoning_requirement
from .evidence import PANELS, profile_for, SOURCE

TASK_DIM={"conversation":"conversation","writing":"writing","coding":"coding",
          "research":"research","analysis":"reasoning","action":"agentic"}
MIN_COVERAGE=.65
MIN_EFFORT_MODEL_COVERAGE=.60
MIN_JOINT_COVERAGE=.50
# Explicit last-resort relative resource proxies, not token counts.
EFFORT_COST=(1.,1.5,2.,3.,5.,8.)

def requirements(a,cfg):
    t=cfg["confidence_threshold"]
    # Intrinsic difficulty is independent of supported thinking names.
    direct="difficulty" in a
    r={"simple":1,"moderate":2,"hard":3,"exceptional":5}[a["difficulty"]["value"]] if direct else reasoning_requirement(a,t)[0]
    tools=level(a,"tools",LEVELS["tools"],t)
    context=level(a,"context",LEVELS["context"],t)
    risk=level(a,"precision",LEVELS["precision"],t)
    complexity=r if direct else max(r,2 if tools==2 or risk==2 else 0)
    if direct and a["task"]["value"] in ("research","action"):
        tools=max(1,tools)
    task=TASK_DIM[a["task"]["value"]]
    w={task:1.0}
    for k,v in a["task"].get("probabilities",{}).items():
        if k in TASK_DIM and k!=a["task"]["value"] and v>=.25:
            w[TASK_DIM[k]]=max(w.get(TASK_DIM[k],0),v)
    if r: w["reasoning"]=max(w.get("reasoning",0),r/5)
    if tools:
        w["tools"]=tools/2
        if tools==2: w["agentic"]=max(w.get("agentic",0),.5)
    # Context is an eligibility constraint, not a comparative quality score.
    tolerance=.12 if complexity<=1 and risk==0 else .06 if complexity<=2 and risk<2 else .025
    return task,w,complexity,tools,context,tolerance

def adequacy_requirements(a,cfg):
    """Task relevance and ordinal difficulty, independent of price/model names."""
    task,_,r,tools,context,_=requirements(a,cfg)
    d=a.get("difficulty")
    if d and d.get("probabilities"):
        # An ordinal distribution is more informative than a noisy mode.
        probs=d["probabilities"]
        levels=(("simple",1),("moderate",2),("hard",3),("exceptional",5))
        cumulative=0.
        for label,value in levels:
            cumulative+=probs.get(label,0.)
            if cumulative>=.5:
                r=value
                break
        # Resolve close simple/moderate calls toward economy only when
        # the aggregate probability of difficult work is small.
        if (r==2 and probs.get("simple",0)>=.4
                and probs.get("hard",0)+probs.get("exceptional",0)<=.2):
            r=1
    risk=a["precision"]
    critical=risk["value"]=="critical" and risk["confidence"]>=cfg["confidence_threshold"]
    if critical: r=max(3,r)
    w={task:1.0}
    # Ordinary tasks need their primary ability, not frontier reasoning.
    if r>=2:
        if task!="reasoning": w["reasoning"]={2:.25,3:.5,4:.75,5:1.}[r]
        if r>=3:
            for k,v in a["task"].get("probabilities",{}).items():
                dim=TASK_DIM.get(k)
                if dim and dim!=task and v>=.25:
                    w[dim]=max(w.get(dim,0),min(.5,v))
    if tools:
        w["tools"]=.5 if tools==1 else 1.
        if tools==2: w["agentic"]=max(w.get("agentic",0),.5)
    # A strong safety signal keeps a tight quality constraint.
    tolerance=.12 if r<=1 else .06 if r==2 else .025
    return task,w,r,tools,context,tolerance

# Stable relevance priority, with coverage as a minimum, not the objective.
# Keep the entire imported catalog available as a fallback.
PREFERRED={**PANELS,
    "tools":("bfcl_overall_accuracy","toolathlon_verified_pass1","aa_tau2",
             "livebench_browser","bh_automation_1_0_6")}
def metric_panel(eligible,task,weights):
    rows=list(eligible)
    panel={}
    for d in [task]+sorted((d for d in weights if d!=task),key=lambda d:(-weights[d],d)):
        options=[(metric,[row for row in rows if metric in row[1]["base"]])
                 for metric in PREFERRED[d] if metric not in panel.values()]
        if not options:
            if d==task: return {},[]
            continue
        required=math.ceil(.60*len(rows))
        selected=next((x for x in options if len(x[1])>=required),None)
        if selected is None:
            if d!=task: continue
            selected=max(options,key=lambda x:len(x[1]))
        metric,present=selected
        if not present: return {},[]
        panel[d]=metric
        rows=present
    return panel,rows

def adequacy_threshold(ranked,complexity,tolerance):
    """Provisional cohort-relative target; not a probability of success."""
    # A model with more measured effort variants must not get extra votes.
    per_model={}
    for m,p,q,e,score,*_ in ranked:
        key=m["provider"],m["id"]
        per_model[key]=max(score,per_model.get(key,0.))
    best=max(per_model.values())
    centre=median(per_model.values())
    strength=0. if complexity<=1 else .5 if complexity==2 else 1.
    return max(0.,centre+strength*(best-centre)-tolerance)


def coverage(weights,panel):
    return sum(weights[d] for d in panel)/sum(weights.values())

def quality(weights,panel,measurements):
    present={d:measurements[m][0] for d,m in panel.items() if m in measurements}
    if not present: return None,0.
    return sum(weights[d]*v for d,v in present.items())/sum(weights[d] for d in present),coverage(weights,present)

def effort_value(profile,metric,effort):
    """Exact observation or explicitly estimated interpolation; never extrapolate."""
    known={EFFORTS.index(e):v[metric][0] for e,v in profile.get("efforts",{}).items()
           if e in EFFORTS and metric in v}
    i=EFFORTS.index(effort)
    if i in known: return known[i],"measured"
    lower=[x for x in known if x<i]
    upper=[x for x in known if x>i]
    if not lower or not upper: return None,None
    lo,hi=max(lower),min(upper)
    return known[lo]+(known[hi]-known[lo])*(i-lo)/(hi-lo),"interpolated"

def has_curve(p,metric,efforts):
    return sum(metric in p.get("efforts",{}).get(e,{}) for e in efforts)>=min(2,len(efforts))

def base_panel(eligible,task,weights):
    """One common primary metric and compatible secondary metrics."""
    rows=list(eligible)
    panel={}
    for d in [task]+sorted((d for d in weights if d!=task),key=lambda d:(-weights[d],d)):
        options=[(i,metric,[row for row in rows if metric in row[1]["base"]])
                 for i,metric in enumerate(PANELS[d])]
        _,metric,present=max(options,key=lambda x:(len(x[2]),-x[0]))
        if not present:
            if d==task: return {},[]
            continue
        if d!=task and len(present)<math.ceil(.60*len(rows)): continue
        panel[d]=metric
        rows=present
    return panel,rows

def joint_panel(rows,task,weights,base,prioritized=False):
    """Require a comparable primary effort curve and majority model coverage.

    A secondary reasoning score alone cannot justify reducing thinking on an
    agentic/coding task whose primary benchmark is only a model-level proxy.
    """
    needed=max(1,math.ceil(MIN_EFFORT_MODEL_COVERAGE*len(rows)))
    exact={}
    pool=list(rows)
    for d in [task]+sorted((d for d in base if d!=task),key=lambda d:(-weights[d],d)):
        options=[(i,metric,[row for row in pool if has_curve(row[1],metric,row[3])])
                 for i,metric in enumerate(PREFERRED[d] if prioritized else PANELS[d])
                 if not prioritized or (metric not in exact.values() and all(other==d or value!=metric for other,value in base.items()))]
        if not options:
            if d==task: return {},[]
            continue
        _,metric,present=next((x for x in options if len(x[2])>=needed),max(options,key=lambda x:(len(x[2]),-x[0]))) if prioritized else max(options,key=lambda x:(len(x[2]),-x[0]))
        if len(present)<needed:
            if d==task: return {},[]
            continue
        exact[d]=metric
        pool=present
    if task not in exact or coverage(weights,exact)<MIN_JOINT_COVERAGE:
        return {},[]
    return exact,pool

def fallback_efforts(p,task,efforts,complexity,tolerance,prioritized=False):
    """Use a primary-task curve locally; otherwise an explicit complexity estimate.

    Local curves cannot be interpreted as a common cross-model effort score.
    """
    options=[(sum(metric in p.get("efforts",{}).get(e,{}) for e in efforts),-i,metric)
             for i,metric in enumerate(PREFERRED[task] if prioritized else PANELS[task])]
    count,_,metric=next((x for x in options if x[0]>=2),max(options)) if prioritized else max(options)
    if count>=2:
        measured=[(e,*effort_value(p,metric,e)) for e in efforts]
        measured=[(e,v,k) for e,v,k in measured if k]
        best=max(v for e,v,k in measured)
        return [(e,"within_model_"+k,metric,v) for e,v,k in measured if v+1e-12>=best-tolerance]
    effort=min(efforts,key=lambda e:(abs(EFFORTS.index(e)-complexity),-EFFORTS.index(e)))
    return [(effort,"complexity_fallback",None,None)]

def cost_factors(profiles):
    """Paired, same-suite token ratios; no training or per-model hard-coded ranking."""
    ratios={e:{} for e in EFFORTS}
    for p in profiles:
        usage=p.get("token_usage",{})
        low=usage.get("low")
        if not low or low.get("output",0)<=0: continue
        for e,v in usage.items():
            if e in ratios and v.get("suite")==low.get("suite") and v.get("output",0)>0:
                ratios[e].setdefault(low["suite"],[]).append(v["output"]/low["output"])
    factors={}
    for i,e in enumerate(EFFORTS):
        paired=max(ratios[e].values(),key=len,default=[])
        if len(paired)>=3:
            factors[e]=(max(.25,median(paired))*EFFORT_COST[1],"paired_effort_proxy")
        else:
            factors[e]=(EFFORT_COST[i],"ordinal_effort_proxy")
    return factors

def resource_cost(m,p,effort,quota,factor):
    billing=m.get("billing","unknown")
    band=0 if billing in ("included","free","local") else 1 if billing=="metered" else 2
    price=p.get("reference_output_price")
    if band==1:
        inp,out=m.get("input_price"),m.get("output_price")
        price=inp+out if inp is not None and out is not None else None
    if billing=="free": price=0.
    known_quota=quota is not None or billing in ("free","local","metered")
    scarcity=100/quota if quota is not None else 1.
    known_price=isinstance(price,(int,float)) and math.isfinite(price) and price>=0
    cost=price*factor*scarcity if known_price else None
    return (band,not known_quota,not known_price,cost if cost is not None else math.inf),cost

def choose_benchmark(a,cfg,catalog,evidence,quota_hint=None):
    if not evidence: return None
    adaptive=cfg.get("benchmark_strategy")=="adequacy-v1"
    task,weights,complexity,tools,context,tolerance=(adequacy_requirements if adaptive else requirements)(a,cfg)
    eligible=[]
    for m in catalog.get("models",[]):
        quota=m.get("quota")
        if quota is None and m.get("quota_scope")=="unknown":
            quota=(quota_hint or {}).get(m["provider"])
        if quota is not None and not 0<quota<=100: continue
        if m.get("native_tools",m.get("tools",0))<tools: continue
        if m.get("native_context",m.get("context",0))<context: continue
        efforts=[e for e in EFFORTS if e in m.get("efforts",[])]
        if not efforts: continue
        p=profile_for(m,evidence["profiles"])
        if p: eligible.append((m,p,quota,efforts))
    if not eligible: return None
    base,models=(metric_panel if adaptive else base_panel)(eligible,task,weights)
    if task not in base or coverage(weights,base)<MIN_COVERAGE: return None
    simple=adaptive and complexity<=1
    exact,pool=({},[]) if simple else joint_panel(models,task,weights,base,prioritized=adaptive)
    ranked=[]
    if exact:
        panel={**base,**exact}
        for m,p,quota,efforts in pool:
            for effort in efforts:
                values=dict(p["base"])
                kinds=[]
                for metric in exact.values():
                    val,kind=effort_value(p,metric,effort)
                    if kind is None: break
                    values[metric]=[val]
                    kinds.append(kind)
                else:
                    score,cov=quality(weights,panel,values)
                    if score is not None and cov>=MIN_COVERAGE:
                        ranked.append((m,p,quota,effort,score,cov,
                            "interpolated" if "interpolated" in kinds else "measured",
                            exact,None))
        # Intersecting effort panels must still leave a comparable majority.
        if len({(x[0]["provider"],x[0]["id"]) for x in ranked})<math.ceil(MIN_EFFORT_MODEL_COVERAGE*len(models)):
            ranked=[]
    if not ranked:
        # Sparse primary effort evidence: compare model-level proxies fairly,
        # then consider local primary curves, not unrelated reasoning bonuses.
        exact={}
        panel=base
        for m,p,quota,efforts in models:
            score,cov=quality(weights,base,p["base"])
            if score is None or cov<MIN_COVERAGE: continue
            if simple:
                # The broad benchmark is a model-level proxy, not a measured
                # result at None/Low. Keep this explicit and Shadow-only.
                floor=1 if tools else 0
                effort=next((e for e in efforts if EFFORTS.index(e)>=floor),None)
                choices=[(effort,"simple_complexity_fallback",None,None)] if effort else []
            else:
                choices=fallback_efforts(p,task,efforts,complexity,tolerance,prioritized=adaptive)
            for effort,kind,metric,value in choices:
                ranked.append((m,p,quota,effort,score,cov,kind,{task:metric} if metric else {},value))
    if not ranked: return None
    best=max(x[4] for x in ranked)
    required=adequacy_threshold(ranked,complexity,tolerance) if adaptive else max(0.,best-tolerance)
    shortlist=[x for x in ranked if x[4]+1e-12>=required]
    factors=cost_factors([p for _,p,_,_ in eligible])
    # Use measured output tokens only if the entire shortlist shares one suite.
    # Otherwise use the same paired/ordinal effort proxies for everyone.
    tokens=[x[1].get("token_usage",{}).get(x[3]) for x in shortlist]
    comparable=all(t and t.get("output",0)>0 and t.get("suite") for t in tokens) and len({t["suite"] for t in tokens})==1
    ranked_cost=[]
    for x,token in zip(shortlist,tokens):
        m,p,q,e,score,*_=x
        factor,basis=(token["output"]/1000,"benchmark_output_tokens") if comparable else factors[e]
        rank,cost=resource_cost(m,p,e,q,factor)
        ranked_cost.append(((*rank,EFFORTS.index(e),-score,m["provider"],m["id"]),x,cost,basis))
    _,(m,p,quota,effort,score,cov,kind,effort_metrics,effort_score),cost,cost_basis=min(ranked_cost,key=lambda x:x[0])
    return {"model":m["id"],"provider":m["provider"],"effort":effort,
            "verified_model":False,"confidence":"tentative","quota_remaining_percent":quota,
            "billing":m.get("billing"),"input_price":m.get("input_price"),"output_price":m.get("output_price"),
            "effort_source":m.get("effort_source"),"policy":"adequacy-v1" if adaptive else "joint-quality-constrained-v2",
            "benchmark_score":round(score,4),"benchmark_coverage":round(cov,4),
            "benchmark_date":evidence["generated_at"],"benchmark_source":evidence.get("source",SOURCE),
            "benchmark_source_dates":evidence.get("source_dates",{}),
            "benchmark_metrics":panel,"effort_evidence":kind,
            "effort_coverage":round(coverage(weights,effort_metrics),4),
            "quality_required":round(required,4),"quality_basis":"joint" if exact else "model_proxy",
            "effective_cost_proxy":round(cost,6) if cost is not None else None,"cost_basis":cost_basis,
            "complexity":complexity,"candidate_count":len(ranked),"effort_metrics":effort_metrics,
            "quality_anchor":"cohort_adaptive" if adaptive else "frontier",
            "requirement_weights":weights,
            "effort_score":round(effort_score,4) if effort_score is not None else None,
            "model_proxy_metrics":{d:v for d,v in panel.items() if d not in exact}}
