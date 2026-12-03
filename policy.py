"""Pure routing policy; catalog numbers are provisional, editable preferences."""
import math

EFFORTS=("none","low","medium","high","xhigh","max")
LEVELS={"precision":("normal","high","critical"),"tools":("none","simple","complex"),"context":("short","medium","long")}
TASKS=("conversation","writing","coding","research","analysis","action")

def level(a,k,values,threshold):
    answer=a[k]
    i=values.index(answer["value"])
    # Do not escalate every uncertain classification. Require evidence for
    # the next, more demanding category.
    if i+1<len(values) and float(answer["confidence"])<threshold:
        if answer.get("probabilities",{}).get(values[i+1],0)>=0.40:
            return i+1
    return i

def reasoning_requirement(a,threshold):
    answer=a["reasoning"]
    r=EFFORTS.index(answer["value"])
    intent=a.get("intent")
    if not intent:
        return r,False
    reliable=float(intent["confidence"])>=threshold
    kind=intent["value"]
    strong_reasoning=float(answer["confidence"])>=threshold
    if reliable and kind in ("direct","routine"):
        ceiling=1 if kind=="direct" else 2
        if r>ceiling and strong_reasoning:
            reliable=False  # conflicting signals: never auto-downgrade
        else:
            r=min(r,ceiling)
    elif reliable and kind=="problem":
        if r<3 and strong_reasoning:
            reliable=False
        r=max(r,3)
    else:
        reliable=False
        # A plausible hard problem deserves a cautious Shadow suggestion;
        # ambiguous intent is never sufficient for automatic routing.
        if intent.get("probabilities",{}).get("problem",0)>=0.25:
            r=max(r,3)
        else:
            r=min(r,2)
    if r==5 and not strong_reasoning:
        r=4
    return r,reliable

def choose(a,cfg,provider,current,efforts,quota=None,active=False):
    if provider!=cfg["provider"] or (quota is not None and (not math.isfinite(quota) or not 0<quota<=100)):
        return None
    if active and quota is None:
        return None
    t=cfg["confidence_threshold"]
    task=a["task"]["value"]
    if task not in TASKS: return None
    r,reliable=reasoning_requirement(a,t)
    risk=level(a,"precision",LEVELS["precision"],t)
    p=risk
    if risk==2:
        # A high consequence of error is not in itself evidence of exceptional
        # model difficulty. Require corroboration before choosing the top rank.
        reasoning=a["reasoning"]
        probs=reasoning.get("probabilities")
        hard=(sum(probs.get(e,0) for e in EFFORTS[3:])>=t if probs else
              reasoning["value"] in EFFORTS[3:] and reasoning["confidence"]>=t)
        complex_tools=a["tools"]["value"]=="complex" and a["tools"]["confidence"]>=t
        long_context=a["context"]["value"]=="long" and a["context"]["confidence"]>=t
        critical=a["precision"]["value"]=="critical" and a["precision"]["confidence"]>=t
        if not (critical and (hard or complex_tools or long_context)):
            p=1
            reliable=False
    if active and not reliable: return None
    tools=level(a,"tools",LEVELS["tools"],t)
    context=level(a,"context",LEVELS["context"],t)
    if risk==2 or tools==2: r=max(r,2)
    need=1 if task in ("coding","analysis","research","action") else 0
    if risk==2: need=max(need,2)
    if a["task"]["confidence"]<t: need=max(need,1)
    urgent=a["urgency"]["value"]=="quick" and a["urgency"]["confidence"]>=t
    pressure=0 if quota is None else max(0,min(1,(30-quota)/30))
    candidates=[]
    for m in cfg["models"]:
        if m["provider"]!=provider or task not in m["tasks"]: continue
        if active and not m.get("verified"): continue
        if m["precision"]<p or m["tools"]<tools or m["context"]<context: continue
        if m.get("task_quality",{}).get(task,0)<need: continue
        for e in efforts(m["id"]):
            if e not in EFFORTS or EFFORTS.index(e)<r: continue
            if active and e not in m.get("verified_efforts",[]): continue
            # Provisional resource ranks, not prices or measured quota burn.
            score=(1+pressure+(0.5 if urgent else 0))*m["preference"]+(1+pressure)*EFFORTS.index(e)
            candidates.append((score,m["preference"],EFFORTS.index(e),m["id"],e,bool(m.get("verified"))))
    if not candidates: return None
    _,_,_,model,e,verified=min(candidates)
    return {"model":model,"provider":provider,"effort":e,"verified_model":verified,"quota_remaining_percent":quota,
            "requirements":{"task":task,"reasoning":EFFORTS[r],"precision":LEVELS["precision"][risk],"model_precision":LEVELS["precision"][p],
                            "tools":LEVELS["tools"][tools],"context":LEVELS["context"][context]},
            "confidence":"supported" if reliable else "tentative",
            "policy":"corroborated-critical-capability-priors"}

def choose_catalog(a,cfg,catalog,current_provider=None,quota_hint=None):
    """Shadow only. Compare selectable routes with known cost, quota and capabilities."""
    picks={}
    current_provider=current_provider or catalog.get("provider")
    for m in catalog.get("models",[]):
        provider=m["provider"]
        quota=m.get("quota")
        if quota is None and m.get("quota_scope")=="unknown" and quota_hint:
            quota=quota_hint.get(provider)
        decision=choose(a,{**cfg,"provider":provider,"models":[m]},provider,"",lambda _:m["efforts"],quota,active=False)
        if decision is None: continue
        billing=m.get("billing","unknown")
        band=0 if billing in ("included","free","local") else 1 if billing=="metered" else 2
        tariff=(m["input_price"]+m["output_price"]) if billing=="metered" else 0
        pressure=0 if quota is None else max(0,min(1,(30-quota)/30))
        effort=EFFORTS.index(decision["effort"])
        quota_rank=0 if quota is not None and quota>=30 else 2 if quota is not None else (0 if billing=="local" else 1)
        resource=(m["preference"]+effort)*(1+pressure)
        rank=(band,tariff,quota_rank,pressure,resource)
        # Usage multipliers are relative to a provider's own reference model,
        # never comparable across billing plans.
        within=(*rank,m.get("usage_multiplier") if m.get("usage_multiplier") is not None else float("inf"),m["id"])
        across=(*rank,provider!=current_provider,provider,m["id"])
        if (m.get("quality_source")!="configured" or m.get("effort_source") in ("unknown","requested") or
            billing=="unknown" or provider!=current_provider): decision["confidence"]="tentative"
        decision.update(provider=provider,billing=billing,input_price=m.get("input_price"),output_price=m.get("output_price"),
                        effort_source=m.get("effort_source"))
        entry=(within,across,decision)
        if provider not in picks or within<picks[provider][0]: picks[provider]=entry
    return min(picks.values(),key=lambda p:p[1])[2] if picks else None
