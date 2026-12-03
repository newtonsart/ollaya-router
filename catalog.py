"""Hermes inventory compatibility adapter. Never persist credentials, endpoints or prompts."""
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from .policy import EFFORTS
from .ui_state import data_dir

LOG=logging.getLogger(__name__)
CACHE=OrderedDict()
LOCK=threading.Lock()
TTL=90

def number(value):
    if isinstance(value,bool): return None
    try:
        value=float(value)
        return value if math.isfinite(value) and value>=0 else None
    except (TypeError,ValueError): return None

def price(value):
    if value=="free": return 0.0
    if isinstance(value,str) and value.startswith("$"): return number(value[1:])
    return None

def account_quota(row):
    usage=row.get("usage") or {}
    accounts=usage.get("accounts") or []
    if accounts:
        # Pool-wide percentages are not valid: each account has independent windows.
        blocked=all(a.get("state") in ("limited","unavailable") for a in accounts)
        return (0.0 if blocked else None),"pool"
    remaining=[]
    for w in usage.get("windows") or []:
        if w.get("scope")=="account":
            n=number(w.get("used_percent"))
            if n is not None and n<=100: remaining.append(100-n)
    plan=row.get("plan_usage") or {}
    if plan.get("paused_reason"): return 0.0,"account"
    for g in plan.get("gauges") or []:
        if g.get("scope")=="all":
            n=number(g.get("left_fraction"))
            if n is not None and n<=1: remaining.append(100*n)
    return (min(remaining),"account") if remaining else (None,"unknown")

def normalize_inventory(payload,cfg,describe):
    """Use the same selectable provider/model identities shown by Hermes itself."""
    overrides={(m["provider"],m["id"]):m for m in cfg.get("models",[]) if "provider" in m and "id" in m}
    result={"provider":payload.get("provider"),"model":payload.get("model"),"models":[],"providers":[]}
    seen=set()
    for row in payload.get("providers") or []:
        provider=row.get("slug")
        if not isinstance(provider,str) or not provider or provider=="moa": continue
        ids=[m for m in row.get("models") or [] if isinstance(m,str) and m]
        total=len(ids)
        available=0
        blocked=set(row.get("unavailable_models") or [])
        limit=row.get("limit") or {}
        if limit.get("scope")=="models": blocked.update(limit.get("models") or {})
        quota,scope=account_quota(row)
        free=set(row.get("usage_free_models") or [])
        if row.get("authenticated") is True and limit.get("scope")!="account" and not row.get("free_tier_pending"):
            for mid in ids:
                identity=provider,mid
                if mid in blocked or identity in seen or (quota==0 and mid not in free): continue
                seen.add(identity)
                try: meta=describe(row,mid) or {}
                except Exception: meta={}
                override=overrides.get(identity)
                # Capabilities are known features, not comparative answer-quality measurements.
                tools=2 if meta.get("tools") is True else 0
                context=number(meta.get("context_window")) or 0
                ctx=2 if context>=128000 else 1 if context>=32000 else 0
                reasoning=meta.get("reasoning") is True
                effort_source=meta.get("effort_source") or "unknown"
                native_efforts=list(dict.fromkeys(e for e in (meta.get("efforts") or ["none"]) if isinstance(e,str)))
                efforts=[e for e in EFFORTS if e in native_efforts]
                tasks=["conversation","writing"]
                if reasoning: tasks.extend(("coding","analysis"))
                if tools: tasks.extend(("research","action"))
                candidate={"provider":provider,"id":mid,"precision":1 if reasoning and tools else 0,
                           "tools":tools,"context":ctx,"tasks":tasks,"task_quality":{t:1 for t in tasks},
                           "preference":2,"verified":False,"verified_efforts":[],
                           "quality_source":"metadata"}
                if override:
                    candidate.update({k:override[k] for k in ("precision","tools","context","tasks","task_quality","preference","verified","verified_efforts") if k in override})
                    candidate["quality_source"]="configured"
                    if meta.get("tools") is False: candidate["tools"]=0
                    if context: candidate["context"]=min(ctx,candidate["context"])
                    if effort_source=="unknown" and override.get("efforts"): efforts=override["efforts"]
                if not efforts: continue
                billing=meta.get("billing","unknown")
                inp,out=number(meta.get("input_price")),number(meta.get("output_price"))
                if billing=="metered" and (inp is None or out is None): billing="unknown"
                if billing not in ("included","free","local","metered","unknown"): billing="unknown"
                candidate.update(efforts=efforts,native_efforts=native_efforts,effort_source=effort_source,billing=billing,
                                 input_price=inp if billing=="metered" else None,output_price=out if billing=="metered" else None,
                                 quota=None if mid in free else quota,quota_scope=scope,
                                 usage_multiplier=number((row.get("usage_multipliers") or {}).get(mid)))
                result["models"].append(candidate)
                available+=1
        result["providers"].append({"provider":provider,"listed":total,"available":available})
    return result

def native_inventory(cfg):
    # Hermes currently has no stable plugin inventory facade. Isolate its picker
    # implementation here and fail closed on incompatible versions.
    from hermes_cli.inventory import build_model_options_payload,load_picker_context
    from agent.models_dev import get_model_info
    from agent.reasoning_effort import route_supported_efforts
    from providers import get_provider_profile
    from hermes_cli.config import load_config_readonly
    picker=load_picker_context()
    payload=build_model_options_payload(picker,explicit_only=False,include_unconfigured=False)
    metadata_config=load_config_readonly()
    profiles={}
    def describe(row,mid):
        provider=row["slug"]
        if provider not in profiles: profiles[provider]=get_provider_profile(provider)
        profile=profiles[provider]
        info=get_model_info(provider,mid,allow_network=False,config=metadata_config)
        picker_caps=(row.get("capabilities") or {}).get(mid) or {}
        reasoning=info.reasoning if info else None
        if picker_caps.get("reasoning") is False: reasoning=False
        declared=profile.supported_reasoning_efforts(mid) if profile else None
        if reasoning is False or declared==():
            efforts=["none"]; source="none"
        elif declared:
            efforts=list(declared); source="declared"
        elif reasoning is True or provider=="openai-codex":
            efforts=list(route_supported_efforts(provider,mid,api_mode=getattr(profile,"api_mode",None),base_url=row.get("api_url")))
            if picker_caps.get("can_disable_reasoning") is False: efforts=[e for e in efforts if e!="none"]
            source="native" if provider=="openai-codex" else "requested"
        else:
            efforts=["none"]; source="unknown"
        billing="unknown"; inp=out=None
        if provider=="openai-codex" or mid in (row.get("plan_usage") or {}).get("subscription_model_ids",[]):
            billing="included"
        elif row.get("source")=="local-runtime":
            billing="local"
        elif mid in (row.get("usage_free_models") or []):
            billing="free"
        elif row.get("plan_usage"):
            billing="included"
        else:
            rates=(row.get("pricing") or {}).get(mid) or {}
            inp,out=price(rates.get("input")),price(rates.get("output"))
            if inp is not None and out is not None: billing="free" if inp==out==0 else "metered"
            elif info and getattr(profile,"auth_type",None)=="api_key" and not provider.startswith("custom") and not row.get("is_user_defined"):
                # models.dev is a catalog price, not the user's actual invoice. Both
                # fields must be positive: a missing value is indistinguishable from 0.
                inp,out=number(info.cost_input),number(info.cost_output)
                if inp and out: billing="metered"
        return {"tools":info.tool_call if info else None,"reasoning":reasoning,
                "context_window":info.context_window if info else None,
                "efforts":efforts,"effort_source":source,"billing":billing,"input_price":inp,"output_price":out}
    return normalize_inventory(payload,cfg,describe)

def get_catalog(cfg,force=False):
    key=(str(data_dir()),json.dumps(cfg.get("models",[]),sort_keys=True))
    now=time.monotonic()
    with LOCK:
        entry=CACHE.get(key)
        if not force and entry and now-entry[0]<TTL: return entry[1]
    try:
        snapshot=native_inventory(cfg)
    except Exception as exc:
        LOG.warning("Hermes inventory unavailable (%s)",type(exc).__name__)
        return None
    with LOCK:
        CACHE[key]=(time.monotonic(),snapshot)
        CACHE.move_to_end(key)
        while len(CACHE)>16: CACHE.popitem(last=False)
    return snapshot
