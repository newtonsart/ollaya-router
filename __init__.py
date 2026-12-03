"""Native Hermes plugin: independent model/effort selection, local inference."""
import logging,math,threading,time
from collections import OrderedDict
from pathlib import Path
from .policy import choose
from .worker import classify
from .ui_state import store_latest, auto_ready, runtime_ready, config, set_mode, set_decision_model, data_dir
from .ollaya_client import models
ROOT=Path(__file__).resolve().parent
LOG=logging.getLogger(__name__)
LOCK=threading.RLock()
TURNS=OrderedDict()

def key(kw):
    sid,tid=kw.get("session_id"),kw.get("turn_id")
    return (str(sid),str(tid)) if sid and tid else None

def pre_llm_call(**kw):
    """Classify original user input and bounded recent text, once per turn."""
    try:
        cfg=config()
        k=key(kw)
        msg=kw.get("user_message")
        if cfg["mode"]=="off" or not k or kw.get("parent_session_id"): return
        if not isinstance(msg,str) or not msg.strip(): return
        if cfg["mode"]=="auto" and not auto_ready(cfg): return
        with LOCK:
            if k in TURNS: return
            TURNS[k]={"cfg":cfg,"result":None,"evaluated":False,"decision":None}
            while len(TURNS)>128: TURNS.popitem(last=False)
        if not runtime_ready(cfg): return
        history=[]
        for m in (kw.get("conversation_history") or [])[-6:]:
            if isinstance(m,dict) and m.get("role") in ("user","assistant") and isinstance(m.get("content"),str):
                history.append({"role":m["role"],"content":m["content"][-700:]})
        if history and history[-1]["role"]=="user" and history[-1]["content"]==msg[-700:]:
            history.pop()
        history.append({"role":"user","content":msg[-4500:]})
        result=classify(history,cfg["decision_model"])
        if result is not None:
            with LOCK:
                if k in TURNS: TURNS[k]["result"]=result
    except Exception as exc:
        LOG.warning("Ollaya pre-turn skipped (%s)",type(exc).__name__)

# Public Hermes usage facade. Fetch asynchronously, cache briefly per profile.
# Unknown account quota never becomes an invented number.
from contextvars import copy_context
QUOTA={}
QUOTA_LOCK=threading.Lock()

def quota_remaining(provider,base_url=None):
    if provider!="openai-codex": return None
    k=(str(data_dir()),provider)
    now=time.monotonic()
    with QUOTA_LOCK:
        stamp,value,pending=QUOTA.get(k,(0,None,False))
        if pending: return None
        if stamp and now-stamp<120: return value
        if len(QUOTA)>128: QUOTA.clear()
        QUOTA[k]=(now,None,True)
    def refresh():
        remaining=None
        try:
            from agent.account_usage import fetch_account_usage
            snapshot=fetch_account_usage(provider,read_only=True)
            if snapshot and snapshot.available:
                windows=[float(w.used_percent) for w in snapshot.windows if w.scope=="account" and w.used_percent is not None]
                if windows and all(math.isfinite(w) and 0<=w<=100 for w in windows):
                    remaining=100.0-max(windows)
        except Exception:
            pass
        finally:
            with QUOTA_LOCK:
                QUOTA[k]=(time.monotonic(),remaining,False)
    ctx=copy_context()
    threading.Thread(target=lambda:ctx.run(refresh),daemon=True,name="ollaya-quota").start()
    return None

def audit(record):
    # The latest-turn readout is persisted separately, without prompts.
    # Detailed classifications are not retained by default.
    LOG.debug("Ollaya route evaluated: %s",record.get("mode"))

def llm_request(**kw):
    """Pin one decision per turn; never override provider fallback or manual routes."""
    try:
        k=key(kw)
        if not k: return None
        with LOCK:
            turn=TURNS.get(k)
            if not turn: return None
            cfg=turn["cfg"]
            provider=kw.get("provider")
            if not provider: return None
            request=kw.get("request")
            if not isinstance(request,dict) or not kw.get("api_request_id"): return None
            if not turn["evaluated"] and turn["result"] is not None:
                candidate_provider=cfg["provider"]
                remaining=quota_remaining(candidate_provider,kw.get("base_url") if provider==candidate_provider else None)
                result=turn["result"]
                efforts={m["id"]:m.get("efforts",[]) for m in cfg["models"]}
                decision=choose(result["answers"],cfg,candidate_provider,kw.get("model"),lambda model:efforts.get(model,[]),remaining,
                                active=cfg["mode"]=="auto")
                turn["route"]=(provider,kw.get("model"))
                turn["decision"]=decision
                turn["evaluated"]=True
                audit({"mode":cfg["mode"],"provider":provider,"current_model":kw["model"],
                       "classification":result["answers"],"classifier_ms":result["ms"],"decision":decision})
            decision=turn["decision"]
            actual=request_model(request,kw)
            turn["attempt"]=(kw.get("api_request_id"),actual)
        if cfg["mode"]!="auto" or decision is None: return None
        if provider!=cfg["provider"] or turn.get("route")!=(provider,kw.get("model")): return None
        if kw.get("api_mode")!="codex_responses": return None
        reason=request.get("reasoning")
        if reason is not None and not isinstance(reason,dict): return None
        updated=dict(request)
        updated["model"]=decision["model"]
        updated["reasoning"]={**(reason or {}),"effort":decision["effort"]}
        with LOCK:
            turn["attempt"]=(kw.get("api_request_id"),request_model(updated,kw))
        return {"request":updated,"source":"ollaya-router","reason":"local per-turn model/effort selection"}
    except Exception as exc:
        LOG.warning("Ollaya routing skipped (%s)",type(exc).__name__)
        return None

def request_model(request,kw):
    reasoning=request.get("reasoning")
    effort=reasoning.get("effort") if isinstance(reasoning,dict) else None
    if not effort:
        effort=request.get("reasoning_effort")
    return {"model":str(request.get("model") or kw.get("model") or "")[:160],
            "effort":str(effort)[:32] if isinstance(effort,str) else None,
            "provider":str(kw.get("provider") or "")[:80],
            "confirmed":False}

def post_api_request(**kw):
    """Only mark successful provider calls; don't mistake a proposed route for the actual response."""
    try:
        with LOCK:
            turn=TURNS.get(key(kw))
            if not turn or "attempt" not in turn: return
            aid,actual=turn["attempt"]
            if aid!=kw.get("api_request_id"): return
            actual=dict(actual)
            model=kw.get("response_model")
            if isinstance(model,str) and model:
                actual["model"]=model[:160]
                actual["confirmed"]=True
            turn["actual"]=actual
    except Exception:
        LOG.warning("Ollaya response metadata unavailable")

def post_llm_call(**kw):
    try:
        with LOCK:
            turn=TURNS.pop(key(kw),None)
        if not turn or not turn.get("actual"): return
        d=turn.get("decision")
        recommendation={"model":d["model"],"effort":d["effort"],"verified":d["verified_model"],"confidence":d["confidence"]} if d else None
        store_latest(str(kw.get("session_id") or ""),{"mode":turn["cfg"]["mode"],
                     "decision_model":turn["cfg"]["decision_model"],"actual":turn["actual"],"recommended":recommendation,"timestamp":time.time()})
        try:
            from hermes_cli.plugin_events import broadcast_plugin_event
            broadcast_plugin_event("ollaya-router","updated",{"session_id":kw.get("session_id")})
        except Exception:
            pass
    except Exception:
        LOG.warning("Ollaya UI metadata unavailable")

def router_command(raw_args):
    raw=raw_args.strip()
    value=raw.lower()
    if value=="models":
        return "Ollaya decision models: "+(", ".join(models()) or "(none installed or unavailable)")
    if value.startswith("model "):
        try:
            cfg=set_decision_model(raw.split(None,1)[1])
            return "Decision model: "+cfg["decision_model"]+" (next turn)"
        except ValueError as exc:
            return str(exc)
    if value in ("","status"):
        cfg=config()
        return "Ollaya: "+{"off":"Manual","shadow":"Shadow","auto":"Auto"}[cfg["mode"]]+(" (ready)" if runtime_ready(cfg) else " (local model setup required)")
    modes={"manual":"off","off":"off","shadow":"shadow","auto":"auto"}
    if value not in modes:
        return "Usage: /router [status|manual|shadow|auto|models|model NAME]"
    try:
        cfg=set_mode(modes[value])
        return "Ollaya: "+{"off":"Manual","shadow":"Shadow","auto":"Auto"}[cfg["mode"]]+(" (next turn)" if runtime_ready(cfg) else " (local model setup required)")
    except ValueError as exc:
        return str(exc)

def register(ctx):
    ctx.register_hook("pre_llm_call",pre_llm_call)
    ctx.register_middleware("llm_request",llm_request)
    ctx.register_hook("post_api_request",post_api_request)
    ctx.register_hook("post_llm_call",post_llm_call)
    ctx.register_command("router",router_command,description="Select Ollaya routing mode",args_hint="[status|manual|shadow|auto|models|model NAME]")
