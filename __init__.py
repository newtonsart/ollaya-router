"""Native Hermes plugin: independent model/effort selection, local inference."""
import logging,math,threading,time,unicodedata,uuid
from collections import OrderedDict
from contextvars import copy_context
from pathlib import Path
from .policy import choose, choose_catalog
from .catalog import get_catalog
from .evidence import load as load_evidence
from .benchmark_policy import choose_benchmark
from .worker import classify
from .ui_state import store_latest, update_latest, auto_ready, runtime_ready, config, set_mode, set_decision_model, data_dir
from .ollaya_client import models
ROOT=Path(__file__).resolve().parent
LOG=logging.getLogger(__name__)
LOCK=threading.RLock()
TURNS=OrderedDict()
COMPLETED=OrderedDict()
SHADOW_SLOT=threading.BoundedSemaphore(1)
SHADOW_TIMEOUT=45
EVENT_CTX=None

def key(kw):
    sid,tid=kw.get("session_id"),kw.get("turn_id")
    return (str(sid),str(tid)) if sid and tid else None

# Conservative UTF-8/NFKC budget for the short dialogue context. No extra
# tokenizer dependency or model inference; the selected model enforces its own
# exact token limit. Reserve space for its dialogue framing and special tokens.
HISTORY_BUDGET=400
HISTORY_MESSAGE_BYTES=160
HISTORY_MESSAGES=4

def context_bytes(text):
    return len(unicodedata.normalize("NFKC",text).encode("utf-8",errors="replace"))

def history_snippet(text,budget):
    # Bound work before normalization, and retain the opening of each message.
    text=text[:budget].strip()
    while text and context_bytes(text)>budget:
        text=text[:-1]
    return text.rstrip()

def routing_state(msg,history):
    latest=msg[-4500:]
    state=[{"role":"user","content":latest}]
    remaining=HISTORY_BUDGET-context_bytes(latest)
    if remaining<24 or not isinstance(history,(list,tuple)):
        return state
    # Hermes's pre-turn hook includes the current user row at the end.
    # Drop it even when its API-facing content differs from original_user_message.
    if history and isinstance(history[-1],dict) and history[-1].get("role")=="user":
        history=history[:-1]
    previous=[]
    for item in reversed(history[-64:]):
        if not isinstance(item,dict) or item.get("role") not in ("user","assistant"):
            continue
        if (item.get("tool_calls") or item.get("tool_call_id") or item.get("tool_name")
                or item.get("_compressed_summary") or item.get("compacted")
                or item.get("display_kind")):
            continue
        content=item.get("content")
        if not isinstance(content,str) or not content.strip():
            continue
        # Do not use api_content, reasoning, display metadata or any other fields.
        budget=min(HISTORY_MESSAGE_BYTES,remaining-16)
        if budget<8: break
        snippet=history_snippet(content,budget)
        if not snippet: continue
        previous.append({"role":item["role"],"content":snippet})
        remaining-=context_bytes(snippet)+16
        if len(previous)>=HISTORY_MESSAGES: break
    return list(reversed(previous))+state

# Hermes represents completion notices as synthetic user messages in the
# parent session. Parent/subagent guards alone cannot identify those turns.
INTERNAL_USER_KINDS=frozenset(("internal_notification","process_complete",
    "async_delegation_complete","auto_continue","hidden"))

def internal_turn(history):
    if not isinstance(history,(list,tuple)):
        return False
    # The native pre-turn hook appends the current user row before invocation.
    # Do not inspect earlier notices: a later genuine human turn must still route.
    current=history[-1] if history else None
    return (isinstance(current,dict) and current.get("role")=="user"
            and current.get("display_kind") in INTERNAL_USER_KINDS)

def pre_llm_call(**kw):
    """Classify the original request with bounded session context, once per turn."""
    try:
        cfg=config()
        k=key(kw)
        msg=kw.get("user_message")
        if cfg["mode"]=="off" or not k or kw.get("parent_session_id") or kw.get("platform")=="subagent": return
        if not isinstance(msg,str) or not msg.strip(): return
        if internal_turn(kw.get("conversation_history")): return
        if cfg["mode"]=="auto" and not auto_ready(cfg): return
        with LOCK:
            if k in TURNS or k in COMPLETED: return
            turn={"cfg":cfg,"result":None,"evaluated":False,"decision":None,
                  "token":uuid.uuid4().hex,"status":"unavailable","current_provider":kw.get("provider")}
            TURNS[k]=turn
            while len(TURNS)>128: TURNS.popitem(last=False)
            if cfg["mode"]=="shadow":
                turn["status"]="pending"
                turn["record"]={"mode":"shadow","decision_model":cfg["decision_model"],
                    "actual":None,"recommended":None,"timestamp":time.time(),
                    "turn_token":turn["token"],"recommendation_status":"pending","completed":False}
                try:
                    store_latest(k[0],turn["record"])
                except Exception as exc:
                    LOG.warning("Ollaya initial UI state unavailable (%s)",type(exc).__name__)
        state=routing_state(msg,kw.get("conversation_history"))
        if cfg["mode"]=="shadow":
            notify(k[0])
            start_shadow(k,turn,state)
            return
        if not runtime_ready(cfg): return
        result=classify(state,cfg["decision_model"])
        if result is not None:
            with LOCK:
                if TURNS.get(k) is turn: turn["result"]=result
    except Exception as exc:
        LOG.warning("Ollaya pre-turn skipped (%s)",type(exc).__name__)

# Public Hermes usage facade. Fetch asynchronously, cache briefly per profile.
# Unknown account quota never becomes an invented number.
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

def start_shadow(k,turn,history):
    # One local inference at a time: no unbounded worker queue.
    if not SHADOW_SLOT.acquire(blocking=False):
        turn["status"]="busy"
        publish_shadow(k,turn,None,"busy")
        return
    turn["status"]="pending"
    ctx=copy_context()
    def work():
        try:
            ctx.run(finish_shadow,k,turn,history)
        finally:
            SHADOW_SLOT.release()
    try:
        threading.Thread(target=work,daemon=True,name="ollaya-shadow").start()
    except Exception:
        SHADOW_SLOT.release()
        publish_shadow(k,turn,None,"unavailable")
        raise

def finish_shadow(k,turn,history):
    cfg=turn["cfg"]
    decision=None
    status="unavailable"
    try:
        if runtime_ready(cfg):
            rubric=cfg.get("benchmark_rubric","legacy") if cfg.get("discover_models",True) and cfg.get("benchmark_routing",True) else "legacy"
            result=classify(history,cfg["decision_model"],timeout=SHADOW_TIMEOUT,rubric=rubric)
            if result is not None:
                if cfg.get("discover_models",True):
                    catalog=get_catalog(cfg)
                    if catalog is None:
                        status="catalog_unavailable"
                    else:
                        hint={}
                        if any(m["provider"]=="openai-codex" and m.get("quota_scope")=="unknown" for m in catalog["models"]):
                            hint["openai-codex"]=quota_remaining("openai-codex")
                        if cfg.get("benchmark_routing",True):
                            evidence=load_evidence()
                            decision=choose_benchmark(result["answers"],cfg,catalog,evidence,hint)
                        else:
                            decision=choose_catalog(result["answers"],cfg,catalog,turn.get("current_provider"),hint)
                        status="ready" if decision else ("benchmark_unavailable" if cfg.get("benchmark_routing",True) and evidence is None else "no_route")
                else:
                    efforts={m["id"]:m.get("efforts",[]) for m in cfg["models"]}
                    decision=choose(result["answers"],cfg,cfg["provider"],"",lambda model:efforts.get(model,[]),
                                    quota_remaining(cfg["provider"]),active=False)
                    status="ready" if decision else "no_route"
    except Exception as exc:
        LOG.warning("Ollaya Shadow skipped (%s)",type(exc).__name__)
    publish_shadow(k,turn,decision,status)

def publish_shadow(k,turn,decision,status):
    updated=False
    try:
        with LOCK:
            if TURNS.get(k) is not turn: return
            turn.update(decision=decision,status=status)
            record=turn.get("record")
            if record is not None:
                record={**record,"recommended":recommendation(decision),"recommendation_status":status}
                turn["record"]=record
                try:
                    updated=update_latest(k[0],turn["token"],record)
                finally:
                    if turn.get("finalized"):
                        TURNS.pop(k,None)
    except Exception as exc:
        LOG.warning("Ollaya UI update unavailable (%s)",type(exc).__name__)
    if updated: notify(k[0])


def recommendation(decision):
    if not decision: return None
    rec={"model":decision["model"],"effort":decision["effort"],
         "verified":decision["verified_model"],"confidence":decision["confidence"]}
    rec.update({k:decision[k] for k in ("provider","billing","input_price","output_price","quota_remaining_percent","effort_source","benchmark_score","benchmark_coverage","benchmark_date","benchmark_source","benchmark_metrics","effort_evidence","benchmark_source_dates","effort_coverage","quality_required","quality_basis","effective_cost_proxy","cost_basis","complexity","candidate_count","effort_metrics","effort_score","model_proxy_metrics","quality_anchor","requirement_weights","policy") if k in decision})
    return rec

def notify(session_id):
    try:
        if EVENT_CTX and hasattr(EVENT_CTX,"emit_to_session"):
            if EVENT_CTX.emit_to_session(session_id,"updated",{"session_id":session_id}): return
        from hermes_cli.plugin_events import broadcast_plugin_event
        broadcast_plugin_event("ollaya-router","updated",{"session_id":session_id})
    except Exception:
        pass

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
            turn["current_provider"]=provider
            request=kw.get("request")
            if not isinstance(request,dict) or not kw.get("api_request_id"): return None
            if cfg["mode"]=="auto" and not turn["evaluated"] and turn["result"] is not None:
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
        k=key(kw)
        with LOCK:
            turn=TURNS.get(k)
            if not turn: return
            if turn.get("finalized"): return
            turn["finalized"]=True
            COMPLETED[k]=None
            while len(COMPLETED)>128: COMPLETED.popitem(last=False)
            d=turn.get("decision")
            if turn["cfg"]["mode"]=="shadow":
                record=turn.get("record")
                if record is not None:
                    record={**record,"actual":turn.get("actual"),"completed":True}
                    turn["record"]=record
                    try:
                        update_latest(k[0],turn["token"],record)
                    finally:
                        if turn["status"]!="pending":
                            TURNS.pop(k,None)
                elif turn["status"]!="pending":
                    TURNS.pop(k,None)
            else:
                TURNS.pop(k,None)
                if not turn.get("actual"): return
                store_latest(k[0],{"mode":turn["cfg"]["mode"],"decision_model":turn["cfg"]["decision_model"],
                    "actual":turn["actual"],"recommended":recommendation(d),"timestamp":time.time(),
                    "turn_token":turn["token"],"recommendation_status":"ready" if d else "no_route","completed":True})
        notify(k[0])
    except Exception:
        LOG.warning("Ollaya UI metadata unavailable")

def router_command(raw_args):
    raw=raw_args.strip()
    value=raw.lower()
    if value in ("benchmarks","benchmarks refresh"):
        data=load_evidence(force=value.endswith("refresh"))
        if not data: return "Benchmark data unavailable"
        return f'{data.get("source","Benchmark data")}: {len(data["profiles"])} model profiles; '+"; ".join(f"{name}: {date}" for name,date in data.get("source_dates",{}).items())
    if value=="catalog" or value.startswith("catalog "):
        cfg=config()
        if not cfg.get("discover_models",True):
            return "Ollaya model inventory: static configured catalog"
        snapshot=get_catalog(cfg,force=True)
        if snapshot is None: return "Hermes model inventory unavailable"
        if value.startswith("catalog "):
            provider=value.split(None,1)[1]
            rows=[m for m in snapshot["models"] if m["provider"].lower()==provider]
            if not rows: return "No selectable models for "+provider
            return "Ollaya model inventory — "+provider+"\n"+"\n".join(
                f'{m["id"]}: {", ".join(m["native_efforts"])} ({m["effort_source"]}); {m["billing"]}; quota '+(
                    f'{m["quota"]:.2f}% left' if m["quota"] is not None else "unknown") + (f' ({m["quota_scope"][6:]} pool)' if m.get("quota_scope","").startswith("group:") else "") for m in rows[:50])
        return "Hermes model inventory (selectable/listed): "+("; ".join(
            f'{p["provider"]}: {p["available"]}/{p["listed"]}' for p in snapshot["providers"]) or "(none)")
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
        return "Usage: /router [status|manual|shadow|auto|models|model NAME|catalog [PROVIDER]|benchmarks [refresh]]"
    try:
        cfg=set_mode(modes[value])
        return "Ollaya: "+{"off":"Manual","shadow":"Shadow","auto":"Auto"}[cfg["mode"]]+(" (next turn)" if runtime_ready(cfg) else " (local model setup required)")
    except ValueError as exc:
        return str(exc)

def register(ctx):
    global EVENT_CTX
    EVENT_CTX=ctx
    ctx.register_hook("pre_llm_call",pre_llm_call)
    ctx.register_middleware("llm_request",llm_request)
    ctx.register_hook("post_api_request",post_api_request)
    ctx.register_hook("post_llm_call",post_llm_call)
    ctx.register_command("router",router_command,description="Select Ollaya routing mode",args_hint="[status|manual|shadow|auto|models|model NAME|catalog [PROVIDER]|benchmarks [refresh]]")
