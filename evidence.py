"""Public benchmark evidence. No prompt or account data leaves the host."""
import json
import math
import re
import time
from statistics import median
import logging
import threading
import tempfile
import os
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from .ui_state import data_dir
from .policy import EFFORTS

URL="https://llmbenchmark.ai/data/dataset.json"
SOURCE="LLMBenchmark.ai (CC BY 4.0)"
TTL=86400
MAX_AGE=7*TTL
MAX_BYTES=50*1024*1024
LOG=logging.getLogger(__name__)
# Fixed, cross-model comparable panels. Missing evidence remains missing.
PANELS={
 "coding":("livebench_coding","cursorbench_4_0_score"),
 "agentic":("livebench_long_agentic","epoch_apex_agents"),
 "research":("livebench_research",),
 "reasoning":("livebench_reasoning","epoch_arc_agi_2"),
 "tools":("livebench_browser","bfcl_overall_accuracy","toolathlon_verified_pass1"),
 "context":("aa_long_context_reasoning",),
 "writing":("arena_creative_writing_elo",),
 "conversation":("arena_text_elo",),
}
METRICS=set(sum(PANELS.values(),()))
ALLOWED_SOURCES={"livebench","cursorbench","epoch","bfcl","toolathlon","aa-api","arena"}
_cache=None
_last_attempt=0
_LOCK=threading.Lock()

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def normalize_id(value):
    return re.sub(r"[^a-z0-9]+","-",value.lower()).strip("-")

def parse(payload):
    rows={}
    model_info={m["id"]:m for m in payload["models"] if isinstance(m.get("id"),str)}
    model_ids=set(model_info)
    for r in payload["scores"]:
        mid,metric=r.get("modelId"),r.get("metric")
        val=r.get("value")
        if mid not in model_ids or metric not in METRICS or r.get("source") not in ALLOWED_SOURCES: continue
        if not isinstance(val,(int,float)) or isinstance(val,bool) or not math.isfinite(val): continue
        unit=r.get("unit")
        if unit=="ratio" and 0<=val<=1: pass
        elif unit=="elo" and metric in ("arena_creative_writing_elo","arena_text_elo") and 0<val<4000: pass
        else: continue
        setting=str(r.get("setting","")).strip().lower()
        # Do not infer equivalence for arbitrary token budgets or harnesses.
        effort=setting if setting in EFFORTS else ""
        key=(mid,metric,effort)
        # Prefer latest observation, not a duplicate result with a higher score.
        row=[val,r.get("observedAt",""),r.get("sourceUrl","")]
        if key not in rows or row[1]>rows[key][1]: rows[key]=row
    elo={}
    for (mid,metric,effort),row in rows.items():
        if metric.endswith("_elo"):
            elo.setdefault(metric,{})[mid]=max(row[0],elo.get(metric,{}).get(mid,0))
    profiles={}
    for (mid,metric,effort),row in rows.items():
        val=row[0]
        if metric in elo:
            cohort=sorted(elo[metric].values())
            # Elo expected score versus the same reference population median.
            val=1/(1+10**((median(cohort)-val)/400))
        p=profiles.setdefault(mid,{"base":{},"efforts":{}})
        old=p["base"].get(metric)
        # Prefer unlabelled model-level observations; otherwise best measured
        # configuration is only a model-level proxy, never an effort score.
        if old is None or (not effort and old[1]) or (bool(effort)==bool(old[1]) and val>old[0]):
            p["base"][metric]=[val,effort,row[2]]
        if effort:
            p["efforts"].setdefault(effort,{})[metric]=[val,effort,row[2]]
    for mid,p in profiles.items():
        price=(model_info[mid].get("pricing") or {}).get("outputPerM")
        if isinstance(price,(int,float)) and not isinstance(price,bool) and math.isfinite(price) and price>=0:
            p["reference_output_price"]=price
    if not profiles: raise ValueError("No compatible benchmark rows")
    return {"schema":2,"generated_at":payload["generatedAt"],"fetched_at":time.time(),"profiles":profiles}

def load(force=False):
    with _LOCK:
        return _load(force)

def _load(force=False):
    global _cache,_last_attempt
    now=time.time()
    path=data_dir()/"benchmark-cache.json"
    if _cache is None and path.is_file():
        try: _cache=json.loads(path.read_text())
        except Exception: _cache=None
    if _cache and _cache.get("schema")!=2: _cache=None
    if not force and _cache and 0<=now-_cache.get("fetched_at",0)<TTL: return _cache
    if force or now-_last_attempt>3600:
        _last_attempt=now
        try:
            opener=build_opener(ProxyHandler({}),NoRedirect())
            with opener.open(Request(URL,headers={"User-Agent":"Ollaya-Router/0.6","Accept":"application/json"}),timeout=12) as res:
                raw=res.read(MAX_BYTES+1)
            if len(raw)>MAX_BYTES: raise ValueError("Benchmark dataset too large")
            parsed=parse(json.loads(raw))
            fd,tmp=tempfile.mkstemp(prefix=".bench-",dir=path.parent)
            try:
                with os.fdopen(fd,"w") as f: json.dump(parsed,f,separators=(",",":"))
                os.replace(tmp,path)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
            _cache=parsed
        except Exception as exc:
            LOG.warning("Benchmark refresh unavailable (%s)",type(exc).__name__)
    return _cache if _cache and 0<=time.time()-_cache.get("fetched_at",0)<MAX_AGE else None

def profile_for(model,profiles):
    mid=model["id"]
    if mid in profiles: return profiles[mid]
    if "/" in mid:
        matches=[p for name,p in profiles.items() if normalize_id(name)==normalize_id(mid)]
        return matches[0] if len(matches)==1 else None
    key=normalize_id(mid.rsplit("/",1)[-1])
    matches=[p for name,p in profiles.items() if normalize_id(name.rsplit("/",1)[-1])==key]
    return matches[0] if len(matches)==1 else None
