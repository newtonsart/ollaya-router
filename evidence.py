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
HEAVEN_URL="https://benchmarkheaven.com/api/dataset"
HEAVEN_SOURCE="Benchmark Heaven"
SCHEMA=3
TTL=86400
MAX_AGE=7*TTL
MAX_BYTES=64*1024*1024
LOG=logging.getLogger(__name__)
# Fixed, cross-model comparable panels. Missing evidence remains missing.
PANELS={
 "coding":("livebench_coding","cursorbench_4_0_score","aa_scicode","aa_frontiercode_2","epoch_mirrorcode","bh_scicode_1_0_1"),
 "agentic":("livebench_long_agentic","epoch_apex_agents","aa_terminal_bench_4","bh_terminal_4_timeouts","bh_automation_1_0_6"),
 "research":("livebench_research",),
 "reasoning":("livebench_reasoning","epoch_arc_agi_2","epoch_dtbench","epoch_lmca"),
 "tools":("livebench_browser","bfcl_overall_accuracy","toolathlon_verified_pass1","aa_tau2","bh_automation_1_0_6"),
 "context":("aa_long_context_reasoning","bh_lcr_1_1"),
 "writing":("arena_creative_writing_elo",),
 "conversation":("arena_text_elo",),
}
METRICS=set(sum(PANELS.values(),()))
ALLOWED_SOURCES={"livebench","cursorbench","epoch","bfcl","toolathlon","aa-api","arena"}
_cache={}
_last_attempt={}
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
            p["base"][metric]=[val,effort,row[2],row[1]]
        if effort:
            p["efforts"].setdefault(effort,{})[metric]=[val,effort,row[2],row[1]]
    for mid,p in profiles.items():
        price=(model_info[mid].get("pricing") or {}).get("outputPerM")
        if isinstance(price,(int,float)) and not isinstance(price,bool) and math.isfinite(price) and price>=0:
            p["reference_output_price"]=price
    if not profiles: raise ValueError("No compatible benchmark rows")
    return {"schema":SCHEMA,"generated_at":payload["generatedAt"],"fetched_at":time.time(),"profiles":profiles}

# Separate versioned boards; no pooling across benchmark versions or harnesses.
HEAVEN_METRICS={
    "aa-scicode::1.0.1":"bh_scicode_1_0_1",
    "aa-terminal-bench::4.0-upstream-timeouts":"bh_terminal_4_timeouts",
    "aa-automationbench::1.0.6":"bh_automation_1_0_6",
    "aa-lcr::1.1":"bh_lcr_1_1",
}

def parse_heaven(payload):
    models={m["id"]:m for m in payload["models"] if isinstance(m.get("id"),str)}
    profiles={}
    for mid,m in models.items():
        family=m.get("family_key")
        if not isinstance(family,str) or not family: continue
        variant=m.get("variant")
        effort="none" if variant=="non-reasoning" else variant
        if effort not in EFFORTS: continue
        aa=(m.get("token_efficiency") or {}).get("aa") or {}
        tokens=aa.get("tokens_per_task") or {}
        value=(tokens.get("value") or {}).get("output")
        version=tokens.get("index_version")
        # No default-variant assignment, inferred aliases or measured/derived mix.
        if (aa.get("status")=="available" and aa.get("source_variant")==effort
            and tokens.get("basis")=="measured" and isinstance(version,str) and version
            and isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0):
            p=profiles.setdefault(family,{"base":{},"efforts":{},"token_usage":{}})
            p["token_usage"][effort]={"output":value,"suite":"aa-intelligence-index:"+version,
                                     "observed_at":tokens.get("collected_at"),"url":tokens.get("url")}
    latest={}
    for r in payload["benchmark_results"]["observations"]:
        metric=HEAVEN_METRICS.get(r.get("benchmark_id"))
        subject=r.get("subject") or {}
        model=models.get(subject.get("model_id"))
        if not metric or not model or r.get("basis")!="measured" or subject.get("harness"): continue
        family=model.get("family_key")
        variant=model.get("variant")
        if not isinstance(family,str) or not family or variant not in (*EFFORTS,"non-reasoning","default"): continue
        if subject.get("variant") and subject["variant"]!=variant: continue
        value=r.get("value")
        if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value): continue
        if r.get("unit")=="percent": value/=100
        elif r.get("unit")!="fraction": continue
        if not 0<=value<=1: continue
        effort="none" if variant=="non-reasoning" else variant if variant in EFFORTS else ""
        source=r.get("source") or {}
        stamp=source.get("retrieved_at") or ""
        url=source.get("url") or ""
        key=(family,metric,effort)
        if key not in latest or stamp>latest[key][0]:
            latest[key]=(stamp,value,url)
    for (family,metric,effort),(stamp,value,url) in latest.items():
        p=profiles.setdefault(family,{"base":{},"efforts":{},"token_usage":{}})
        row=[value,effort,url,stamp]
        old=p["base"].get(metric)
        if old is None or (not effort and old[1]) or (bool(effort)==bool(old[1]) and value>old[0]):
            p["base"][metric]=row
        if effort: p["efforts"].setdefault(effort,{})[metric]=row
    if not profiles: raise ValueError("No compatible Benchmark Heaven rows")
    return {"schema":SCHEMA,"generated_at":payload["generated_at"],"fetched_at":time.time(),"profiles":profiles}

def _fetch(name,url,parser,force):
    now=time.time()
    path=data_dir()/("benchmark-cache.json" if name=="llmbenchmark" else "benchmark-heaven-cache.json")
    if name not in _cache and path.is_file():
        try:
            candidate=json.loads(path.read_text())
            if candidate.get("schema")==SCHEMA: _cache[name]=candidate
        except Exception: pass
    cached=_cache.get(name)
    if not force and cached and 0<=now-cached.get("fetched_at",0)<TTL: return cached
    if force or now-_last_attempt.get(name,0)>3600:
        _last_attempt[name]=now
        try:
            opener=build_opener(ProxyHandler({}),NoRedirect())
            with opener.open(Request(url,headers={"User-Agent":"Ollaya-Router/0.7","Accept":"application/json"}),timeout=15) as res:
                raw=res.read(MAX_BYTES+1)
            if len(raw)>MAX_BYTES: raise ValueError("Benchmark dataset too large")
            parsed=parser(json.loads(raw))
            fd,tmp=tempfile.mkstemp(prefix=".bench-",dir=path.parent)
            try:
                with os.fdopen(fd,"w") as f: json.dump(parsed,f,separators=(",",":"))
                os.replace(tmp,path)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
            _cache[name]=cached=parsed
        except Exception as exc:
            LOG.warning("Benchmark refresh unavailable for %s (%s)",name,type(exc).__name__)
    return cached if cached and 0<=time.time()-cached.get("fetched_at",0)<MAX_AGE else None

def merge_sources(primary,secondary):
    if not primary and not secondary: return None
    profiles={}
    for mid,p in (primary or {}).get("profiles",{}).items():
        profiles[mid]={**p,"base":dict(p["base"]),"efforts":{e:dict(v) for e,v in p["efforts"].items()}}
    lookup={}
    for mid in profiles:
        lookup.setdefault(normalize_id(mid.rsplit("/",1)[-1]),[]).append(mid)
    for family,p in (secondary or {}).get("profiles",{}).items():
        matches=lookup.get(normalize_id(family),[])
        # Ambiguous families are deliberately not joined.
        if len(matches)>1: continue
        mid=matches[0] if matches else family
        dest=profiles.setdefault(mid,{"base":{},"efforts":{}})
        dest["base"].update(p["base"])
        for e,v in p["efforts"].items(): dest["efforts"].setdefault(e,{}).update(v)
        dest["token_usage"]=dict(p.get("token_usage",{}))
    dates={n:v["generated_at"] for n,v in (("llmbenchmark",primary),("benchmark_heaven",secondary)) if v}
    return {"profiles":profiles,"generated_at":max(dates.values()),"source_dates":dates,
            "source": " + ".join(n for n,v in ((SOURCE,primary),(HEAVEN_SOURCE,secondary)) if v)}

def load(force=False):
    with _LOCK:
        primary=_fetch("llmbenchmark",URL,parse,force)
        secondary=_fetch("benchmark_heaven",HEAVEN_URL,parse_heaven,force)
        return merge_sources(primary,secondary)

def profile_for(model,profiles):
    mid=model["id"]
    if mid in profiles: return profiles[mid]
    if "/" in mid:
        matches=[p for name,p in profiles.items() if normalize_id(name)==normalize_id(mid)]
        return matches[0] if len(matches)==1 else None
    key=normalize_id(mid.rsplit("/",1)[-1])
    matches=[p for name,p in profiles.items() if normalize_id(name.rsplit("/",1)[-1])==key]
    return matches[0] if len(matches)==1 else None
