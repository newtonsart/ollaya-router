"""Offline route evaluation: only loopback classifier and existing JSON caches.

The fixture has synthetic model availability, tool/context support, and quotas.
Never calls Hermes inventory, account usage, an LLM provider or benchmark refresh.
Reference labels are engineering judgments, not empirical success probabilities.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("offline_router_eval",ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
plugin=importlib.util.module_from_spec(spec);sys.modules[spec.name]=plugin;spec.loader.exec_module(plugin)
from offline_router_eval.ollaya_client import decide
from offline_router_eval.evidence import merge_sources
from offline_router_eval.benchmark_policy import choose_benchmark,requirements

def fixture(codex=80,gemini=80,claude=80):
    rows=[]
    for mid,es in [
      ("gpt-6.2-sol","low medium high xhigh max"),("gpt-6.2-astra","low medium high xhigh max"),
      ("gpt-6.1-terra","none low medium high xhigh"),("gpt-6.1-sol","low medium high xhigh max"),
      ("gpt-6-astra","low medium high xhigh max"),("gpt-6-sol","none low medium high xhigh max"),
      ("gpt-6-luna","none low medium high xhigh max"),("gpt-5.6-luna","none low medium high xhigh max"),
      ("gemini-4-neon","low medium high xhigh"),("gemini-4-carbon","low medium high"),
      ("gemini-4-hydrogen","low medium high xhigh"),("claude-opus-5-5","low medium high"),
      ("claude-sonnet-5-5","low medium high")]:
        is_codex=mid.startswith("gpt")
        quota=codex if is_codex else gemini if mid.startswith("gemini") else claude
        rows.append({"id":mid,"provider":"openai-codex" if is_codex else "antigravity-subscription-directsdk",
          "billing":"included","native_tools":2,"native_context":2,"efforts":es.split(),
          "quota":quota,"quota_scope":"simulated"})
    return {"models":rows}

def reference(c):
    values={"task":c["task"],"difficulty":"simple" if c["max"]<=1 else "moderate" if c["max"]<=2 else "hard",
            "tools":c["tools"],"context":"short","precision":"normal"}
    return {k:{"value":v,"confidence":1.0} for k,v in values.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="decima:small")
    parser.add_argument("--rubric",default="complexity-v1",choices=["legacy","complexity-v1","task-v2"])
    parser.add_argument("--cache-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--input",type=Path,help="Replay existing local classifier answers, no inference")
    parser.add_argument("--strategy",default="frontier",choices=["frontier","adequacy-v1"])
    parser.add_argument("--cases",type=Path,default=ROOT/"benchmarks/offline_cases.json")
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--count",type=int,default=100)
    args=parser.parse_args()
    evidence=merge_sources(*[json.loads((args.cache_dir/name).read_text()) for name in ("benchmark-cache.json","benchmark-heaven-cache.json")])
    assert evidence
    cfg=json.loads((ROOT/"router.defaults.json").read_text())
    cfg["benchmark_strategy"]=args.strategy
    cases=json.loads(args.cases.read_text())[args.start:args.start+args.count]
    saved={x["id"]:x for x in map(json.loads,args.input.read_text().splitlines())} if args.input else {}
    with args.output.open("w") as out:
        for c in cases:
            result=saved[c["id"]]["classification"] if args.input else decide(c.get("history",[])+[{"role":"user","content":c["prompt"]}],args.model,timeout=15,rubric=args.rubric)
            a=result["answers"]
            d=choose_benchmark(a,cfg,fixture(),evidence)
            oracle=choose_benchmark(reference(c),cfg,fixture(),evidence)
            scenarios={name:choose_benchmark(a,cfg,fixture(*q),evidence) for name,q in {"codex_low":(10,80,80),"gemini_low":(80,10,80),"codex_empty":(0,80,80)}.items()}
            rec={"id":c["id"],"classification":result,"decision":d,"reference_decision":oracle,"scenarios":scenarios}
            out.write(json.dumps(rec)+"\n");out.flush()
            label=lambda x: (x["model"],x["effort"],x["benchmark_score"],x["quality_required"],x["effective_cost_proxy"]) if x else None
            print(c["id"],"task",a["task"]["value"],"difficulty",d["complexity"] if d else None,"tools",a["tools"]["value"],"recommendation",label(d),"reference",label(oracle),flush=True)

if __name__=="__main__":main()
