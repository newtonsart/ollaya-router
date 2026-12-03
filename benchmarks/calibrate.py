"""Run reproducible, synthetic local routing evaluation; no LLM account needed."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy import choose, EFFORTS
from ollaya_client import decide, models

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((ROOT / "benchmarks/cases.json").read_text())
    cfg = json.loads((ROOT / "router.defaults.json").read_text())
    efforts = {m["id"]: m["efforts"] for m in cfg["models"]}
    if args.model not in models():
        parser.error("Decision model is not installed in Ollaya")
    scores = {}
    with args.output.open("w") as out:
        for case in cases:
            if args.split != "all" and case["split"] != args.split:
                continue
            result = decide([{"role":"user","content":case["prompt"]}],args.model,timeout=30)
            route = choose(result["answers"], cfg, cfg["provider"], "", efforts.get, 84)
            record = {"id":case["id"], "decision_model":args.model,"answers":result["answers"],
                      "route":route,"ms":result["ms"]}
            out.write(json.dumps(record)+"\n")
            out.flush()
            summary=scores.setdefault(case["split"], {"baseline":[0,0,0,0], "current":[0,0,0,0],
                                                      "tentative":0,"latencies":[]})
            for name,effort in (("baseline",case.get("baseline_effort")),("current",route["effort"] if route else None)):
                if effort is None:
                    summary[name][3]+=1
                else:
                    i=EFFORTS.index(effort)
                    summary[name][0 if case["min"]<=i<=case["max"] else 1 if i>case["max"] else 2]+=1
            if route and route.get("confidence")=="tentative":
                summary["tentative"]+=1
            summary["latencies"].append(record["ms"])
            print(case["id"],route["effort"] if route else None,"ms",record["ms"],flush=True)
    for split,s in scores.items():
        print(split,"[in_range,over,under,no_route]",s["baseline"],"->",s["current"],
              "tentative",s["tentative"],"median_ms",statistics.median(s["latencies"]),flush=True)

if __name__ == "__main__":
    main()
