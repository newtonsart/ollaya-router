"""Synthetic classifier calibration; no real user prompts or external inference."""
import argparse, importlib.util, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ollaya_eval",ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
plugin=importlib.util.module_from_spec(spec);sys.modules[spec.name]=plugin;spec.loader.exec_module(plugin)
from ollaya_eval.ollaya_client import decide
from ollaya_eval.benchmark_policy import requirements
from ollaya_eval.policy import EFFORTS

def summarize(records,cases,cfg):
    by_id={c["id"]:c for c in cases}
    counts=dict(in_range=0,over=0,under=0,task=0,tools=0,failed=0)
    lat=[]
    for row in records:
        if "answers" not in row:
            counts["failed"]+=1
            continue
        a=row["answers"];c=by_id[row["id"]]
        _,_,r,_,_,_=requirements(a,cfg)
        counts["in_range" if c["min"]<=r<=c["max"] else "over" if r>c["max"] else "under"]+=1
        counts["task"]+=a["task"]["value"] in c["tasks"]
        counts["tools"]+=a["tools"]["value"]==c["tools"]
        lat.append(row["ms"])
    return {**counts,"median_ms":statistics.median(lat) if lat else None}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--split",choices=["dev","holdout"],required=True)
    parser.add_argument("--rubric",choices=["legacy","complexity-v1"],default="legacy")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    cases=[c for c in json.loads((ROOT/"benchmarks/joint_cases.json").read_text()) if c["split"]==args.split]
    cfg=json.loads((ROOT/"router.defaults.json").read_text())
    records=[]
    with args.output.open("w") as out:
        for c in cases:
            try: row={"id":c["id"],**decide([{"role":"user","content":c["prompt"]}],args.model,timeout=15,rubric=args.rubric)}
            except Exception as exc: row={"id":c["id"],"error":type(exc).__name__}
            records.append(row);out.write(json.dumps(row)+"\n");out.flush()
            if "answers" in row:
                a=row["answers"]
                print(c["id"],"complexity",requirements(a,cfg)[2],"task",a["task"]["value"],"tools",a["tools"]["value"],"ms",row["ms"],flush=True)
            else: print(c["id"],row["error"],flush=True)
    print(args.model,args.rubric,args.split,summarize(records,cases,cfg),flush=True)

if __name__=="__main__": main()
