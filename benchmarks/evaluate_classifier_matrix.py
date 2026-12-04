"""Local-only balanced classifier evaluation, using pre-labelled TSV cases.
Usage: python3 benchmarks/evaluate_classifier_matrix.py dev 0 8
No Hermes session, provider API, or subscription inference is used.
"""
import json,sys,time,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ollaya_client import request,COMPLEXITY_QUESTIONS,TASK_V2_QUESTIONS

def choice(instructions,criteria):
    return {"type":"choice","instructions":instructions,"criteria":criteria}

MAP=dict(answer="conversation",compose="writing",program="coding",retrieve="research",solve="analysis",operate="action")
Q={
 **COMPLEXITY_QUESTIONS,
 "task_v2":TASK_V2_QUESTIONS["task"],
 "task_output":choice("Classify the requested deliverable, not the topic. Giving code is not executing it. Reading data is not changing it.",{
 "conversation":"A direct answer, explanation, definition, or social reply from existing knowledge.",
 "writing":"Natural-language text, rewritten, translated, summarized, or drafted.",
 "coding":"Source code, a command, query, patch, test, or software design delivered to the user.",
 "research":"Read or retrieve facts, files, records, or evidence from an external source, without making changes.",
 "analysis":"A numerical result, logical deduction, proof, or comparison based on given inputs.",
 "action":"Perform a real operation on a file, application, account, system or repository; actually change state or run work."}),
 "task_verbs":choice("Which activity is explicitly requested? Choose the intended end result.",{
 "answer":"Answer, explain, define, discuss, greet.",
 "compose":"Write or revise prose, translate, summarize.",
 "program":"Generate, debug, review, or design code, SQL, commands or tests.",
 "retrieve":"Search, read, look up, inspect records, compare external sources without changing them.",
 "solve":"Calculate, deduce, prove, analyze or compare given facts.",
 "operate":"Actually perform an external action, edit files or records, run commands, configure or send."}),
 "task_examples":choice("Select the task by requested output. Examples illustrate the distinction.",{
 "conversation":"Explain TCP; define a word; answer a factual question; chat.",
 "writing":"Translate a sentence; rewrite a letter; summarize supplied text; draft a report.",
 "coding":"Write a Python function; provide a shell command; fix a C bug; implement an algorithm; design software.",
 "research":"Check my calendar; read an email; search the web; inspect a server without changing it.",
 "analysis":"Compute a percentage; compare given costs; prove a theorem; derive a formula.",
 "action":"Send an email; change a calendar event; edit a real file; install a package; run tests in a repository."}),
 "difficulty_concise":choice("Estimate the cognitive work required for the requested result, ignoring tools and topic labels.",{
 "simple":"One obvious answer, short rewrite, direct lookup, simple calculation or tiny code fragment.",
 "moderate":"Several reasoning steps, routine implementation, explanation, comparison or synthesis.",
 "hard":"Nontrivial novel technical design, diagnosis, advanced derivation or multi-part solution.",
 "exceptional":"Original research or a very difficult expert-level problem with no straightforward solution."}),
 "tools_explicit":choice("Would completing this request require an external tool now? Providing code or advice is not actually running it.",{
 "none":"Respond with text, code, calculation or explanation using only given information or existing knowledge.",
 "simple":"Access one external source, retrieve records or perform one direct operation in an application.",
 "complex":"Consult multiple external sources or execute multiple dependent external operations with verification."})
}
def load_cases():
    counts=collections.Counter()
    rows=[]
    for line in (ROOT/"benchmarks/classifier_matrix.tsv").read_text().splitlines():
        task,difficulty,tools,prompt=line.split("\t",3)
        counts[task]+=1
        i=counts[task]
        rows.append(dict(id=f"{task}-{i:02}",split="dev" if i<=8 else "holdout",task=task,difficulty=difficulty,tools=tools,prompt=prompt))
    assert set(counts.values())=={16} and len(counts)==6
    return rows
def run(split,offset,count):
    cases=[x for x in load_cases() if x["split"]==split]
    # Interleave classes to balance partial runs.
    cases.sort(key=lambda c:(c["id"].rsplit("-",1)[1],c["task"]))
    batch=cases[offset:offset+count]
    out=Path(f"/tmp/ollaya-matrix-{split}-{offset}.jsonl")
    with out.open("w") as f:
        for c in batch:
            start=time.monotonic()
            result=request("/api/decide",{"model":"decima:small","state":[{"role":"user","content":c["prompt"]}],"questions":Q,"keep_alive":"60s"},timeout=15)
            if result.get("state_truncated") or result.get("refusal"):
                raise RuntimeError("Incomplete decision")
            answers=result["answers"]
            if set(answers)!=set(Q):raise RuntimeError("Missing questions")
            row={"case":c,"answers":answers,"ms":round((time.monotonic()-start)*1000)}
            f.write(json.dumps(row)+"\n");f.flush()
    print(split,offset,len(batch),"complete")
if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
