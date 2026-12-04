"""Local Ollaya client, using the native typed-decision API."""
import json
import math
import time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

BASE = "http://127.0.0.1:11435"
QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text())
COMPLEXITY_QUESTIONS = json.loads((Path(__file__).parent / "questions.complexity.json").read_text())
TASK_V2_QUESTIONS = json.loads((Path(__file__).parent / "questions.task-v2.json").read_text())

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

OPENER = build_opener(ProxyHandler({}), NoRedirect())

def request(path, payload=None, timeout=2):
    data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    with OPENER.open(Request(BASE+path, data=data, headers={"Content-Type":"application/json"}), timeout=timeout) as response:
        return json.loads(response.read(1024*1024+1))

def models():
    try:
        return sorted({m["name"] for m in request("/api/tags")["models"] if isinstance(m.get("name"),str)})
    except Exception:
        return []

def normalize(result, questions=None):
    questions = QUESTIONS if questions is None else questions
    if result.get("state_truncated") or result.get("refusal"):
        raise ValueError("Incomplete decision")
    answers={}
    for name,q in questions.items():
        a=result["answers"][name]
        if a.get("type")!="choice":
            raise ValueError("Unexpected answer type")
        probs=a["probabilities"]
        if set(probs)!=set(q["criteria"]) or any(not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1 for p in probs.values()) or abs(sum(probs.values())-1)>0.01:
            raise ValueError("Invalid probabilities")
        label=a["choice"]
        if label not in probs or probs[label]+0.0001<max(probs.values()):
            raise ValueError("Invalid choice")
        answers[name]={"value":label,"confidence":probs[label],"probabilities":probs}
    return answers

def decide(state, model, timeout=15, rubric="legacy"):
    questions={"legacy":QUESTIONS,"complexity-v1":COMPLEXITY_QUESTIONS,"task-v2":TASK_V2_QUESTIONS}[rubric]
    start=time.monotonic()
    result=request("/api/decide", {"model":model,"state":state,"questions":questions,"keep_alive":"60s"},timeout=timeout)
    return {"answers":normalize(result,questions),"ms":round((time.monotonic()-start)*1000)}
