import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("benchmark_test_plugin",ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
plugin=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=plugin
spec.loader.exec_module(plugin)
from benchmark_test_plugin.evidence import parse, profile_for
from benchmark_test_plugin.benchmark_policy import choose_benchmark, quality

def answer(**updates):
    values=dict(task="coding",reasoning="low",intent="routine",tools="none",context="short",precision="normal",urgency="normal")
    values.update(updates)
    return {k:{"value":v,"confidence":.95} for k,v in values.items()}

def model(mid,provider,quota=90):
    return {"id":mid,"provider":provider,"efforts":["low","medium","high"],"native_tools":2,"native_context":2,"billing":"included","quota":quota,"quota_scope":"group"}

def profile(coding,reasoning=.8,price=1):
    return {"base":{"livebench_coding":[coding,"","https://livebench.ai"],"livebench_reasoning":[reasoning,"","https://livebench.ai"]},"efforts":{},"reference_output_price":price}

class BenchmarkTest(unittest.TestCase):
    cfg={"confidence_threshold":.65}
    def route(self,profiles,models,a=None):
        return choose_benchmark(a or answer(),self.cfg,{"models":models},{"profiles":profiles,"generated_at":"2026-12-03"})
    def test_quality_math(self):
        score,cov=quality({"coding":2,"reasoning":1},{"coding":"a","reasoning":"b"},{"a":[.9],"b":[.6]})
        self.assertAlmostEqual(score,.8)
        self.assertEqual(cov,1)
        self.assertEqual(quality({"coding":2,"reasoning":1},{"coding":"a","reasoning":"b"},{"a":[.9]})[1],2/3)
    def test_provider_neutral(self):
        profiles={"x/a":profile(.7),"y/b":profile(.95)}
        self.assertEqual(self.route(profiles,[model("a","openai-codex"),model("b","antigravity")])["model"],"b")
        self.assertEqual(self.route(profiles,[model("b","openai-codex"),model("a","antigravity")])["model"],"b")
    def test_quota_and_capability(self):
        profiles={"x/a":profile(.95),"y/b":profile(.8)}
        self.assertEqual(self.route(profiles,[model("a","p",0),model("b","q")])["model"],"b")
        self.assertIsNone(self.route(profiles,[{**model("a","p"),"native_tools":0}],answer(tools="complex")))
    def test_missing_and_identity(self):
        self.assertIsNone(self.route({"x/a":profile(.8)},[model("unmatched","p")]))
        self.assertIsNone(profile_for(model("a","p"),{"x/a":{},"y/a":{}}))
        self.assertIsNotNone(profile_for(model("claude-sonnet-5-5","p"),{"anthropic/claude-sonnet-5.5":profile(.9)}))
    def test_effort_floor_without_variants(self):
        d=self.route({"x/a":profile(.9)},[model("a","p")])
        self.assertEqual(d["effort"],"low")
        self.assertEqual(d["effort_evidence"],"requirement_floor")
    def test_exact_variants(self):
        p=profile(.9)
        p["efforts"]={"low":{"cursorbench_4_0_score":[.5]},"medium":{"cursorbench_4_0_score":[.8]},"high":{"cursorbench_4_0_score":[.82]}}
        d=self.route({"x/a":p},[model("a","p")])
        self.assertEqual(d["effort"],"medium")
        self.assertEqual(d["effort_evidence"],"measured_variants")
    def test_parse(self):
        rows=[{"modelId":"x/a","metric":"livebench_coding","source":"livebench","unit":"ratio","value":.8,"observedAt":"2026-12-03","sourceUrl":"https://livebench.ai","setting":"High"},
              {"modelId":"x/a","metric":"livebench_coding","source":"livebench","unit":"ratio","value":.4,"observedAt":"2026-12-03","setting":"Low"},
              {"modelId":"x/a","metric":"livebench_coding","source":"livebench","unit":"ratio","value":float("nan")}]
        p=parse({"models":[{"id":"x/a","pricing":{"outputPerM":2}}],"scores":rows,"generatedAt":"2026-12-03"})["profiles"]["x/a"]
        self.assertEqual(p["efforts"]["low"]["livebench_coding"][0],.4)
        self.assertEqual(p["base"]["livebench_coding"][0],.8)
        self.assertEqual(p["reference_output_price"],2)
