import importlib.util
import sys
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("benchmark_test_plugin",ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
plugin=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=plugin
spec.loader.exec_module(plugin)
from benchmark_test_plugin.evidence import parse, profile_for, parse_heaven, merge_sources
from benchmark_test_plugin.benchmark_policy import choose_benchmark, quality, effort_value, cost_factors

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
        self.assertEqual(d["effort_evidence"],"complexity_fallback")
    def test_exact_variants(self):
        p=profile(.9)
        p["efforts"]={"low":{"cursorbench_4_0_score":[.5]},"medium":{"cursorbench_4_0_score":[.8]},"high":{"cursorbench_4_0_score":[.82]}}
        d=self.route({"x/a":p},[model("a","p")])
        self.assertEqual(d["effort"],"medium")
        self.assertEqual(d["effort_evidence"],"measured")
    def test_parse(self):
        rows=[{"modelId":"x/a","metric":"livebench_coding","source":"livebench","unit":"ratio","value":.8,"observedAt":"2026-12-03","sourceUrl":"https://livebench.ai","setting":"High"},
              {"modelId":"x/a","metric":"livebench_coding","source":"livebench","unit":"ratio","value":.4,"observedAt":"2026-12-03","setting":"Low"},
              {"modelId":"x/a","metric":"livebench_coding","source":"livebench","unit":"ratio","value":float("nan")}]
        p=parse({"models":[{"id":"x/a","pricing":{"outputPerM":2}}],"scores":rows,"generatedAt":"2026-12-03"})["profiles"]["x/a"]
        self.assertEqual(p["efforts"]["low"]["livebench_coding"][0],.4)
        self.assertEqual(p["base"]["livebench_coding"][0],.8)
        self.assertEqual(p["reference_output_price"],2)

    def test_joint_stronger_model_low_beats_weaker_high(self):
        a,b=profile(.8),profile(.9)
        for p,values in ((a,(.4,.7,.9)),(b,(.94,.95,.95))):
            p["efforts"]={e:{"cursorbench_4_0_score":[v]} for e,v in zip(("low","medium","high"),values)}
        d=self.route({"x/a":a,"y/b":b},[model("a","p"),model("b","q")],
                     answer(reasoning="high",intent="problem"))
        self.assertEqual((d["model"],d["effort"]),("b","low"))
        self.assertEqual(d["quality_basis"],"joint")
        self.assertGreaterEqual(d["benchmark_score"],d["quality_required"])

    def test_complexity_tightens_quality_requirement(self):
        p=profile(.8)
        p["efforts"]={e:{"cursorbench_4_0_score":[v]} for e,v in zip(("low","medium","high"),(.65,.73,.78))}
        self.assertEqual(self.route({"x/a":p},[model("a","p")])["effort"],"low")
        d=self.route({"x/a":p},[model("a","p")],answer(reasoning="high",intent="problem"))
        self.assertEqual(d["effort"],"high")

    def test_quota_scarcity_and_price(self):
        profiles={"x/a":profile(.9,price=1),"y/b":profile(.9,price=2)}
        self.assertEqual(self.route(profiles,[model("a","p",20),model("b","q",90)])["model"],"b")
        self.assertEqual(self.route(profiles,[model("a","p",90),model("b","q",90)])["model"],"a")

    def test_no_secondary_only_effort_downgrade(self):
        p=profile(.95)
        p["efforts"]={e:{"epoch_arc_agi_2":[.99]} for e in ("low","medium","high")}
        d=self.route({"x/a":p},[model("a","p")],answer(reasoning="high",intent="problem"))
        self.assertEqual(d["effort"],"high")
        self.assertEqual(d["quality_basis"],"model_proxy")
        self.assertEqual(d["effort_evidence"],"complexity_fallback")

    def test_sparse_primary_curve_is_local_not_joint(self):
        a,b,c=profile(.95),profile(.7),profile(.7)
        a["efforts"]={"low":{"cursorbench_4_0_score":[.91]},"high":{"cursorbench_4_0_score":[.92]}}
        d=self.route({"x/a":a,"y/b":b,"z/c":c},[model("a","p"),model("b","q"),model("c","r")],
                     answer(reasoning="high",intent="problem"))
        self.assertEqual((d["model"],d["effort"]),("a","low"))
        self.assertEqual(d["effort_evidence"],"within_model_measured")
        self.assertEqual(d["quality_basis"],"model_proxy")

    def test_interpolation_not_extrapolation(self):
        p={"efforts":{"low":{"x":[.5]},"high":{"x":[.9]}}}
        self.assertEqual(effort_value(p,"x","low"),(.5,"measured"))
        v,k=effort_value(p,"x","medium")
        self.assertAlmostEqual(v,.7)
        self.assertEqual(k,"interpolated")
        self.assertEqual(effort_value(p,"x","none"),(None,None))
        self.assertEqual(effort_value(p,"x","max"),(None,None))

    def test_measured_cost_common_suite(self):
        a,b=profile(.9),profile(.9)
        a["token_usage"]={"low":{"output":2000,"suite":"test:1"}}
        b["token_usage"]={"low":{"output":1000,"suite":"test:1"}}
        d=self.route({"x/a":a,"y/b":b},[model("a","p"),model("b","q")])
        self.assertEqual(d["model"],"b")
        self.assertEqual(d["cost_basis"],"benchmark_output_tokens")
        b["token_usage"]["low"]["suite"]="test:2"
        d=self.route({"x/a":a,"y/b":b},[model("a","p"),model("b","q")])
        self.assertNotEqual(d["cost_basis"],"benchmark_output_tokens")

    def test_paired_cost_factors(self):
        p={"token_usage":{"low":{"output":100,"suite":"x"},"high":{"output":400,"suite":"x"}}}
        self.assertEqual(cost_factors([p,p,p])["high"],(6.0,"paired_effort_proxy"))
        self.assertEqual(cost_factors([p])["high"],(3.0,"ordinal_effort_proxy"))

    def test_heaven_exact_variant_and_merge(self):
        m={"id":"a::low","family_key":"a","variant":"low","token_efficiency":{"aa":{
            "status":"available","source_variant":"low","tokens_per_task":{"value":{"output":1000},
                "index_version":"5.0.1","basis":"measured","collected_at":"2026-11-04","url":"https://artificialanalysis.ai"}}}}
        row={"benchmark_id":"aa-scicode::1.0.1","subject":{"model_id":"a::low","variant":"low"},
             "basis":"measured","unit":"fraction","value":.8,
             "source":{"retrieved_at":"2026-11-04","url":"https://artificialanalysis.ai"}}
        data=parse_heaven({"models":[m],"generated_at":"2026-12-03","benchmark_results":{"observations":[row,
            {**row,"basis":"derived","value":.99},{**row,"subject":{**row["subject"],"variant":"high"},"value":.99},
            {**row,"subject":{**row["subject"],"harness":"other"},"value":.99}]}})
        p=data["profiles"]["a"]
        self.assertEqual(p["efforts"]["low"]["bh_scicode_1_0_1"][0],.8)
        self.assertEqual(p["token_usage"]["low"]["output"],1000)
        merged=merge_sources({"profiles":{"x/a":profile(.9)},"generated_at":"2026-12-02"},data)
        self.assertEqual(len(merged["profiles"]),1)
        self.assertEqual(merged["profiles"]["x/a"]["base"]["livebench_coding"][0],.9)
        self.assertEqual(merged["profiles"]["x/a"]["efforts"]["low"]["bh_scicode_1_0_1"][0],.8)
        self.assertEqual(len(merged["source_dates"]),2)

    def test_independent_refresh_and_stale_fallback(self):
        ev=sys.modules[spec.name+".evidence"]
        now=2_000_000_000
        def snapshot(date):
            return {"schema":ev.SCHEMA,"generated_at":date,"fetched_at":ev.time.time(),
                    "profiles":{"x/a":profile(.9)}}
        with tempfile.TemporaryDirectory() as td, patch.object(ev,"data_dir",return_value=Path(td)), \
             patch.object(ev,"_cache",{}), patch.object(ev,"_last_attempt",{}), \
             patch.object(ev.time,"time",return_value=now) as clock, \
             patch.object(ev,"build_opener") as build, \
             patch.object(ev,"parse",side_effect=lambda d:snapshot(d["date"])), \
             patch.object(ev,"parse_heaven",side_effect=lambda d:snapshot(d["date"])):
            opener=build.return_value
            def response(req,timeout):
                if req.full_url==ev.URL:
                    return io.BytesIO(json.dumps({"date":"primary-1"}).encode())
                return io.BytesIO(json.dumps({"date":"secondary-1"}).encode())
            opener.open.side_effect=response
            self.assertEqual(len(ev.load()["source_dates"]),2)
            self.assertEqual(opener.open.call_count,2)
            ev.load()
            self.assertEqual(opener.open.call_count,2)
            clock.return_value=now+ev.TTL+1
            def partial(req,timeout):
                if req.full_url==ev.URL: raise OSError("test outage")
                return io.BytesIO(json.dumps({"date":"secondary-2"}).encode())
            opener.open.side_effect=partial
            with self.assertLogs(ev.LOG,level="WARNING"):
                dates=ev.load()["source_dates"]
            self.assertEqual(dates,{"llmbenchmark":"primary-1","benchmark_heaven":"secondary-2"})
            ev.load()
            self.assertEqual(opener.open.call_count,4)
            clock.return_value=now+ev.MAX_AGE+1
            with self.assertLogs(ev.LOG,level="WARNING"):
                dates=ev.load()["source_dates"]
            self.assertEqual(dates,{"benchmark_heaven":"secondary-2"})
            self.assertTrue((Path(td)/"benchmark-cache.json").exists())
            self.assertTrue((Path(td)/"benchmark-heaven-cache.json").exists())

    def test_intrinsic_difficulty_does_not_force_high_for_tools(self):
        from benchmark_test_plugin.benchmark_policy import requirements
        a=answer(task="research",tools="complex")
        del a["reasoning"]
        del a["intent"]
        a["difficulty"]={"value":"simple","confidence":.95}
        task,w,complexity,tools,context,tolerance=requirements(a,self.cfg)
        self.assertEqual((task,complexity,tools,tolerance),("research",1,2,.12))
        a["tools"]["value"]="none"
        self.assertEqual(requirements(a,self.cfg)[3],1)

    def test_optional_rubric_validates_distributions(self):
        client=sys.modules[spec.name+".ollaya_client"]
        q=client.COMPLEXITY_QUESTIONS
        response={"answers":{name:{"type":"choice","choice":next(iter(item["criteria"])),
                    "probabilities":{v:float(i==0) for i,v in enumerate(item["criteria"])}}
                    for name,item in q.items()}}
        normalized=client.normalize(response,q)
        self.assertEqual(normalized["difficulty"]["value"],"simple")
        with self.assertRaises(ValueError):
            client.normalize({**response,"state_truncated":True},q)

    def test_context_is_only_a_native_capability_constraint(self):
        from benchmark_test_plugin.benchmark_policy import requirements
        a=answer(context="long")
        self.assertNotIn("context",requirements(a,self.cfg)[1])
        p=profile(.95)
        p["base"]["aa_long_context_reasoning"]=[.01]
        r=profile(.8)
        r["base"]["aa_long_context_reasoning"]=[1.]
        models=[{**model("a","p"),"native_context":1},model("b","q")]
        d=self.route({"x/a":p,"y/b":r},models,a)
        self.assertEqual(d["model"],"b")
        self.assertNotIn("context",d["benchmark_metrics"])
        models[0]["native_context"]=2
        d=self.route({"x/a":p,"y/b":r},models,a)
        self.assertEqual(d["model"],"a")

    def test_no_context_metrics_in_catalog_panel(self):
        from benchmark_test_plugin.evidence import PANELS,METRICS,HEAVEN_METRICS
        self.assertEqual(len(PANELS),7)
        self.assertNotIn("aa_long_context_reasoning",METRICS)
        self.assertNotIn("aa-lcr::1.1",HEAVEN_METRICS)


    def test_adaptive_cost_prefers_adequate_model_on_simple_task(self):
        from benchmark_test_plugin.benchmark_policy import adequacy_requirements
        cfg={**self.cfg,"benchmark_strategy":"adequacy-v1"}
        models=[{**model("cheap","p"),"efforts":["none","low","medium","high"]},model("mid","q"),model("best","q")]
        evidence={"generated_at":"2026-12-03","profiles":{
          "p/cheap":profile(.72,price=1),"q/mid":profile(.83,price=4),"q/best":profile(.95,price=10)}}
        a=answer(task="coding",difficulty="simple")
        self.assertEqual(adequacy_requirements(a,cfg)[1],{"coding":1.})
        simple=choose_benchmark(a,cfg,{"models":models},evidence)
        self.assertEqual((simple["model"],simple["effort"]),("cheap","none"))
        self.assertEqual(simple["effort_evidence"],"simple_complexity_fallback")
        hard=choose_benchmark(answer(task="coding",difficulty="hard"),cfg,{"models":models},evidence)
        self.assertGreater(hard["quality_required"],simple["quality_required"])
        self.assertEqual(hard["model"],"best")
        self.assertNotEqual(choose_benchmark(a,cfg,{"models":[{**models[0],"quota":0},*models[1:]]},evidence)["model"],"cheap")

    def test_adaptive_difficulty_distribution(self):
        from benchmark_test_plugin.benchmark_policy import adequacy_requirements
        a=answer(difficulty="moderate")
        a["difficulty"]={"value":"moderate","confidence":.44,
            "probabilities":{"simple":.41,"moderate":.44,"hard":.08,"exceptional":.07}}
        self.assertEqual(adequacy_requirements(a,self.cfg)[2],1)
        a["difficulty"]={"value":"moderate","confidence":.45,
            "probabilities":{"simple":.04,"moderate":.45,"hard":.42,"exceptional":.09}}
        self.assertEqual(adequacy_requirements(a,self.cfg)[2],3)
        a["difficulty"]={"value":"simple","confidence":.9}
        a["precision"]={"value":"critical","confidence":.95}
        self.assertEqual(adequacy_requirements(a,self.cfg)[2],3)

    def test_adaptive_uses_relevant_metric_before_coverage_max(self):
        from benchmark_test_plugin.benchmark_policy import metric_panel
        rows=[]
        for i in range(5):
            p=profile(.8)
            p["base"]["epoch_arc_agi_2"]=[.95]
            if i>=3: p["base"].pop("livebench_reasoning")
            rows.append((model(str(i),"p"),p,90,["low","high"]))
        panel,selected=metric_panel(rows,"reasoning",{"reasoning":1.})
        self.assertEqual(panel,{"reasoning":"livebench_reasoning"})
        self.assertEqual(len(selected),3)

    def test_adaptive_joint_never_double_counts_automation(self):
        from benchmark_test_plugin.benchmark_policy import metric_panel,joint_panel
        rows=[]
        for i in range(3):
            p={"base":{"bh_automation_1_0_6":[.8],"livebench_browser":[.7]},
               "efforts":{"low":{"bh_automation_1_0_6":[.7]},"high":{"bh_automation_1_0_6":[.9]}}}
            rows.append((model(str(i),"p"),p,90,["low","high"]))
        weights={"agentic":1.,"tools":1.}
        base,selected=metric_panel(rows,"agentic",weights)
        self.assertEqual(len(set(base.values())),len(base))
        exact,_=joint_panel(selected,"agentic",weights,base,prioritized=True)
        self.assertEqual(exact,{"agentic":"bh_automation_1_0_6"})
        panel={**base,**exact}
        self.assertEqual(len(set(panel.values())),len(panel))

    def test_adaptive_threshold_counts_each_model_once(self):
        from benchmark_test_plugin.benchmark_policy import adequacy_threshold
        a,b,c=model("a","p"),model("b","p"),model("c","p")
        ranked=[(a,{},90,"low",.6),(b,{},90,"low",.8),(c,{},90,"low",.95)]
        required=adequacy_threshold(ranked,1,.12)
        self.assertAlmostEqual(required,.68)
        self.assertEqual(required,adequacy_threshold(ranked+[ranked[-1]]*10,1,.12))
        self.assertGreater(adequacy_threshold(ranked,3,.025),required)
