import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("laya_test_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
ui = sys.modules[spec.name + ".ui_state"]
real_start_shadow = plugin.start_shadow

def answers(**overrides):
    values = dict(reasoning="none", task="conversation", precision="normal",
                  tools="none", context="short", urgency="normal", intent="direct")
    values.update(overrides)
    return {key: {"value": value, "confidence": .95} for key, value in values.items()}

class RouterTest(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "router.defaults.json").read_text())
        self.cfg["mode"] = "shadow"
        self.cfg["discover_models"] = False
        self.cfg["benchmark_routing"] = False
        plugin.TURNS.clear()
        plugin.COMPLETED.clear()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data=patch.object(ui,"data_dir",return_value=Path(tmp.name))
        data.start()
        self.addCleanup(data.stop)
        self.inline = patch.object(plugin, "start_shadow", side_effect=lambda k,t,h: plugin.finish_shadow(k,t,h))
        self.inline.start()
        self.addCleanup(self.inline.stop)
        self.quota = patch.object(plugin, "quota_remaining", return_value=84)
        self.quota.start()
        self.addCleanup(self.quota.stop)

    def tearDown(self):
        plugin.TURNS.clear()
        plugin.COMPLETED.clear()

    def choose(self, a=None, quota=84, active=False, provider="openai-codex"):
        efforts = {m["id"]: m["efforts"] for m in self.cfg["models"]}
        return plugin.choose(a or answers(), self.cfg, provider, "manual", efforts.get,
                             quota, active=active)

    def verify_first(self):
        self.cfg["models"][0].update(verified=True, verified_efforts=["low"])
        self.cfg["verified_decision_models"]=[self.cfg["decision_model"]]

    def test_independent_effort(self):
        d = self.choose(answers(reasoning="high"))
        self.assertEqual((d["model"], d["effort"]), ("gpt-6-luna", "high"))

    def test_capability(self):
        d = self.choose(answers(task="research", precision="high"))
        self.assertEqual((d["model"], d["effort"]), ("gpt-6.2-sol", "low"))

    def test_quota_and_provider(self):
        for invalid in (0, -1, 101, float("nan"), float("inf")):
            with self.subTest(quota=invalid):
                self.assertIsNone(self.choose(quota=invalid))
        self.assertIsNone(self.choose(provider="google"))
        self.assertIsNone(self.choose(quota=None, active=True))
        self.assertIsNotNone(self.choose(quota=None))

    def test_verified_effort(self):
        self.assertIsNone(self.choose(active=True))
        self.verify_first()
        self.assertEqual(self.choose(active=True)["effort"], "low")
        self.assertIsNone(self.choose(answers(reasoning="high"), active=True))

    def test_uncertainty(self):
        a = answers()
        a["reasoning"]["confidence"] = .4
        self.assertEqual(self.choose(a)["effort"], "none")

    def test_routine_intent_limits_weak_extreme_reasoning(self):
        a = answers(reasoning="xhigh", intent="routine")
        a["reasoning"]["confidence"] = .40
        self.assertEqual(self.choose(a)["effort"], "medium")
        self.assertEqual(self.choose(a)["confidence"], "supported")

    def test_conflicting_strong_signals_preserve_effort_in_shadow(self):
        a = answers(reasoning="high", intent="routine")
        self.assertEqual(self.choose(a)["effort"], "high")
        self.assertEqual(self.choose(a)["confidence"], "tentative")
        self.verify_first()
        self.cfg["models"][0]["verified_efforts"] = ["high"]
        self.assertIsNone(self.choose(a, active=True))

    def test_ambiguous_intent_does_not_auto_route(self):
        a = answers(reasoning="low", intent="routine")
        a["intent"].update(confidence=.60, probabilities={"routine":.60,"direct":.10,"problem":.30})
        self.assertEqual(self.choose(a)["effort"], "high")
        self.assertEqual(self.choose(a)["confidence"], "tentative")
        self.verify_first()
        self.cfg["models"][0]["verified_efforts"] = ["high"]
        self.assertIsNone(self.choose(a, active=True))

    def test_missing_intent_does_not_auto_route(self):
        a = answers()
        del a["intent"]
        self.verify_first()
        self.assertIsNone(self.choose(a, active=True))

    def test_weak_precision_does_not_escalate_to_critical(self):
        a = answers(precision="high")
        a["precision"].update(confidence=.60, probabilities={"normal":.30,"high":.60,"critical":.10})
        self.assertEqual(self.choose(a)["requirements"]["precision"], "high")

    def test_critical_precision_alone_does_not_force_astra(self):
        a=answers(reasoning="low",intent="problem",task="coding",tools="simple",precision="critical")
        a["reasoning"].update(confidence=.35,probabilities={"none":.08,"low":.35,"medium":.17,"high":.10,"xhigh":.17,"max":.13})
        d=self.choose(a)
        self.assertEqual((d["model"],d["effort"]),("gpt-6.2-sol","high"))
        self.assertEqual(d["confidence"],"tentative")

    def test_critical_precision_with_corroborated_complexity_keeps_astra(self):
        d=self.choose(answers(reasoning="high",intent="problem",task="coding",precision="critical"))
        self.assertEqual((d["model"],d["effort"]),("gpt-6.2-astra","high"))
        self.assertEqual(d["confidence"],"supported")

    def test_ambiguous_critical_precision_abstains_in_auto(self):
        a=answers(reasoning="low",intent="problem",task="coding",precision="critical")
        a["reasoning"]["confidence"]=.35
        self.cfg["verified_decision_models"]=[self.cfg["decision_model"]]
        for m in self.cfg["models"]:
            m.update(verified=True,verified_efforts=m["efforts"])
        self.assertIsNone(self.choose(a,active=True))

    def test_uncertain_critical_precision_does_not_escalate(self):
        a=answers(reasoning="high",intent="problem",task="coding",precision="critical")
        a["precision"].update(confidence=.55,probabilities={"normal":.10,"high":.35,"critical":.55})
        d=self.choose(a)
        self.assertEqual((d["model"],d["effort"]),("gpt-6.2-sol","high"))
        self.assertEqual(d["confidence"],"tentative")

    def turn(self, provider="openai-codex", model="manual", mode="shadow", quota=84):
        self.cfg["mode"] = mode
        key = dict(session_id="test", turn_id="one")
        with patch.object(plugin, "config", return_value=self.cfg), \
             patch.object(plugin, "runtime_ready", return_value=True), \
             patch.object(plugin, "auto_ready", return_value=True), \
             patch.object(plugin, "classify", return_value={"answers": answers(), "ms": 10}) as classify:
            plugin.pre_llm_call(**key, user_message="Hello")
            plugin.pre_llm_call(**key, user_message="Hello")
            self.assertEqual(classify.call_count, int(mode != "off"))
        req = {"model": model, "reasoning": {"effort": "medium", "summary": "auto"}}
        kw = dict(**key, provider=provider, model=model, api_mode="codex_responses",
                  request=req, api_request_id="1")
        with patch.object(plugin, "quota_remaining", return_value=quota):
            result = plugin.llm_request(**kw)
        return key, kw, result

    def test_manual_bypasses_classifier(self):
        _, _, result = self.turn(mode="off")
        self.assertIsNone(result)
        self.assertFalse(plugin.TURNS)

    def test_shadow_other_provider_and_metadata(self):
        key, kw, result = self.turn(provider="google", model="manual-gemini")
        self.assertIsNone(result)
        self.assertEqual(kw["request"]["reasoning"]["effort"], "medium")
        plugin.post_api_request(**kw, response_model="actual-gemini")
        plugin.post_llm_call(**key)
        record = ui.latest(key["session_id"])
        self.assertEqual(record["actual"]["model"], "actual-gemini")
        self.assertTrue(record["actual"]["confirmed"])
        self.assertIsNotNone(record["recommended"])
        self.assertEqual(record["recommended"]["confidence"], "supported")
        self.assertFalse(plugin.TURNS)

    def test_shadow_selects_a_discovered_cross_provider_model(self):
        self.cfg["discover_models"]=True
        model={"provider":"gemini","id":"flash","precision":1,"tools":2,"context":2,
               "tasks":["conversation"],"task_quality":{"conversation":1},"preference":0,
               "efforts":["none","low","high"],"billing":"free","quality_source":"metadata",
               "effort_source":"declared","quota_scope":"unknown","quota":None}
        with patch.object(plugin,"get_catalog",return_value={"provider":"openai-codex","models":[model]}):
            key,kw,_=self.turn()
        plugin.post_api_request(**kw,response_model="manual")
        plugin.post_llm_call(**key)
        rec=ui.latest(key["session_id"])["recommended"]
        self.assertEqual((rec["provider"],rec["model"],rec["effort"]),("gemini","flash","none"))

    def test_auto_pins_and_preserves_original(self):
        self.verify_first()
        key, kw, result = self.turn(mode="auto")
        self.assertEqual(result["request"]["model"], "gpt-6-luna")
        self.assertEqual(result["request"]["reasoning"], {"effort": "low", "summary": "auto"})
        self.assertEqual(kw["request"]["model"], "manual")
        self.assertEqual(kw["request"]["reasoning"]["effort"], "medium")
        with patch.object(plugin, "quota_remaining", side_effect=AssertionError("must not recheck")):
            self.assertEqual(plugin.llm_request(**{**kw, "api_request_id": "2"})["request"], result["request"])
            self.assertIsNone(plugin.llm_request(**{**kw, "provider": "google"}))
            self.assertIsNone(plugin.llm_request(**{**kw, "model": "fallback"}))

    def test_auto_unknown_quota(self):
        self.verify_first()
        _, _, result = self.turn(mode="auto", quota=None)
        self.assertIsNone(result)

    def test_classifier_failure_is_fail_open(self):
        with patch.object(plugin, "config", return_value=self.cfg), \
             patch.object(plugin, "runtime_ready", return_value=True), \
             patch.object(plugin, "classify", return_value=None):
            plugin.pre_llm_call(session_id="s", turn_id="t", user_message="Hello")
        self.assertIsNone(plugin.llm_request(session_id="s", turn_id="t"))

    def test_shadow_failure_replaces_stale_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, "data_dir", return_value=Path(tmp)):
            ui.store_latest("test", {"recommended": {"model": "old"}})
            key = dict(session_id="test", turn_id="failed")
            with patch.object(plugin, "config", return_value=self.cfg), \
                 patch.object(plugin, "runtime_ready", return_value=True), \
                 patch.object(plugin, "classify", return_value=None):
                plugin.pre_llm_call(**key, user_message="Hello")
            kw = dict(**key, provider="openai-codex", model="manual", api_mode="codex_responses",
                      request={"model": "manual", "reasoning": {"effort": "medium"}}, api_request_id="1")
            self.assertIsNone(plugin.llm_request(**kw))
            plugin.post_api_request(**kw, response_model="manual")
            plugin.post_llm_call(**key)
            latest = ui.latest("test")
            self.assertIsNone(latest["recommended"])
            self.assertEqual(latest["actual"]["effort"], "medium")

    def test_shadow_missing_local_model_records_no_recommendation(self):
        key = dict(session_id="test", turn_id="missing")
        with patch.object(plugin, "config", return_value=self.cfg), \
             patch.object(plugin, "runtime_ready", return_value=False), \
             patch.object(plugin, "classify") as classify:
            plugin.pre_llm_call(**key, user_message="Hello")
            classify.assert_not_called()
        kw = dict(**key, provider="openai-codex", model="manual", api_mode="codex_responses",
                  request={"model": "manual"}, api_request_id="1")
        self.assertIsNone(plugin.llm_request(**kw))
        plugin.post_api_request(**kw, response_model="manual")
        plugin.post_llm_call(**key)
        self.assertIsNone(ui.latest(key["session_id"])["recommended"])

    def test_shadow_returns_before_classification_and_updates_completed_turn(self):
        started, release, returned = threading.Event(), threading.Event(), threading.Event()
        key = dict(session_id="async", turn_id="one")
        def delayed(*args, **kwargs):
            started.set()
            release.wait(5)
            return {"answers": answers(), "ms": 100}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, "data_dir", return_value=Path(tmp)), \
             patch.object(plugin, "config", return_value=self.cfg), \
             patch.object(plugin, "runtime_ready", return_value=True), \
             patch.object(plugin, "quota_remaining", return_value=84), \
             patch.object(plugin, "classify", side_effect=delayed) as classify, \
             patch.object(plugin, "start_shadow", real_start_shadow):
            def pre():
                plugin.pre_llm_call(**key, user_message="Hello")
                returned.set()
            thread = threading.Thread(target=pre)
            thread.start()
            try:
                self.assertTrue(started.wait(1))
                self.assertEqual(classify.call_args.kwargs["timeout"],45)
                self.assertTrue(returned.wait(1), "Shadow blocked Hermes while classifying")
                kw = dict(**key, provider="openai-codex", model="manual", api_mode="codex_responses",
                          request={"model": "manual", "reasoning": {"effort": "medium"}}, api_request_id="1")
                self.assertIsNone(plugin.llm_request(**kw))
                plugin.post_api_request(**kw, response_model="manual")
                plugin.post_llm_call(**key)
                pending = ui.latest("async")
                self.assertEqual(pending["recommendation_status"], "pending")
                self.assertEqual(pending["actual"]["effort"], "medium")
                release.set()
                deadline = time.monotonic()+2
                while time.monotonic()<deadline:
                    latest = ui.latest("async")
                    if latest["recommendation_status"]!="pending": break
                    time.sleep(.01)
                self.assertEqual(latest["recommendation_status"], "ready")
                self.assertEqual(latest["recommended"]["model"], "gpt-6-luna")
                self.assertEqual(latest["recommended"]["effort"], "none")
                self.assertEqual(latest["timestamp"], pending["timestamp"])
            finally:
                release.set()
                thread.join(2)

    def test_async_recommendation_is_published_before_final_response(self):
        started,release,ready=threading.Event(),threading.Event(),threading.Event()
        key=dict(session_id="early",turn_id="one")
        def delayed(*args,**kwargs):
            started.set()
            release.wait(5)
            return {"answers":answers(),"ms":10}
        def notify(session_id):
            latest=ui.latest(session_id)
            if latest and latest["recommendation_status"]=="ready":
                ready.set()
        with patch.object(plugin,"config",return_value=self.cfg), \
             patch.object(plugin,"runtime_ready",return_value=True), \
             patch.object(plugin,"classify",side_effect=delayed) as classify, \
             patch.object(plugin,"notify",side_effect=notify), \
             patch.object(plugin,"start_shadow",real_start_shadow):
            try:
                plugin.pre_llm_call(**key,user_message="Hello")
                self.assertTrue(started.wait(1))
                pending=ui.latest("early")
                self.assertEqual(pending["recommendation_status"],"pending")
                self.assertFalse(pending["completed"])
                self.assertIsNone(pending["actual"])
                release.set()
                self.assertTrue(ready.wait(2))
                current=ui.latest("early")
                self.assertEqual(current["recommendation_status"],"ready")
                self.assertIsNotNone(current["recommended"])
                self.assertFalse(current["completed"])
                classify.assert_called_once()
                plugin.post_llm_call(**key)
                final=ui.latest("early")
                self.assertTrue(final["completed"])
                self.assertEqual(final["recommended"],current["recommended"])
            finally:
                release.set()

    def test_late_result_does_not_replace_newer_turn(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, "data_dir", return_value=Path(tmp)):
            ui.store_latest("test", {"turn_token":"old", "recommended":None})
            ui.store_latest("test", {"turn_token":"new", "recommended":None})
            self.assertFalse(ui.update_latest("test", "old", {"turn_token":"old", "recommended":{"model":"old"}}))
            self.assertEqual(ui.latest("test")["turn_token"], "new")
            self.assertTrue(ui.update_latest("test", "new", {"turn_token":"new", "recommended":{"model":"new"}}))
            self.assertEqual(ui.latest("test")["recommended"]["model"], "new")

    def test_pending_result_expires_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, "data_dir", return_value=Path(tmp)):
            ui.store_latest("test", {"recommendation_status":"pending","timestamp":time.time()-70})
            self.assertEqual(ui.latest("test")["recommendation_status"],"unavailable")

    def test_shadow_worker_busy_does_not_start_another_inference(self):
        key=("test","busy")
        turn={"cfg":self.cfg,"status":"unavailable"}
        self.assertTrue(plugin.SHADOW_SLOT.acquire(blocking=False))
        try:
            with patch.object(plugin,"classify") as classify:
                real_start_shadow(key,turn,[])
                classify.assert_not_called()
            self.assertEqual(turn["status"],"busy")
        finally:
            plugin.SHADOW_SLOT.release()

    def test_unmatched_request_not_recorded(self):
        key, kw, _ = self.turn()
        plugin.post_api_request(**{**kw, "api_request_id": "unknown"}, response_model="wrong")
        with patch.object(plugin, "store_latest") as store:
            plugin.post_llm_call(**key)
        store.assert_not_called()

    def test_auto_gate_rejects_unsupported_effort(self):
        self.cfg["models"][0].update(verified=True, verified_efforts=["invalid"])
        with patch.object(ui, "runtime_ready", return_value=True):
            self.assertFalse(ui.auto_ready(self.cfg))
            self.verify_first()
            self.assertTrue(ui.auto_ready(self.cfg))

    def test_decision_model_switch_resets_auto(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui,"data_dir",return_value=Path(tmp)), patch.object(ui,"models",return_value=["laya:multilingual","other:small"]):
            self.verify_first()
            self.cfg["mode"]="auto"
            ui.save_config(self.cfg)
            self.assertTrue(ui.auto_ready(ui.config()))
            cfg=ui.set_decision_model("other:small")
            self.assertEqual(cfg["mode"],"shadow")
            self.assertFalse(ui.auto_ready(cfg))
            with self.assertRaises(ValueError):
                ui.set_decision_model("not-installed")

    def test_ollaya_normalization(self):
        client=sys.modules[spec.name+".ollaya_client"]
        response={"answers":{}}
        for name,q in client.QUESTIONS.items():
            labels=list(q["criteria"])
            response["answers"][name]={"type":"choice","choice":labels[0],"confidence":1.0,
                                      "probabilities":{label:float(i==0) for i,label in enumerate(labels)}}
        self.assertEqual(client.normalize(response)["reasoning"]["confidence"],1.0)
        with self.assertRaises(ValueError):
            client.normalize({**response,"state_truncated":True})
        response["answers"]["reasoning"]["probabilities"]["none"]=float("nan")
        with self.assertRaises(ValueError):
            client.normalize(response)

    def test_profile_state_and_bounded_storage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ui, "data_dir", return_value=Path(tmp)):
            self.assertEqual(ui.config()["mode"], "off")
            with self.assertRaises(ValueError):
                ui.set_mode("auto")
            ui.set_mode("shadow")
            self.assertEqual(ui.config()["mode"], "shadow")
            for i in range(129):
                ui.store_latest("session-" + str(i), {"i": i})
            self.assertIsNone(ui.latest("session-0"))
            self.assertEqual(ui.latest("session-128"), {"i": 128})
            self.assertNotIn(b"session-128", (Path(tmp) / "ui-state.sqlite").read_bytes())


    def test_context_uses_only_recent_conversational_text(self):
        rows=[
            {"role":"system","content":"SOUL"},
            {"role":"user","content":"First"},
            {"role":"assistant","content":"First answer","api_content":"memory prefetch"},
            {"role":"user","content":"Build a driver","api_content":"injected skill index"},
            {"role":"assistant","content":"internal tool request","tool_calls":[{"id":"a"}]},
            {"role":"tool","content":"skill data"},
            {"role":"assistant","content":"I can implement SPI.","reasoning_content":"hidden reasoning"},
            {"role":"user","content":"automatic review","display_kind":"internal"},
            {"role":"assistant","content":"long summary","_compressed_summary":True},
            {"role":"user","content":"Yes please"}
        ]
        self.assertEqual(plugin.routing_state("Yes please",rows),[
            {"role":"user","content":"First"},
            {"role":"assistant","content":"First answer"},
            {"role":"user","content":"Build a driver"},
            {"role":"assistant","content":"I can implement SPI."},
            {"role":"user","content":"Yes please"}])

    def test_context_budget_and_current_prompt_priority(self):
        latest="Explica el controlador"
        rows=[{"role":"user","content":"旧"*300},
              {"role":"assistant","content":"🚀"*300},
              {"role":"user","content":"ﬃ"*500},
              {"role":"assistant","content":"a"*10000},
              {"role":"user","content":"expanded current user content"}]
        state=plugin.routing_state(latest,rows)
        self.assertEqual(state[-1],{"role":"user","content":latest})
        self.assertGreater(len(state),1)
        self.assertLessEqual(len(state),5)
        self.assertLessEqual(plugin.context_bytes(latest)+sum(
            plugin.context_bytes(x["content"])+16 for x in state[:-1]),plugin.HISTORY_BUDGET)
        long_prompt="x"*2000
        self.assertEqual(plugin.routing_state(long_prompt,rows),[{"role":"user","content":long_prompt}])
        self.assertEqual(plugin.routing_state(latest,None),[{"role":"user","content":latest}])

    def test_shadow_classifies_once_across_tool_loop(self):
        key=dict(session_id="test",turn_id="tool-loop")
        with patch.object(plugin,"config",return_value=self.cfg), \
             patch.object(plugin,"runtime_ready",return_value=True), \
             patch.object(plugin,"classify",return_value={"answers":answers(),"ms":10}) as classify:
            plugin.pre_llm_call(**key,user_message="Look up records",
                conversation_history=[{"role":"system","content":"SOUL"},{"role":"user","content":"Prior request"},
                                      {"role":"assistant","content":"old answer"},
                                      {"role":"tool","content":"skill data"},{"role":"user","content":"Look up records"}])
            classify.assert_called_once()
            self.assertEqual(classify.call_args.args[0],[{"role":"user","content":"Prior request"},
                {"role":"assistant","content":"old answer"},{"role":"user","content":"Look up records"}])
            initial=ui.latest("test")
            self.assertEqual(initial["recommendation_status"],"ready")
            self.assertIsNotNone(initial["recommended"])
            self.assertIsNone(initial["actual"])
            self.assertFalse(initial["completed"])
            for i in range(3):
                plugin.pre_llm_call(**key,user_message="Look up records")
                kw=dict(**key,provider="openai-codex",model="manual",api_mode="codex_responses",
                        request={"model":"manual","reasoning":{"effort":"medium"}},api_request_id=str(i))
                self.assertIsNone(plugin.llm_request(**kw))
                plugin.post_api_request(**kw,response_model="manual")
                self.assertEqual(ui.latest("test"),initial)
            plugin.post_llm_call(**key)
            plugin.pre_llm_call(**key,user_message="Look up records")
            self.assertEqual(classify.call_count,1)
            final=ui.latest("test")
            self.assertEqual(final["actual"]["model"],"manual")
            self.assertTrue(final["completed"])
            self.assertEqual(final["recommended"],initial["recommended"])

    def test_old_finalizer_does_not_replace_newer_recommendation(self):
        with patch.object(plugin,"config",return_value=self.cfg), \
             patch.object(plugin,"runtime_ready",return_value=True), \
             patch.object(plugin,"classify",return_value={"answers":answers(),"ms":10}):
            old=dict(session_id="test",turn_id="old")
            new=dict(session_id="test",turn_id="new")
            plugin.pre_llm_call(**old,user_message="First")
            plugin.pre_llm_call(**new,user_message="Second")
            latest=ui.latest("test")
            plugin.post_llm_call(**old)
            self.assertEqual(ui.latest("test"),latest)

    def test_internal_completion_turns_cannot_replace_user_recommendation(self):
        parent=dict(session_id="same",turn_id="human")
        with patch.object(plugin,"config",return_value=self.cfg), \
             patch.object(plugin,"runtime_ready",return_value=True), \
             patch.object(plugin,"classify",return_value={"answers":answers(),"ms":10}) as classify:
            plugin.pre_llm_call(**parent,user_message="Look up records",platform="local")
            plugin.post_llm_call(**parent)
            initial=ui.latest("same")
            self.assertEqual(initial["recommendation_status"],"ready")
            for kind in plugin.INTERNAL_USER_KINDS:
                internal=dict(session_id="same",turn_id=kind)
                plugin.pre_llm_call(**internal,user_message="notification "*500,platform="local",
                    conversation_history=[{"role":"user","content":"Look up records"},
                        {"role":"user","content":"notification","display_kind":kind}])
                plugin.post_llm_call(**internal)
                self.assertEqual(ui.latest("same"),initial)
            self.assertEqual(classify.call_count,1)
            plugin.pre_llm_call(session_id="same",turn_id="new",user_message="Thanks",
                conversation_history=[{"role":"user","content":"notification","display_kind":"async_delegation_complete"},
                                      {"role":"user","content":"Thanks"}])
            self.assertEqual(classify.call_count,2)
            self.assertNotEqual(ui.latest("same")["turn_token"],initial["turn_token"])

    def test_subagent_cannot_classify_or_replace_parent_shadow(self):
        parent=dict(session_id="parent",turn_id="parent-turn")
        child=dict(session_id="child",turn_id="child-turn")
        with patch.object(plugin,"config",return_value=self.cfg), \
             patch.object(plugin,"runtime_ready",return_value=True), \
             patch.object(plugin,"classify",return_value={"answers":answers(),"ms":10}) as classify:
            plugin.pre_llm_call(**parent,user_message="Look up records",platform="local")
            initial=ui.latest("parent")
            # Native child, child with missing lineage, and child sharing parent session ID.
            for key,extra in ((child,{"parent_session_id":"parent"}),
                              (child,{"platform":"subagent"}),
                              (dict(session_id="parent",turn_id="other"),{"platform":"subagent"})):
                plugin.pre_llm_call(**key,user_message="Internal delegated task",**extra)
                kw=dict(**key,provider="openai-codex",model="child-model",
                        request={"model":"child-model"},api_request_id="child")
                self.assertIsNone(plugin.llm_request(**kw))
                plugin.post_api_request(**kw,response_model="child-model")
                plugin.post_llm_call(**key)
            self.assertEqual(classify.call_count,1)
            self.assertEqual(ui.latest("parent"),initial)
            self.assertIsNone(ui.latest("child"))
            self.assertEqual(set(plugin.TURNS),{("parent","parent-turn")})
            kw=dict(**parent,provider="openai-codex",model="manual",
                    request={"model":"manual"},api_request_id="parent")
            self.assertIsNone(plugin.llm_request(**kw))
            plugin.post_api_request(**kw,response_model="manual")
            plugin.post_llm_call(**parent)
            self.assertEqual(ui.latest("parent")["actual"]["model"],"manual")


if __name__ == "__main__":
    unittest.main()
