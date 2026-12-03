import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("laya_test_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
ui = sys.modules[spec.name + ".ui_state"]

def answers(**overrides):
    values = dict(reasoning="none", task="conversation", precision="normal",
                  tools="none", context="short", urgency="normal", intent="direct")
    values.update(overrides)
    return {key: {"value": value, "confidence": .95} for key, value in values.items()}

class RouterTest(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "router.defaults.json").read_text())
        self.cfg["mode"] = "shadow"
        plugin.TURNS.clear()

    def tearDown(self):
        plugin.TURNS.clear()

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
        with patch.object(plugin, "store_latest") as store:
            plugin.post_llm_call(**key)
        record = store.call_args.args[1]
        self.assertEqual(record["actual"]["model"], "actual-gemini")
        self.assertTrue(record["actual"]["confirmed"])
        self.assertIsNotNone(record["recommended"])
        self.assertEqual(record["recommended"]["confidence"], "supported")
        self.assertFalse(plugin.TURNS)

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
        with patch.object(plugin, "store_latest") as store:
            plugin.post_llm_call(**key)
        store.assert_called_once()
        self.assertIsNone(store.call_args.args[1]["recommended"])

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

if __name__ == "__main__":
    unittest.main()
