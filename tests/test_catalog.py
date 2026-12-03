import importlib.util
from pathlib import Path
import sys
import unittest
import json
import tempfile
from unittest.mock import patch, Mock
from types import SimpleNamespace, ModuleType

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("catalog_test_plugin",ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
plugin=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=plugin
spec.loader.exec_module(plugin)
from catalog_test_plugin.catalog import normalize_inventory
from catalog_test_plugin import catalog as adapter
from catalog_test_plugin.policy import choose_catalog

def answers(**kwargs):
    values=dict(reasoning="none",intent="direct",task="conversation",precision="normal",tools="none",context="short",urgency="normal")
    values.update(kwargs)
    return {k:{"value":v,"confidence":.95} for k,v in values.items()}

def row(provider, models, **kw):
    return {"slug":provider,"name":provider,"authenticated":True,"models":models,**kw}

def describe(row,mid):
    return {"tools":True,"reasoning":True,"context_window":128000,
            "efforts":["none","low","medium","high"],"effort_source":"declared",
            "billing":"unknown","input_price":None,"output_price":None}

class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/"router.defaults.json").read_text())

    def test_only_selectable_models_from_authenticated_inventory(self):
        p={"provider":"openai-codex","model":"gpt-6-luna","providers":[
            row("openai-codex",["gpt-6-luna","blocked"],unavailable_models=["blocked"]),
            row("gemini",["gemini-flash","limited"],limit={"scope":"models","models":{"limited":"later"}}),
            row("anthropic",["unconfigured"],authenticated=False),
            row("nous",["locked"],usage={"windows":[{"scope":"account","used_percent":100}]}),
            row("local",["gguf"],source="local-runtime"),
        ]}
        result=normalize_inventory(p,self.cfg,describe)
        self.assertEqual({(m["provider"],m["id"]) for m in result["models"]},
                         {("openai-codex","gpt-6-luna"),("gemini","gemini-flash"),("local","gguf")})
        luna=next(m for m in result["models"] if m["id"]=="gpt-6-luna")
        self.assertEqual(luna["preference"],0)
        self.assertEqual(luna["efforts"],["none","low","medium","high"])
        self.assertFalse(luna["verified"])

    def test_multi_account_pool_is_not_averaged_or_treated_as_exhausted(self):
        p={"providers":[row("anthropic",["a"],usage={"accounts":[{"state":"limited"},{"state":"ready","windows":[{"scope":"account","used_percent":30}]}]}),
                         row("gemini",["b"],usage={"accounts":[{"state":"limited"},{"state":"unavailable"}]})]}
        result=normalize_inventory(p,self.cfg,describe)
        self.assertEqual([m["id"] for m in result["models"]],["a"])
        self.assertIsNone(result["models"][0]["quota"])
        self.assertEqual(result["models"][0]["quota_scope"],"pool")

    def test_provider_efforts_and_tool_support_constrain_recommendations(self):
        p={"providers":[row("gemini",["no-tools","low-only","capable"])]}
        def capabilities(row,mid):
            d=describe(row,mid)
            if mid=="no-tools":d["tools"]=False
            if mid=="low-only":d["efforts"]=["none","low"]
            return d
        catalog=normalize_inventory(p,self.cfg,capabilities)
        d=choose_catalog(answers(reasoning="high",intent="problem",task="action",tools="complex",precision="high"),self.cfg,catalog)
        self.assertEqual((d["provider"],d["model"],d["effort"]),("gemini","capable","high"))
        self.assertEqual(d["confidence"],"tentative")

    def test_cost_uses_known_prices_and_unknown_is_not_free(self):
        p={"providers":[row("anthropic",["expensive"]),row("gemini",["cheap"]),row("custom:test",["unknown"])]}
        def cost(row,mid):
            d=describe(row,mid)
            if mid!="unknown":
                d.update(billing="metered",input_price=1 if mid=="cheap" else 5,output_price=2 if mid=="cheap" else 10)
            return d
        catalog=normalize_inventory(p,self.cfg,cost)
        d=choose_catalog(answers(),self.cfg,catalog)
        self.assertEqual((d["provider"],d["model"]),("gemini","cheap"))
        self.assertEqual(d["billing"],"metered")

    def test_included_route_is_not_confused_with_per_token_price(self):
        p={"providers":[row("openai-codex",["gpt-6-luna"]),row("anthropic",["paid"])]}
        def cost(row,mid):
            d=describe(row,mid)
            d.update(billing="included" if mid=="gpt-6-luna" else "metered",
                     input_price=None if mid=="gpt-6-luna" else .1, output_price=None if mid=="gpt-6-luna" else .2)
            return d
        catalog=normalize_inventory(p,self.cfg,cost)
        d=choose_catalog(answers(),self.cfg,catalog)
        self.assertEqual(d["provider"],"openai-codex")
        self.assertEqual(d["billing"],"included")
        self.assertIsNone(d["input_price"])

    def test_unavailable_inventory_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(adapter,"data_dir",return_value=Path(tmp)), \
             patch.object(adapter,"native_inventory",side_effect=ImportError):
            self.assertIsNone(adapter.get_catalog(self.cfg,force=True))

    def test_exhausted_subscription_does_not_win_over_a_selectable_route(self):
        p={"providers":[row("openai-codex",["gpt-6-luna"]),row("gemini",["available"])]}
        def cost(row,mid):
            d=describe(row,mid)
            d.update(billing="included" if mid=="gpt-6-luna" else "free")
            return d
        result=normalize_inventory(p,self.cfg,cost)
        d=choose_catalog(answers(),self.cfg,result,quota_hint={"openai-codex":0})
        self.assertEqual(d["provider"],"gemini")

    def test_discovered_effort_vocabulary_is_not_truncated_in_inventory(self):
        def details(row,mid):
            d=describe(row,mid)
            d["efforts"]=["none","minimal","low","medium","high","xhigh","max","ultra"]
            return d
        c=normalize_inventory({"providers":[row("custom:test",["model"])]},self.cfg,details)
        self.assertIn("minimal",c["models"][0]["native_efforts"])
        self.assertIn("ultra",c["models"][0]["native_efforts"])

    def test_missing_metadata_cannot_invent_reasoning_or_context(self):
        p={"providers":[row("custom:local",["unknown"])]}
        catalog=normalize_inventory(p,self.cfg,lambda row,mid:{})
        self.assertIsNone(choose_catalog(answers(reasoning="high",intent="problem",task="coding",context="long"),self.cfg,catalog))
        self.assertEqual(choose_catalog(answers(),self.cfg,catalog)["model"],"unknown")

    def test_antigravity_quota_uses_strictest_window_per_pool(self):
        def w(label,used):
            return SimpleNamespace(label=label,used_percent=used)
        snapshot=SimpleNamespace(available=True,windows=[
            w("Gemini (Weekly)",6),w("Gemini (5h)",23),
            w("Claude/GPT (Weekly)",0),w("Claude/GPT (5h)",0),
            w("Gemini 4 Argon (Weekly)",80),w("Unknown (Weekly)",None)])
        pools=adapter.antigravity_windows(snapshot)
        self.assertEqual(pools,{"gemini":77,"claude/gpt":100,"gemini 4 argon":20})
        self.assertEqual(adapter.antigravity_group("gemini-4-neon",pools),"gemini")
        self.assertEqual(adapter.antigravity_group("gemini-pro-orchestrator-argon",pools),"gemini")
        self.assertEqual(adapter.antigravity_group("gemini-4-argon",pools),"gemini 4 argon")
        self.assertEqual(adapter.antigravity_group("claude-sonnet-5-5",pools),"claude/gpt")
        self.assertIsNone(adapter.antigravity_group("unknown-model",pools))
        self.assertEqual(adapter.antigravity_windows(None),{})

    def test_antigravity_exhaustion_does_not_block_other_group(self):
        provider=adapter.ANTIGRAVITY
        payload={"providers":[row(provider,["gemini-4-neon","claude-sonnet-5-5"],
             usage={"windows":[{"scope":"account","used_percent":100}]})]}
        def metadata(row,mid):
            return {**describe(row,mid),"billing":"included",
                    "quota":0 if mid.startswith("gemini-") else 100,
                    "quota_scope":"group:gemini" if mid.startswith("gemini-") else "group:claude/gpt"}
        result=normalize_inventory(payload,self.cfg,metadata)
        self.assertEqual([(m["id"],m["quota"]) for m in result["models"]],[("claude-sonnet-5-5",100)])

    def test_antigravity_discovery_warms_efforts_and_overrides_generic_metadata(self):
        provider=adapter.ANTIGRAVITY
        ids=["gemini-4-neon","claude-sonnet-5-5"]
        profile=Mock()
        profile.discover_models.return_value=[{"id":mid} for mid in ids]
        def efforts(mid):
            self.assertTrue(profile.discover_models.called)
            return ("low","medium","high","xhigh") if mid==ids[0] else ("low","medium","high")
        profile.supported_reasoning_efforts.side_effect=efforts
        snap=SimpleNamespace(available=True,windows=[
            SimpleNamespace(label="Gemini (5h)",used_percent=23),
            SimpleNamespace(label="Claude/GPT (Weekly)",used_percent=0)])
        def module(name,**kwargs):
            m=ModuleType(name)
            m.__dict__.update(kwargs)
            return m
        modules={
            "hermes_cli.inventory":module("hermes_cli.inventory",load_picker_context=lambda:None,
                 build_model_options_payload=lambda *a,**k:{"providers":[row(provider,ids)]}),
            "agent.models_dev":module("agent.models_dev",get_model_info=lambda *a,**k:SimpleNamespace(
                reasoning=False,tool_call=True,context_window=128000)),
            "agent.reasoning_effort":module("agent.reasoning_effort",route_supported_efforts=Mock()),
            "providers":module("providers",get_provider_profile=lambda _:profile),
            "hermes_cli.config":module("hermes_cli.config",load_config_readonly=lambda:{}),
            "agent.account_usage":module("agent.account_usage",fetch_account_usage=Mock(return_value=snap)),
        }
        with patch.dict(sys.modules,modules):
            models=adapter.native_inventory(self.cfg)["models"]
        self.assertEqual([(m["id"],m["native_efforts"],m["quota"],m["billing"]) for m in models],
            [(ids[0],["low","medium","high","xhigh"],77,"included"),
             (ids[1],["low","medium","high"],100,"included")])
        profile.discover_models.assert_called_once()
        modules["agent.account_usage"].fetch_account_usage.assert_called_once_with(provider,read_only=True)

if __name__=="__main__": unittest.main()
