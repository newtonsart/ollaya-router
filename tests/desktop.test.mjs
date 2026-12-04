import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { test } from "node:test";
import assert from "node:assert/strict";

const source=readFileSync(new URL("../desktop/plugin.js",import.meta.url),"utf8")
  .replace(/^import .+$/gm,"").replace("export default {","globalThis.plugin = {");

async function load(latest) {
  const slots=new Map();
  let pending;
  const events=new Map();
  const atom=initial=>{
    let value=initial;
    const subscribers=new Set();
    return {get:()=>value,subscribe:fn=>{subscribers.add(fn);return ()=>subscribers.delete(fn);},
      set:next=>{value=next;for(const fn of subscribers)fn();}};
  };
  const ctx={
    register(c){slots.set(c.id,c);return ()=>slots.delete(c.id);},
    onDispose(){}, onEvent(name,fn){events.set(name,fn);},
    setTimeout(fn){pending=fn;return ()=>{if(pending===fn)pending=null;};},
    rest:async()=>({mode:"shadow",runtime_ready:true,auto_ready:false,
      provider:"openai-codex",decision_model:"laya:multilingual",
      decision_models:["laya:multilingual"],latest:typeof latest==="function"?latest():latest})
  };
  const host={state:{gateway:atom("open"),connectionId:atom("local"),profile:atom("default"),
    focusedSessionId:atom("s"),focusedStoredSessionId:atom("s"),
    focusedSessionOwner:atom(null),focusedSessionProfile:atom("default")}};
  const sandbox={host,COMPOSER_AREAS:{actions:"actions"},STATUSBAR_AREAS:{right:"status"},
    MODEL_MENU_ROW_AREA:"modelMenu.row",Popover:"Popover",PopoverTrigger:"PopoverTrigger",PopoverContent:"PopoverContent",
    h:(type,props,...children)=>({type,props,children}),
    useSyncExternalStore:(_,get)=>get()};
  runInNewContext(source,sandbox);
  sandbox.plugin.register(ctx);
  slots.state=host.state;
  slots.refresh=async()=>{events.get("plugin.ollaya-router.updated")({});await slots.advance();};
  slots.advance=async()=>{
    assert.ok(pending,"pending classification needs a refresh even without an event");
    const fn=pending;
    pending=null;
    fn();
    await new Promise(setImmediate);
  };
  await slots.advance();
  return slots;
}
function visible(node) {
  if (node==null || typeof node==="boolean") return "";
  if (typeof node==="string" || typeof node==="number") return String(node);
  if (Array.isArray(node)) return node.map(visible).join(" ");
  if (typeof node.type==="function") return visible(node.type(node.props??{}));
  return visible(node.children);
}
const actual={model:"gpt-6-luna",effort:"medium",provider:"openai-codex",confirmed:true};
const recommended={model:"gpt-6.2-sol",effort:"high",confidence:"tentative",verified:false};

test("Shadow shows only the recommended model and effort",async()=>{
  const slots=await load({mode:"shadow",actual,recommended});
  const text=visible(slots.get("last-route").render());
  assert.equal(text,"Shadow: gpt-6.2-sol · high");
  assert.doesNotMatch(text,/Used:|Requested:|Last turn|tentative|gpt-6-luna/i);
});
test("Shadow explicitly displays a missing recommendation",async()=>{
  const slots=await load({mode:"shadow",actual,recommended:null});
  assert.match(visible(slots.get("last-route").render()),/no recommendation/i);
});
test("One routing control groups mode with decision model and model menu marks the suggestion",async()=>{
  const slots=await load({mode:"shadow",actual,recommended});
  const controls=[...slots.values()].filter(c=>c.area==="actions");
  assert.equal(controls.length,1);
  const contents=visible(controls[0].render());
  assert.match(contents,/Shadow/);
  assert.match(contents,/laya:multilingual/);
  const contribution=[...slots.values()].find(c=>c.area==="modelMenu.row");
  assert.ok(contribution);
  const row=contribution.data.decorate({provider:"openai-codex",model:"gpt-6.2-sol",label:"Sol"});
  assert.match(row.badge,/high/);
  assert.equal(row.badge,"Shadow: high");
  assert.doesNotMatch(contents,/Last turn:|Used:|gpt-6-luna/);
  assert.equal(contribution.data.decorate({provider:"other",model:"gpt-6.2-sol",label:"Sol"}),null);
});

test("Shadow shows classification pending rather than an absent recommendation",async()=>{
  const slots=await load({mode:"shadow",actual,recommended:null,recommendation_status:"pending"});
  assert.match(visible(slots.get("last-route").render()),/calculating/i);
});

test("A pending recommendation refreshes until ready even without an event",async()=>{
  let latest={mode:"shadow",actual,recommended:null,recommendation_status:"pending"};
  const slots=await load(()=>latest);
  latest={mode:"shadow",actual,recommended,recommendation_status:"ready"};
  await slots.advance();
  assert.match(visible(slots.get("last-route").render()),/gpt-6\.2-sol.*high/);
});

test("Cross-provider suggestion remains concise and marks the correct provider row",async()=>{
  const rec={model:"gemini-flash",provider:"gemini",effort:"high",confidence:"tentative"};
  const slots=await load({mode:"shadow",actual,recommended:rec,recommendation_status:"ready"});
  assert.equal(visible(slots.get("last-route").render()),"Shadow: gemini-flash · high");
  const c=[...slots.values()].find(c=>c.area==="modelMenu.row");
  assert.ok(c.data.decorate({provider:"gemini",model:"gemini-flash",label:"Flash"}));
  assert.equal(c.data.decorate({provider:"openai-codex",model:"gemini-flash",label:"Flash"}),null);
});

test("Shadow does not require actual model metadata to display a recommendation",async()=>{
  const slots=await load({mode:"shadow",recommended,recommendation_status:"ready"});
  assert.equal(visible(slots.get("last-route").render()),"Shadow: gpt-6.2-sol · high");
});

test("Same conversation keeps a ready result during live-session alias changes",async()=>{
  const ready={mode:"shadow",recommended,recommendation_status:"ready",timestamp:10,turn_token:"a"};
  let latest=ready;
  const slots=await load(()=>latest);
  const label=()=>visible(slots.get("last-route").render());
  slots.state.focusedSessionId.set("temporary-runtime-id");
  assert.equal(label(),"Shadow: gpt-6.2-sol · high");
  latest=null;
  await slots.advance();
  assert.equal(label(),"Shadow: gpt-6.2-sol · high");
});

test("Stale reads and transient REST errors do not erase or change a ready result",async()=>{
  let latest={mode:"shadow",recommended,recommendation_status:"ready",timestamp:10,turn_token:"a"};
  let fail=false;
  const slots=await load(()=>{if(fail)throw new Error("temporary");return latest;});
  const label=()=>visible(slots.get("last-route").render());
  const expected="Shadow: gpt-6.2-sol · high";
  latest={mode:"shadow",recommended:{model:"older",effort:"none"},recommendation_status:"ready",timestamp:9,turn_token:"old"};
  await slots.refresh();
  assert.equal(label(),expected);
  latest={mode:"shadow",recommended:null,recommendation_status:"pending",timestamp:10,turn_token:"a"};
  await slots.refresh();
  assert.equal(label(),expected);
  fail=true;
  await slots.refresh();
  assert.equal(label(),expected);
  assert.match(slots.get("last-route").render().type().props.title,/refresh unavailable/);
  fail=false;
  latest={mode:"shadow",recommended:null,recommendation_status:"pending",timestamp:11,turn_token:"b"};
  await slots.advance();
  assert.match(label(),/calculating/);
  latest={mode:"shadow",recommended:null,recommendation_status:"unavailable",timestamp:11,turn_token:"b"};
  await slots.advance();
  assert.match(label(),/classifier unavailable/);
});

test("Changing conversations cannot show the old conversation's recommendation",async()=>{
  let latest={mode:"shadow",recommended,recommendation_status:"ready",timestamp:10,turn_token:"a"};
  const slots=await load(()=>latest);
  slots.state.focusedStoredSessionId.set("another-session");
  assert.equal(visible(slots.get("last-route").render()),"");
  latest=null;
  await slots.advance();
  assert.match(visible(slots.get("last-route").render()),/awaiting recommendation/);
});
