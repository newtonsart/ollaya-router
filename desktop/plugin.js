import {host,COMPOSER_AREAS,STATUSBAR_AREAS} from '@hermes/plugin-sdk';
import {createElement as h,useSyncExternalStore} from 'react';

const labels={off:'Manual',shadow:'Shadow',auto:'Auto'};
const format=m=>m?.model?(m.model+(m.effort?' · '+m.effort:'')):'—';

export default {
  id:'ollaya-router',
  name:'Ollaya Router',
  defaultEnabled:true,
  register(ctx){
    let snapshot={data:null,loading:true,saving:false,error:null};
    const listeners=new Set();
    let epoch=0,disposed=false,cancel=null;
    const publish=patch=>{
      if(disposed)return;
      snapshot={...snapshot,...patch};
      for(const listener of listeners)listener();
    };
    const subscribe=fn=>{listeners.add(fn);return ()=>listeners.delete(fn)};
    const useState=()=>useSyncExternalStore(subscribe,()=>snapshot);
    const get=atom=>atom?.get?.()??null;
    const scope=()=>JSON.stringify([get(host.state.connectionId),get(host.state.profile),get(host.state.focusedSessionId),get(host.state.focusedStoredSessionId)]);
    const routedHere=()=>{
      const owner=get(host.state.focusedSessionOwner);
      return (!owner||owner.connectionId===get(host.state.connectionId))&&
        (!get(host.state.focusedSessionProfile)||get(host.state.focusedSessionProfile)===get(host.state.profile));
    };
    async function refresh(){
      const seq=++epoch,route=scope();
      if(!routedHere()||get(host.state.gateway)!=='open'){
        publish({data:null,loading:false,error:null});
        return;
      }
      try{
        const id=get(host.state.focusedSessionId)||'';
        const stored=get(host.state.focusedStoredSessionId)||'';
        const data=await ctx.rest('/state?session_id='+encodeURIComponent(id)+'&stored_session_id='+encodeURIComponent(stored),{timeoutMs:5000});
        if(seq===epoch&&route===scope())publish({data,loading:false,error:null});
      }catch{
        if(seq===epoch&&route===scope())publish({data:null,loading:false,error:'Ollaya unavailable for this profile'});
      }
    }
    function schedule(clear=false){
      if(disposed)return;
      if(clear){++epoch;publish({data:null,loading:true,error:null});}
      if(cancel)cancel();
      cancel=ctx.setTimeout(()=>{cancel=null;void refresh();},80);
    }
    async function change(path,body){
      if(snapshot.saving||!snapshot.data)return;
      const route=scope();
      publish({saving:true,error:null});
      try{
        await ctx.rest(path,{method:'POST',body,timeoutMs:5000});
      }catch{
        if(route===scope())host.notify({kind:'error',message:'Could not update router settings'});
      }finally{
        publish({saving:false});schedule();
      }
    }
    for(const atom of [host.state.connectionId,host.state.profile,host.state.focusedSessionProfile,host.state.focusedSessionOwner,host.state.gateway,host.state.focusedSessionId,host.state.focusedStoredSessionId]){
      if(atom?.subscribe)ctx.onDispose(atom.subscribe(()=>schedule(true)));
    }
    ctx.onEvent('plugin.ollaya-router.updated',event=>{
      const id=event?.payload?.session_id;
      if(!id||id===get(host.state.focusedSessionId)||id===get(host.state.focusedStoredSessionId))schedule();
    });
    ctx.onEvent('message.complete',event=>{
      if(!event.session_id||event.session_id===get(host.state.focusedSessionId))schedule();
    });
    ctx.onDispose(()=>{disposed=true;if(cancel)cancel();listeners.clear();});
    function ModeControl(){
      const s=useState();
      if(s.loading&&!s.data)return null;
      if(!s.data)return s.error?h('span',{title:s.error,className:'px-1 text-xs text-(--ui-text-tertiary)'},'Ollaya · offline'):null;
      return h('select',{
        'aria-label':'Ollaya routing mode',
        title:!s.data.runtime_ready?'Local model setup required':'Profile mode; applies to the next turn. Auto retains the original model as fallback.',
        value:s.data.mode,disabled:s.saving,
        onChange:e=>void change("/mode",{mode:e.target.value}),
        className:'max-w-[100px] rounded-md border border-(--ui-border) bg-transparent px-1.5 py-1 text-xs text-(--ui-text-secondary)'},
        h('option',{value:'auto',disabled:!s.data.auto_ready},s.data.auto_ready?'Auto':'Auto · pending'),
        h('option',{value:'shadow'},'Shadow'),
        h('option',{value:'off'},'Manual'));
    }
    function DecisionModelControl(){
      const s=useState();
      if(!s.data)return null;
      const installed=s.data.decision_models||[];
      const current=s.data.decision_model;
      return h('select',{
        'aria-label':'Local decision model (Ollaya)',
        title:'Model used for routing only. Install more with ollaya pull.',
        value:current,disabled:s.saving||!installed.length,
        onChange:e=>void change('/decision-model',{model:e.target.value}),
        className:'max-w-[160px] rounded-md border border-(--ui-border) bg-transparent px-1.5 py-1 text-xs text-(--ui-text-secondary)'},
        ...(!installed.includes(current)?[h('option',{key:current,value:current,disabled:true},current+' · unavailable')]:[]),
        ...installed.map(model=>h('option',{key:model,value:model},model)));
    }
    function LastRoute(){
      const s=useState(),r=s.data?.latest;
      if(!s.data||s.data.mode==='off'||!r?.actual)return null;
      const title=(r.actual.confirmed?'Last turn: ':'Last turn (requested model): ')+format(r.actual)+(r.mode==='shadow'?'\n'+(r.recommended?.confidence==='tentative'?'Tentative suggestion: ':'Suggested: ')+format(r.recommended):'');
      return h('span',{
        title,
        'aria-label':title,
        className:'max-w-[240px] truncate px-1.5 text-[0.6875rem] text-(--ui-text-tertiary)'
      },format(r.actual)+(r.mode==='shadow'?' · Shadow':''));
    }
    ctx.register({id:'mode',area:COMPOSER_AREAS.actions,order:110,render:()=>h(ModeControl)});
    ctx.register({id:'decision-model',area:COMPOSER_AREAS.actions,order:111,render:()=>h(DecisionModelControl)});
    ctx.register({id:'last-route',area:STATUSBAR_AREAS.right,order:130,render:()=>h(LastRoute)});
    schedule();
  }
};
