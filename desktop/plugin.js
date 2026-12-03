import {host,COMPOSER_AREAS,STATUSBAR_AREAS,MODEL_MENU_ROW_AREA,Popover,PopoverTrigger,PopoverContent} from '@hermes/plugin-sdk';
import {createElement as h,useSyncExternalStore} from 'react';

const labels={off:'Manual',shadow:'Shadow',auto:'Auto'};
const format=m=>m?.model?(m.model+(m.effort?' · '+m.effort:'')):'—';
function shadowText(r){
  if(r?.mode!=='shadow')return '';
  if(r.recommended){
    const provider=r.recommended.provider;
    const prefix=provider&&provider!==r.actual?.provider?provider+' / ':'';
    return (r.recommended.confidence==='tentative'?'Shadow (tentative): ':'Shadow: ')+prefix+format(r.recommended);
  }
  if(r.recommendation_status==='pending')return 'Shadow: calculating…';
  if(r.recommendation_status==='busy')return 'Shadow: classifier busy';
  if(r.recommendation_status==='unavailable')return 'Shadow: classifier unavailable';
  if(r.recommendation_status==='benchmark_unavailable')return 'Shadow: benchmarks unavailable';
  if(r.recommendation_status==='catalog_unavailable')return 'Shadow: model inventory unavailable';
  return 'Shadow: no recommendation';
}

function billingText(rec){
  if(!rec?.billing)return '';
  const mode={included:'Subscription included',free:'Listed as free',local:'Local compute',unknown:'Cost unknown',metered:'Metered'}[rec.billing]||'Cost unknown';
  const rates=rec.billing==='metered'&&rec.input_price!=null&&rec.output_price!=null?
    ' · $'+rec.input_price+'/M input · $'+rec.output_price+'/M output':'';
  const quota=rec.quota_remaining_percent!=null?' · '+Math.round(rec.quota_remaining_percent)+'% quota left':'';
  return mode+rates+quota;
}
export default {
  id:'ollaya-router',
  name:'Ollaya Router',
  defaultEnabled:true,
  register(ctx){
    let snapshot={data:null,loading:true,saving:false,error:null};
    const listeners=new Set();
    let epoch=0,disposed=false,cancel=null,menuDispose=null,menuKey='';
    function syncModelMenu(data){
      const rec=data?.mode==='shadow'&&data.latest?.mode==='shadow'?data.latest.recommended:null;
      const key=rec?JSON.stringify([rec.provider||data.provider,rec.model,rec.effort,rec.confidence]):'';
      if(key===menuKey)return;
      if(menuDispose)menuDispose();
      menuDispose=null;menuKey=key;
      if(rec){
        const provider=rec.provider||data.provider;
        menuDispose=ctx.register({id:'suggested-model',area:MODEL_MENU_ROW_AREA,data:{
          decorate:row=>row.provider===provider&&row.model===rec.model?
            {badge:(rec.confidence==='tentative'?'Last turn · Shadow? ':'Last turn · Shadow: ')+rec.effort}:null
        }});
      }
    }
    const publish=patch=>{
      if(disposed)return;
      snapshot={...snapshot,...patch};
      if('data' in patch)syncModelMenu(snapshot.data);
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
        if(seq===epoch&&route===scope()){
          publish({data,loading:false,error:null});
          // Events are best-effort across remote plugin hosts; only poll while a job is pending.
          if(data?.latest?.recommendation_status==='pending')schedule(false,1500);
        }
      }catch{
        if(seq===epoch&&route===scope())publish({data:null,loading:false,error:'Ollaya unavailable for this profile'});
      }
    }
    function schedule(clear=false,delay=80){
      if(disposed)return;
      if(clear){++epoch;publish({data:null,loading:true,error:null});}
      if(cancel)cancel();
      cancel=ctx.setTimeout(()=>{cancel=null;void refresh();},delay);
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
    ctx.onDispose(()=>{disposed=true;if(cancel)cancel();if(menuDispose)menuDispose();listeners.clear();});
    function RouterControl(){
      const s=useState();
      if(s.loading&&!s.data)return null;
      if(!s.data)return s.error?h('span',{title:s.error,className:'px-1 text-xs text-(--ui-text-tertiary)'},'Ollaya · offline'):null;
      const installed=s.data.decision_models||[];
      const current=s.data.decision_model;
      const controlClass='w-full rounded-md border border-(--ui-stroke-secondary) bg-transparent px-2 py-1.5 text-xs text-(--ui-text-primary)';
      return h(Popover,null,
        h(PopoverTrigger,{type:'button','aria-label':'Ollaya routing settings',
          className:'shrink-0 rounded-md px-1.5 py-1 text-xs text-(--ui-text-secondary) hover:bg-(--ui-bg-elevated)',
          title:'Routing mode and local decision model'},
          'Ollaya · '+labels[s.data.mode]+' ▾'),
        h(PopoverContent,{align:'end',side:'top',className:'space-y-2 p-3'},
          h('div',{className:'text-sm font-medium'},'Ollaya Router'),
          h('label',{className:'block space-y-1 text-xs'},'Routing mode',
            h('select',{'aria-label':'Ollaya routing mode',value:s.data.mode,disabled:s.saving,
              onChange:e=>void change('/mode',{mode:e.target.value}),className:controlClass},
              h('option',{value:'off'},'Manual'),
              h('option',{value:'shadow'},'Shadow'),
              h('option',{value:'auto',disabled:!s.data.auto_ready},s.data.auto_ready?'Auto':'Auto · pending validation'))),
          h('label',{className:'block space-y-1 text-xs'},'Local decision model',
            h('select',{'aria-label':'Local decision model (Ollaya)',value:current,disabled:s.saving||!installed.length,
              onChange:e=>void change('/decision-model',{model:e.target.value}),className:controlClass},
              ...(!installed.includes(current)?[h('option',{key:current,value:current,disabled:true},current+' · unavailable')]:[]),
              ...installed.map(model=>h('option',{key:model,value:model},model)))),
          h('p',{className:'text-xs text-(--ui-text-tertiary)'},s.data.runtime_ready?'Applies to the next turn.':'Local Ollaya model unavailable.'),
          s.data.latest?.actual?h('div',{className:'space-y-1 border-t border-(--ui-stroke-secondary) pt-2 text-xs'},
            h('div',null,'Last turn: '+format(s.data.latest.actual)),
            s.data.latest.mode==='shadow'?h('div',null,shadowText(s.data.latest)):null,
            billingText(s.data.latest.recommended)?h('p',{className:'text-xs text-(--ui-text-tertiary)'},billingText(s.data.latest.recommended)):null):null));
    }
    function LastRoute(){
      const s=useState(),r=s.data?.latest;
      if(!s.data||s.data.mode==='off')return null;
      if(!r?.actual)return s.data.mode==='shadow'?h('span',{className:'px-1 text-xs text-(--ui-text-tertiary)'},'Shadow: awaiting recommendation'):null;
      const actual=(r.actual.confirmed?'Used: ':'Requested: ')+format(r.actual);
      const suggestion=shadowText(r);
      const title='Last completed turn: '+actual+(suggestion?'\n'+suggestion:'');
      return h('span',{title,'aria-label':title,
        className:'inline-flex shrink-0 items-center gap-x-2 px-1 text-[0.6875rem] text-(--ui-text-secondary)'},
        h('span',{className:'whitespace-nowrap'},'Last turn ·'),
        suggestion?h('span',{className:'whitespace-nowrap'},suggestion):null,
        h('span',{className:'whitespace-nowrap'},actual));
    }
    ctx.register({id:'routing',area:COMPOSER_AREAS.actions,order:110,render:()=>h(RouterControl)});
    ctx.register({id:'last-route',area:STATUSBAR_AREAS.right,order:130,render:()=>h(LastRoute)});
    schedule();
  }
};
