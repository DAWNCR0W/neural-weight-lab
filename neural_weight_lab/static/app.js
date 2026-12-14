const $ = (selector, root = document) => root.querySelector(selector);
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const icons = {
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  moon:'<path d="M21 13A9 9 0 1 1 11 3a8 8 0 0 0 10 10Z"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  flask:'<path d="M9 3h6M10 3v7L5 19a1.4 1.4 0 0 0 1.2 2h11.6a1.4 1.4 0 0 0 1.2-2l-5-9V3M8 15h8"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  layers:'<path d="m12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  search:'<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
  folder:'<path d="M3 6a2 2 0 0 1 2-2h4l2 3h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6Z"/>',
  play:'<path d="m8 4 12 8-12 8V4Z"/>',
  arrow:'<path d="M4 12h16m-6-6 6 6-6 6"/>',
  down:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  up:'<path d="M12 16V4m-5 5 5-5 5 5M4 16v5h16v-5"/>',
  undo:'<path d="M4 10h9a7 7 0 0 1 0 14M4 10l5-5M4 10l5 5" transform="translate(0 -3)"/>',
  redo:'<path d="M20 7h-9a7 7 0 0 0 0 14M20 7l-5-5M20 7l-5 5"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  shield:'<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6l8-3Z"/><path d="m8 12 3 3 5-6"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/>',
  cross:'<path d="m6 6 12 12M6 18 18 6"/>',
  target:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  sliders:'<path d="M4 7h6m4 0h6M4 17h10m4 0h2"/><circle cx="12" cy="7" r="2"/><circle cx="16" cy="17" r="2"/>',
  graph:'<path d="M3 3v18h18M6 15l4-5 4 3 6-9"/>',
  code:'<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-3-15-2 18"/>',
  menu:'<path d="M4 6h16M4 12h16M4 18h16"/>',
  chevron:'<path d="m9 5 7 7-7 7"/>',
  refresh:'<path d="M20 7V3m0 4h-4M4 17v4m0-4h4M5 7a8 8 0 0 1 14-2l1 2M4 17l1 2a8 8 0 0 0 14-2"/>',
  eye:'<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
  cpu:'<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4"/>'
};
const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${icons[name] || icons.info}</svg>`;
const brand = '<svg viewBox="0 0 38 40" aria-hidden="true"><path d="M5 32V8l28 24V8" fill="none" stroke="currentColor" stroke-width="2.6"/><circle cx="5" cy="8" r="3" fill="currentColor"/><circle cx="33" cy="32" r="3" fill="currentColor"/></svg>';
const number = (value, digits = 5) => {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  const n = Number(value);
  if (n === 0) return '0.00000';
  return Math.abs(n) < .0001 || Math.abs(n) >= 10000 ? n.toExponential(3) : n.toFixed(digits);
};
const signed = n => (Number(n) > 0 ? '+' : '') + number(n, 5);
const count = value => Number(value || 0).toLocaleString('en-US');
const compact = value => new Intl.NumberFormat('en-US', {notation:'compact', maximumFractionDigits:2}).format(Number(value || 0));
const bytes = value => {
  const n = Number(value || 0);
  if (n < 1024) return `${n} B`;
  const i = Math.min(4, Math.floor(Math.log(n) / Math.log(1024)));
  return `${(n / 1024 ** i).toFixed(i < 2 ? 1 : 2)} ${['B','KiB','MiB','GiB','TiB'][i]}`;
};
const time = value => { try { return new Date(value).toLocaleString('en-US', {month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}); } catch { return String(value); } };
const defaults = [{prompt:'hello',target:' world',group:'sample'},{prompt:'good',target:' morning',group:'sample'}];
const state = {
  server:null, models:[], tensors:[], tensor:null, view:null, selection:null,
  tab:'start', analysis:'sensitivity', query:'', numeric:false, row:0,col:0,rows:16,cols:16,
  modelPath:'',modelPreview:null,modelCheckError:'',pathPreview:null,pathError:'',compatibility:null,lastError:'',savedRevision:null,savedSession:null,
  history:[],experiments:[],results:{},resultMeta:{},drafts:{},busy:false,menu:false,exportPath:'',
  expertCatalog:null,expertError:'',expertByTensor:new Map(),manualDraft:null,manualPreview:null,manualApplied:null,
  fields:{relativePath:'',prompt:'hello',target:' world',delta:'0.01',examples:JSON.stringify(defaults,null,2),preserve:JSON.stringify([{prompt:'good',target:' morning',group:'preserve'}],null,2),step:'0.01',rank:'6',topk:'12',exportName:'edited-checkpoint',maxTokens:'32',ablateRows:'1',ablateCols:'1'}
};
state.uiKo = Boolean(location.hash.startsWith('#studio-ko') || location.hash==='#library-ko' ||
  (!['#studio','#library-en'].includes(location.hash) && navigator.language?.startsWith('ko')));
const localize = (en,ko) => state.uiKo ? ko : en;
let tensorChoiceCache=null;
async function openWeight(weight) {
  const meta=state.tensors.find(t=>t.name===weight.tensor);
  if(!meta || meta.shape.length!==weight.indices.length ||
     weight.indices.some((n,i)=>!Number.isSafeInteger(n)||n<0||n>=meta.shape[i]))throw new Error('This coordinate is unavailable in the current checkpoint.');
  const row=weight.indices.slice(0,-1).reduce((flat,n,i)=>flat*meta.shape[i]+n,0);
  const col=weight.indices.at(-1)??0;
  await loadView(false,{tensor:weight.tensor,row,col});
  selectCell(row-state.row,col-state.col,false);
  state.query='';state.drafts={};state.manualDraft=null;clearManualPreview();
  await setTab('explorer');focusWeightCell();
}
const studio = window.NWLStudio({api, state, esc, icon, render, toast, action, refreshAfterEdit, openWeight,
  openAssistant:(mode,report,language)=>assistant.open(mode,report,language)});
const assistant = window.NWLAssistant({api,state,esc,icon,render,toast,
  onPlan:async plan=>{studio.setPlan(plan);await setTab('studio');}});
const converter = window.NWLConvert({api,state,esc,icon,render:()=>renderPane('convert'),toast,action,openModel,loadModels,setTab});
const library = window.NWLLibrary({api,state,esc,icon,render:()=>renderPane('library'),renderShell:render,toast,action,openModel,loadModels,setTab,
  convertModel:path=>{converter.choose(path);return setTab('convert');}});
async function openStudio(weight, examples) {
  studio.choose(weight, examples);
  await setTab('studio');
  await studio.run();
}
const atlas = window.NWLAtlas({openStudio,api,state,esc,count,bytes,time,render,toast,icon,openWeight,
  verify:async (coords,examples)=>{
    influence.prepare(coords,examples);
    await setTab('influence');
  },
  openEvidence:async hit=>{
    await influence.evidence(hit);
    await setTab('influence');
  },
  openTool:async (key,[coord],examples)=>{
    await research.traceExamples(key,coord.tensor.replace(/\.(weight|bias)$/, ''),examples,coord.example_index);
    state.tab='research';render();followRoute();
  }
});
const influence = window.NWLInfluence({openStudio,api,state,esc,count,bytes,time,render,toast,icon,followRoute,openWeight,
  openTool:async (key,result,index)=>{
    await research.traceInfluence(key,result,index);
    state.tab='research';render();followRoute();
  }
});
const research = window.NWLResearch({api,openAtlas:()=>{atlas.reset();return setTab('atlas');},openInfluence:job=>{state.tab='influence';influence.accept(job);followRoute();},state,esc,number,toast,render,refreshAfterEdit,refreshState:refreshResearchMetadata,prepareTensor:prepareEditTensor,runAction:action,tensorChoices,tensorSearchControl,tensorChoiceSummary});
function toast(message, error = false) {
  const node = document.createElement('div'); node.className = 'toast' + (error ? ' error' : '');
  node.textContent = message;
  if(!error)document.querySelectorAll('.toast:not(.error)').forEach(item=>item.remove());
  const close = document.createElement('button'); close.className='close-toast';close.setAttribute('aria-label','Dismiss notification');close.textContent='×';close.onclick=()=>node.remove();node.append(close);
  $('#toast-region').append(node);setTimeout(()=>node.remove(), error?15000:4200);
}
async function api(path, data, extraHeaders = {}) {
  const options = {headers:{'Accept':'application/json', ...extraHeaders}};
  if (data !== undefined) {options.method='POST';options.headers['Content-Type']='application/json';options.headers['X-NWL-Token']=state.server?.token || '';options.body=JSON.stringify(data);}
  const response = await fetch('/api'+path, options);
  let result;try {result=await response.json();} catch {throw new Error(`The server returned an unreadable response (${response.status}).`);}
  if (!response.ok) {
    const detail = typeof result.detail === 'string' ? result.detail : result.detail ? JSON.stringify(result.detail) : result.error || `Request failed (${response.status})`;
    const error=new Error(detail);error.status=response.status;throw error;
  }
  return result;
}
async function action(label, fn) {
  if (state.busy) return;
  state.busy=true;$('#busy-text').textContent=label;$('#busy-overlay').hidden=false;document.body.setAttribute('aria-busy','true');
  state.lastError='';state.staleContext=false;
  try {await fn();}catch(error){
    state.lastError=error.message;
    state.staleContext=error.status===409&&/session or revision changed/i.test(error.message);
    render();toast(error.message,true);
    if(state.staleContext)$('.workspace-error')?.scrollIntoView?.({block:'nearest'});
  }finally{state.busy=false;$('#busy-overlay').hidden=true;document.body.removeAttribute('aria-busy');}
}
async function loadState() {state.server=await api('/state');state.compatibility=state.server.compatibility||state.server.runtime?.compatibility||null;}
async function refreshResearchMetadata(){
  // A background check cannot move a displayed weight window to another revision.
  const previous=state.server;
  const next=await api('/state');
  if(previous!==state.server)return;
  if(next.session_id!==previous.session_id||next.model?.revision!==previous.model?.revision){
    state.staleContext=true;
    state.lastError='The workspace changed in another tab. Reload to see the current model and weights.';
    render();
    return;
  }
  state.server=next;
  state.compatibility=next.compatibility||next.runtime?.compatibility||null;
}
async function loadModels() {const result=await api('/models');state.models=result.models||[];}
async function loadTensors() {const result=await api('/tensors');state.tensors=result.tensors||[];}
function acceptExpertCatalog(catalog){
  const byTensor=catalog.status==='supported'&&state.expertCatalog?.session_id===catalog.session_id?new Map(state.expertByTensor):new Map();
  for(const layer of catalog.layers||[])for(const expert of layer.experts||[])for(const component of expert.components||[])byTensor.set(component.tensor,{layer,expert,component});
  state.expertCatalog=catalog;state.expertByTensor=byTensor;state.expertError='';
}
async function loadExperts() {
  const session=state.server?.session_id;
  state.expertError='';
  try {
    const catalog=await api('/experts');
    if(session!==state.server?.session_id||catalog.session_id!==session)return;
    acceptExpertCatalog(catalog);
  } catch(error) {
    if(session!==state.server?.session_id)return;
    state.expertCatalog=null;state.expertByTensor=new Map();state.expertError=error.message;
  }
}
function expertContext(){return state.expertCatalog?.session_id===state.server?.session_id?state.expertByTensor.get(state.tensor):null;}
function preferredComponent(expert,id='down'){return expert?.components?.find(component=>component.id===id)||expert?.components?.[0];}
function initialTensor(){return preferredComponent(state.expertCatalog?.layers?.find(layer=>layer.experts?.length)?.experts?.[0])?.tensor||state.tensors.find(t=>t.editable!==false&&t.shape?.length===2)?.name||state.tensors[0]?.name||null;}
function clearManualPreview(){state.manualPreview=null;}
async function resetReplacedModel(){
  state.view=null;state.selection=null;state.tensor=null;state.tensors=[];state.query='';
  state.expertCatalog=null;state.expertByTensor=new Map();state.results={};state.resultMeta={};
  state.history=[];state.savedRevision=null;state.savedSession=null;state.pendingPatch=null;
  state.exportPath='';state.fields.exportName=suggestExportName();
  research.reset();influence.reset();atlas.reset();
  if(!state.server.model){state.tab='start';return;}
  await loadTensors();await loadExperts();state.tensor=initialTensor();
}
async function recoverManualState(){
  clearManualPreview();
  let current;try{current=await api('/state');}catch{return;}
  const changedSession=current.session_id!==state.server?.session_id;
  if(!changedSession&&current.model?.revision===state.server?.model?.revision)return;
  state.server=current;state.compatibility=current.compatibility||current.runtime?.compatibility||null;
  state.drafts={};state.manualDraft=null;state.manualApplied=null;
  try {
    if(changedSession){
      await resetReplacedModel();
      if(!current.model)return;
    }
    await loadView(changedSession);
  } catch {state.view=null;state.selection=null;}
}
async function loadView(reset=false,requested={}) {
  const tensor=requested.tensor??state.tensor;if(!tensor)return;
  const row=reset?0:requested.row??state.row,col=reset?0:requested.col??state.col;
  const view=await api('/tensor?'+new URLSearchParams({name:tensor,row,col,rows:state.rows,cols:state.cols}));
  if(reset||tensor!==state.tensor||row!==state.row||col!==state.col)clearManualPreview();
  if(reset||tensor!==state.tensor)state.selection=null;
  state.tensor=tensor;state.view=view;
  state.row=view.row??row;state.col=view.col??col;
  const values=state.view.values||[];
  if(!state.selection || !visibleSelection()) {if(values[0]?.length) selectCell(0,0,false);else state.selection=null;}
  else selectCell(state.selection.row-state.row,state.selection.col-state.col,false);
}
function visibleSelection(){return state.selection && state.selection.row>=state.row && state.selection.row<state.row+(state.view?.values?.length||0) && state.selection.col>=state.col && state.selection.col<state.col+(state.view?.values?.[0]?.length||0);}
function indicesFor(row,col) {
  const shape=state.view?.shape||[];if(!shape.length)return[];if(shape.length===1)return[col];
  const indices=[col];for(let i=shape.length-2;i>=0;i--){indices.unshift(row%shape[i]);row=Math.floor(row/shape[i]);}return indices;
}
function selectCell(r,c,paint=true) {
  const row=state.row+r,col=state.col+c;
  if(state.selection?.row!==row||state.selection?.col!==col)clearManualPreview();
  state.selection={row,col,indices:indicesFor(row,col),value:state.view.values[r][c],original:state.view.original_values?.[r]?.[c]??state.view.values[r][c]};
  if(paint)render();
}
function editorDraft(kind) {
  const scope=[state.server?.session_id,state.server?.model?.revision,state.tensor];
  let values;
  if(kind==='edit') {scope.push(state.selection?.indices);values={value:String(state.selection?.value??'')};}
  else {
    scope.push(state.row,state.col,state.view?.values?.length,state.view?.values?.[0]?.length);
    values=kind==='window'?{row:String(state.row),col:String(state.col)}:{operation:'scale',value:'1.1'};
  }
  const key=JSON.stringify(scope);
  if(state.drafts[kind]?.key!==key)state.drafts[kind]={key,values};
  return state.drafts[kind].values;
}
function rememberEditorInput(element) {
  const kind=element.closest?.('[data-form]')?.dataset.form;
  if(element.dataset.editorField&&['edit','window','transform'].includes(kind)){editorDraft(kind)[element.dataset.editorField]=element.value;clearManualPreview();updateManualPreview();}
}
function focusSnapshot() {
  const element=document.activeElement;if(!element||element===document.body)return null;
  const form=element.closest?.('form'),disclosure=element.tagName==='SUMMARY'?element.parentElement?.dataset.disclosure:null;
  return {tag:element.tagName,id:element.id,data:Object.entries(element.dataset||{}),label:element.getAttribute('aria-label'),name:element.getAttribute('name'),type:element.getAttribute('type'),form:form?.dataset.form,researchForm:form?.dataset.researchForm,disclosure,start:element.selectionStart,end:element.selectionEnd};
}
function restoreFocus(saved) {
  if(!saved)return;
  const candidates=Array.from(document.getElementsByTagName(saved.tag));
  const next=candidates.find(element=>{
    const form=element.closest?.('form');
    if((saved.form||saved.researchForm)&&(form?.dataset.form!==saved.form||form?.dataset.researchForm!==saved.researchForm))return false;
    if(saved.label&&element.getAttribute('aria-label')!==saved.label)return false;
    if(saved.id)return element.id===saved.id;
    if(saved.disclosure)return element.parentElement?.dataset.disclosure===saved.disclosure;
    if(saved.data.length)return saved.data.every(([key,value])=>element.dataset[key]===value);
    return (saved.form||saved.researchForm)&&form?.dataset.form===saved.form&&form?.dataset.researchForm===saved.researchForm&&element.getAttribute('name')===saved.name&&element.getAttribute('type')===saved.type;
  });
  if(next){next.focus({preventScroll:true});if(typeof saved.start==='number'&&typeof next.setSelectionRange==='function'){try{next.setSelectionRange(saved.start,saved.end);}catch{}}}
}
async function openModel(path,demo=false) {
  const edits=Number(state.server?.model?.edits||0),unrefreshedApply=Boolean(state.manualApplied?.refreshWarning);
  if((unrefreshedApply||(edits&&(state.savedRevision!==state.server.model.revision||state.savedSession!==state.server.session_id)))&&!window.confirm(`Opening a checkpoint resets this session and discards ${unrefreshedApply?'the applied changes':`${edits} current value changes`}. Any edits you have not exported will be lost. Cancel to export first. Continue?`))return;
  // If the summary read failed after Apply, bind the switch to its acknowledged revision.
  const expected=unrefreshedApply?
    {session_id:state.manualApplied.session,revision:state.manualApplied.revision}:workspaceContext();
  state.server=await api(demo?'/demo':'/open',demo?expected:{...expected,path});
  state.pendingPatch=null;state.fields.exportName=suggestExportName();state.disclosures={};
  state.compatibility=state.server.compatibility||state.server.runtime?.compatibility||null;
  state.query='';state.modelPath='';state.modelPreview=null;state.modelCheckError='';state.pathPreview=null;state.pathError='';state.lastError='';state.savedRevision=null;state.savedSession=null;
  research.reset();influence.reset();atlas.reset();
  state.results={};state.resultMeta={};state.drafts={};state.exportPath='';state.history=[];state.experiments=[];state.selection=null;state.view=null;state.tensor=null;state.tensors=[];state.tab='start';
  state.expertCatalog=null;state.expertByTensor=new Map();state.expertError='';state.manualDraft=null;state.manualPreview=null;state.manualApplied=null;
  await loadTensors();await loadExperts();await loadModels();state.tensor=initialTensor();
  await loadView(true);state.menu=false;render();followRoute();if(!demo)toast('Opened the checkpoint. Source files remain read-only.');
}
async function refreshAfterEdit() {
  state.drafts={};state.manualDraft=null;state.manualPreview=null;state.manualApplied=null;
  const suggested=suggestExportName(),previousSession=state.server.session_id;
  state.pendingPatch=null;
  try{
    await loadState();
    const changedSession=previousSession!==state.server.session_id;
    if(changedSession)await resetReplacedModel();
    if(state.fields.exportName===suggested)state.fields.exportName=suggestExportName();
    await loadView(changedSession);
  }
  catch(error){state.view=null;state.selection=null;throw new Error('The model action completed, but current values could not be refreshed. Select a tensor to reload its values. '+error.message);}
  if(state.tab==='history'&&state.server.model)state.history=(await api('/history')).history||[];
  render();
}
function showManualRefreshWarning(applied,message,reopenRequired=false){
  state.manualDraft=null;state.manualPreview=null;state.view=null;state.selection=null;
  state.manualApplied={...applied,refreshWarning:message,reopenRequired};
  render();toast(`Applied ${count(applied.changes)} stored value changes. ${message}`);
}
async function refreshManualApplied({session,revision,changes,target}){
  const applied={session,revision,changes,target};
  try{await refreshAfterEdit();}
  catch{showManualRefreshWarning(applied,'The change succeeded, but the current weights could not be read. Refresh the current weights before making another change.');return;}
  state.manualApplied=session===state.server.session_id&&revision===state.server.model.revision?applied:null;
  render();toast(state.manualApplied?`Applied ${count(changes)} stored value changes. Undo is available.`:'The change was applied to an earlier model state. Review the current weights before continuing.');
}
function modelSummary(){const m=state.server.model;return `<div class="model-summary">
  <div class="metric"><div class="metric-label">STORED SCALARS ${icon('cpu')}</div><div class="metric-value">${compact(m.parameters)}</div><div class="metric-desc">${count(m.parameters)} elements · weights and buffers</div></div>
  <div class="metric"><div class="metric-label">TENSORS ${icon('layers')}</div><div class="metric-value">${count(typeof m.tensors==='number'?m.tensors:state.tensors.length)}</div><div class="metric-desc">${esc(m.format||'SafeTensors')} · ${bytes(m.bytes)}</div></div>
  <div class="metric"><div class="metric-label">CURRENT REVISION ${icon('clock')}</div><div class="metric-value">r${m.revision??0}</div><div class="metric-desc">Original weights + reversible edits</div></div>
  <div class="metric"><div class="metric-label">MODIFIED VALUES ${icon('sliders')}</div><div class="metric-value">${count(typeof m.edits==='number'?m.edits:0)}<small>weights</small></div><div class="metric-desc">Export to a new checkpoint</div></div>
</div>`;}
function tensorChoices(){
  const query=state.query.toLowerCase(),limit=200;
  if(tensorChoiceCache?.tensors===state.tensors&&tensorChoiceCache.selected===state.tensor&&tensorChoiceCache.query===query)return tensorChoiceCache.result;
  const items=[];let matched=0,selected=null;
  for(const tensor of state.tensors){
    if(tensor.name===state.tensor)selected=tensor;
    if(tensor.name.toLowerCase().includes(query)){matched++;if(items.length<limit)items.push(tensor);}
  }
  if(selected&&!items.includes(selected)){if(items.length===limit)items.pop();items.unshift(selected);}
  const result={items,total:state.tensors.length,matched,matchedShown:items.filter(tensor=>tensor.name.toLowerCase().includes(query)).length,query,selectedOutsideQuery:Boolean(selected&&!selected.name.toLowerCase().includes(query))};
  tensorChoiceCache={tensors:state.tensors,selected:state.tensor,query,result};
  return result;
}
function tensorChoiceSummary(){
  const choice=tensorChoices();if(choice.total<=200&&!choice.query)return '';
  const description=choice.query?`Showing ${count(choice.matchedShown)} of ${count(choice.matched)} matches in ${count(choice.total)} tensors.${choice.selectedOutsideQuery?' Current selection is also shown.':''}`:`Showing ${count(choice.items.length)} of ${count(choice.total)} tensors.`;
  return `<p class="tensor-match-count">${description}${choice.matched>choice.matchedShown?' Search to find any tensor in the checkpoint.':''}</p>`;
}
function tensorSearchControl(context){return state.tensors.length>200||state.query?`<label class="tensor-search-label">Search all checkpoint tensors<input type="search" id="${esc(context)}-tensor-search" data-tensor-query="${esc(context)}" value="${esc(state.query)}" placeholder="Find by layer, expert or tensor name" autocomplete="off"></label>`:'';}
function tensorList(){
  const matching=tensorChoices().items;
  return tensorChoiceSummary()+(matching.length?matching.map(t=>`<button class="tensor-item ${state.tensor===t.name?'selected':''}" data-action="tensor" data-name="${esc(t.name)}" title="${esc(t.name)}" aria-pressed="${state.tensor===t.name}"><span class="name">${esc(t.name)}</span><span class="shape">${esc(t.shape?.length?t.shape.join(' × '):'scalar')} <span class="dot-separator">·</span> ${esc(t.dtype)}</span></button>`).join(''):`<div class="side-placeholder">${state.server?.model?'No matching tensors.':'Open a checkpoint to view<br>its tensors here.'}</div>`);
}
function compatibilityReport(){return state.compatibility||state.server?.compatibility||state.server?.runtime?.compatibility;}
function operationAvailable(name){const op=compatibilityReport()?.operations?.[name];return op===undefined?Boolean(state.server?.runtime?.available):typeof op==='object'?op.available:op;}
function readinessCard(report=compatibilityReport(),preview=false){
  if(!report)return `<div class="readiness-card"><div><h3>Check model readiness</h3><p>Inspect the local configuration, then verify execution before running experiments.</p></div>${preview?'':`<button class="small" data-action="refresh-compatibility">${localize("Check requirements","\uc2e4\ud589 \uc870\uac74 \ud655\uc778")}</button>`}</div>`;
  const blocked=report.status==='inspection_only', loaded=report.status==='loaded', checked=report.execution_check?.status==='passed'&&report.execution_check.checked_revision===state.server?.model?.revision;
  const title=blocked?'Weight inspection available':checked?'Execution checked':loaded?'Model loaded':'Ready for an execution check';
  const blockers=report.blockers||[], warnings=report.warnings||[];
  const operations=report.operations||{};
  const available=key=>typeof operations[key]==='object'?operations[key].available:operations[key];
  const capabilities=[['inspect','Inspect'],['edit','Edit'],['export','Export'],['inference','Run model'],['research','Run experiments']];
  return `<section class="readiness-card ${blocked?'limited':''}" aria-label="Model readiness"><div class="readiness-heading"><div><span class="eyebrow">${preview?'Selected checkpoint':'Current checkpoint'}</span><h3>${title}</h3><p>${esc(report.model_type||'Local model')} · ${esc(report.compute_dtype||'reference precision')} · ${esc(typeof report.device==='string'?report.device:report.device?.requested||report.device?.type||'local device')}</p></div><span class="badge ${blocked?'warn':loaded?'accent':'neutral'}">${blocked?'Limited execution':checked?'Forward pass verified':loaded?'Loaded':'Not yet run'}</span></div><div class="capability-list">${capabilities.map(([key,label])=>`<span class="capability ${available(key)?'available':'unavailable'}">${available(key)?'✓':'—'} ${label}</span>`).join('')}</div>${blockers.length?`<ul class="readiness-issues">${blockers.map(item=>`<li><strong>${esc(item.message||item)}</strong>${item.action?`<span>${esc(item.action)}</span>`:''}</li>`).join('')}</ul>`:''}${warnings.length?`<details class="readiness-details"><summary>${warnings.length} execution note${warnings.length===1?'':'s'}</summary>${warnings.map(item=>`<p>${esc(item.message||item)}</p>`).join('')}</details>`:''}${report.context?.effective_limit?`<p class="caption">Current input limit: ${count(report.context.effective_limit)} tokens, including the target or generated continuation.</p>`:''}<p class="caption">${checked?'Exact checkpoint binding and a bounded forward pass passed. Answer quality and other operations need separate evaluation.':loaded?'Loaded weights are bound to this checkpoint. Run an execution check to test a forward pass.':'Configuration checks do not establish that inference works or that the model answers correctly.'}</p>${!preview&&report.available?`<button class="small" data-action="research-check-runtime">${icon('check')}Verify execution</button>`:''}<details class="json-details"><summary>Compatibility details</summary><pre>${esc(JSON.stringify(report,null,2))}</pre></details></section>`;
}
function modelPicker(){return `<section class="panel model-switcher"><div class="panel-head"><h2>${state.server.model?localize('Open another checkpoint','\ub2e4\ub978 \ubaa8\ub378 \uc5f4\uae30'):localize('Open a local checkpoint','\uc774 \ucef4\ud4e8\ud130\uc758 \ubaa8\ub378 \uc5f4\uae30')}</h2><button class="small ghost" type="button" data-action="refresh-models" aria-label="Refresh checkpoint list">${icon('refresh')}Refresh</button></div><div class="panel-body"><form class="model-picker" data-form="open"><label>${localize("Checkpoint","\ubaa8\ub378 \ud30c\uc77c")}<select id="model-select" name="path" required>${modelOptions()}</select><span class="small-label">${esc(state.server.models_dir||'Configured model directory')}</span></label><button type="button" data-action="check-model" ${state.modelPath?'':'disabled'}>${localize("Check requirements","\uc2e4\ud589 \uc870\uac74 \ud655\uc778")}</button><button class="primary" type="submit" ${state.modelPath?'':'disabled'}>${localize("Open checkpoint","\ubaa8\ub378 \uc5f4\uae30")}</button></form>${!state.models.length?'<p class="caption">No checkpoints found. Put a SafeTensors checkpoint folder in the configured models directory, then refresh. The demo works without downloading a model.</p>':''}${state.server.model?.edits?'<p class="info-note">Export your current edits before opening another checkpoint. A new model starts a new editing session.</p>':''}${state.modelCheckError?`<div class="callout warning" role="alert"><p>${esc(state.modelCheckError)}</p></div>`:''}${state.modelPreview?readinessCard(state.modelPreview,true):''}<details class="readiness-details" data-disclosure="open-by-path"><summary>Open by relative path</summary><p>Use a known checkpoint below the configured models directory when it is not in the discovery list.</p><form class="model-picker" data-form="open-path"><label>Path relative to the models directory<input name="relative_path" data-field="relativePath" value="${esc(state.fields.relativePath)}" placeholder="team/model-checkpoint" required></label><button type="button" data-action="check-model-path">${localize("Check requirements","\uc2e4\ud589 \uc870\uac74 \ud655\uc778")}</button><button class="primary" type="submit">Open this path</button></form><div id="relative-path-preview">${state.pathError?`<div class="callout warning" role="alert"><p>${esc(state.pathError)}</p></div>`:''}${state.pathPreview?readinessCard(state.pathPreview,true):''}</div></details><details class="readiness-details"><summary>Which files can I open?</summary><p>Single or sharded SafeTensors checkpoints can be inspected. Model execution also needs a supported local causal language model configuration and tokenizer. Use Check requirements to see what is available for a checkpoint.</p><p>Use Model library to download from Hugging Face. Convert supported GGUF and packed formats to a separate floating-point copy first. Custom remote code is disabled.</p></details></div></section>`;}
function workspaceContext() {
  return {session_id:state.server.session_id ?? null,revision:state.server.model?.revision ?? null};
}
function hasUnexportedChanges() {
  const model=state.server?.model;
  return Boolean(state.manualApplied?.refreshWarning || (model?.edits &&
    (state.savedSession!==state.server.session_id || state.savedRevision!==model.revision)));
}
function saveStatus() {
  const model=state.server.model;
  if(state.manualApplied?.refreshWarning)return localize('Refresh needed','\uc0c8\ub85c\uace0\uce68 \ud544\uc694');
  if(!model?.edits)return localize('Original values','\uc6d0\ubcf8 \uc0c1\ud0dc');
  return hasUnexportedChanges()?localize(`${count(model.edits)} unexported`,`\ubcc0\uacbd ${count(model.edits)}\uac1c`):localize(`Exported r${model.revision}`,`r${model.revision} \uc800\uc7a5\ub428`);
}
function historyButtons() {
  return ['undo','redo'].map(key=>{
    const label=key==='undo'?'Undo':'Redo';
    const disabled=state.manualApplied?.refreshWarning||!state.server.model['can_'+key];
    return `<button class="small" data-action="${key}" ${disabled?'disabled':''}
      title="${disabled?'No edit available to '+key:label+' the latest edit'}">${icon(key)}${label}</button>`;
  }).join('');
}
function tensorPreview() {
  const values=state.view?.values;
  if(!values?.length || !values[0]?.length)return '';
  const rows=values.length,cols=values[0].length;
  const max=Math.max(...values.flat().map(v=>Number.isFinite(v)?Math.abs(v):0))||1;
  const cells=values.map((row,y)=>row.map((value,x)=>{
    const intensity=Number.isFinite(value)?Math.abs(value)/max:0;
    return `<rect x="${x*10}" y="${y*10}" width="8.6" height="8.6" rx="1.4"
      class="${value<0?'negative':'positive'}" fill="currentColor" opacity="${(.13+.87*intensity).toFixed(3)}"/>`;
  }).join('')).join('');
  return `<figure class="tensor-preview">
    <svg role="img" aria-label="Current ${rows} by ${cols} weight window, scaled by magnitude"
      viewBox="0 0 ${cols*10} ${rows*10}">${cells}</svg>
    <figcaption><code>${esc(state.tensor)}</code>${rows} × ${cols} window</figcaption>
  </figure>`;
}
function taskCards() {
  const edited=state.server.model.edits>0,available=operationAvailable('inference');
  const tasks=[
    ['influence','search','Find influential weights',available?
      'Start with an answer. See which weights change it.':'Search past measurements or check model requirements.'],
    ['compare','graph',edited?'Compare your edits':'Measure a baseline',available?
      'See original and current answers side by side.':'Check what this model needs to generate answers.'],
    ['edit','target','Guide an edit with examples',available?
      'Choose what to improve and which answers to preserve.':'Review the requirements for a measured proposal.']
  ];
  return `<section class="task-grid" aria-label="Model tasks">
    <div class="task-card primary-task">
      <div class="start-copy">
        <h2>${available?localize('Which weight changes the next word?','\ub2e4\uc74c \ub2e8\uc5b4\ub97c \ubc14\uafb8\ub294 \uac00\uc911\uce58\ub294 \ubb34\uc5c7\uc77c\uae4c\uc694?'):localize('Explore weights','\uac00\uc911\uce58 \uc0b4\ud3b4\ubcf4\uae30')}</h2>
        <p>${available?localize('Choose a sentence, adjust one value, then compare the two answers.','\ubb38\uc7a5\uc744 \uace0\ub974\uace0 \uac12\uc744 \ud558\ub098 \ubc14\uafbc \ub4a4, \ub450 \uc751\ub2f5\uc744 \ube44\uad50\ud558\uc138\uc694.'):'Inspect the matrix or map how each weight affects a set of answers.'}</p>
        ${available?'<button class="primary ws-cta" data-action="tab" data-tab="studio">'+icon('sliders')+localize('Open weight studio','\uac00\uc911\uce58 \uc2a4\ud29c\ub514\uc624 \uc5f4\uae30')+'</button>':''}
        <div class="start-weight-actions"><button class="${available?'':'primary'}" data-action="tab" data-tab="explorer">${icon('grid')}${edited?localize('Continue editing','\ud3b8\uc9d1 \uacc4\uc18d\ud558\uae30'):localize('Inspect weights','\uac00\uc911\uce58 \ud45c \ubcf4\uae30')}</button>
          <button data-action="tab" data-tab="atlas">${icon('layers')}${localize('Weight atlas','\uc804\uccb4 \uac00\uc911\uce58 \uac80\uc0c9')}</button></div>
      </div>${tensorPreview()}
    </div>
    ${tasks.map(([tab,i,label,description])=>`<button class="task-card next-task" data-action="tab" data-tab="${tab}">
      ${icon(i)}<span><strong>${label}</strong><span>${description}</span></span>${icon('chevron')}</button>`).join('')}
  </section>`;
}
function executionHelp(model) {
  const blockers=compatibilityReport()?.blockers||[];
  const first=blockers[0];
  const sizeHint=blockers.some(issue=>issue.code==='parameter_limit') && Number.isSafeInteger(model.parameters);
  return `<div class="info-note"><p>${esc(first?.message||localize('Open model readiness to see what is missing for inference.','\uc2e4\ud589 \uc870\uac74\uc744 \uc5f4\uc5b4 \ud544\uc694\ud55c \ud56d\ubaa9\uc744 \ud655\uc778\ud558\uc138\uc694.'))}</p>
    ${sizeHint?`<p>${localize('If memory permits, restart with this additional option','\uba54\ubaa8\ub9ac\uac00 \ucda9\ubd84\ud558\uba74 \uc11c\ubc84 \uc2e4\ud589 \uba85\ub839\uc5d0 \uc774 \uc635\uc158\uc744 \ucd94\uac00\ud558\uc138\uc694')} <code>--max-runtime-parameters ${model.parameters}</code></p>`:''}</div>`;
}
function startView() {
  const model=state.server.model,execution=compatibilityReport()?.execution_check;
  const passed=execution?.status==='passed'&&execution.checked_revision===model.revision;
  const runnable=operationAvailable('inference');
  return `<div class="workspace-overview">
    <div><h1>${esc(model.name)}</h1><p>${count(model.parameters)} stored values in ${count(state.tensors.length)} tensors · ${bytes(model.bytes)} · Revision ${model.revision}</p></div>
    <button class="status-link" data-action="readiness">${icon(runnable?'cpu':'info')}${passed?'Execution verified':runnable?'Check execution':'Inspection only'}${icon('chevron')}</button>
  </div>
  ${!runnable?executionHelp(model):''}
  ${taskCards()}
  <details class="start-model-details" data-disclosure="start-model-readiness">
    <summary>Model readiness and execution checks</summary>${readinessCard()}${research.checkView()}
  </details>${modelPicker()}`;
}
function emptyView() {
  return `<section class="welcome-start">
    <h1>${localize('Start with one weight','\uac00\uc911\uce58 \ud558\ub098\ub85c \uc2dc\uc791\ud558\uae30')}</h1>
    <p>${localize('Change a number and see how the next prediction moves. Your original files stay intact.',
      '\uc22b\uc790 \ud558\ub098\ub97c \ubc14\uafb8\uba70 \ub2e4\uc74c \uc608\uce21\uc744 \ud655\uc778\ud558\uc138\uc694. \uc6d0\ubcf8 \ud30c\uc77c\uc740 \uadf8\ub300\ub85c \uc720\uc9c0\ub429\ub2c8\ub2e4.')}</p>
    <div class="demo-launch">
      <div class="demo-sentence" aria-hidden="true">2 + 2 = <b>4</b> ${icon('arrow')} <strong>6</strong></div>
      <div><h2>${localize('Try the built-in model','\ub0b4\uc7a5 \ubaa8\ub378\ub85c \uc5f0\uc2b5\ud558\uae30')}</h2>
        <p>${localize('A tiny model trains locally. No download or key required.','\uc791\uc740 \ubaa8\ub378\uc744 \uc774 \ucef4\ud4e8\ud130\uc5d0\uc11c \ud559\uc2b5\ud569\ub2c8\ub2e4. \ub2e4\uc6b4\ub85c\ub4dc\ub098 \ud0a4 \uc5c6\uc774 \uc2dc\uc791\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4.')}</p></div>
      <button class="primary" data-action="demo">${icon('play')}${localize('Try the demo','\ub370\ubaa8 \uc2e4\ud589')}</button>
    </div>
    <div class="model-sources">
      <button data-action="tab" data-tab="library" data-source="hub">${icon('search')}${localize('Find a model on Hugging Face','Hugging Face\uc5d0\uc11c \ubaa8\ub378 \ucc3e\uae30')}${icon('arrow')}</button>
      <button data-action="tab" data-tab="convert">${icon('layers')}${localize('Convert a quantized model','\uc591\uc790\ud654 \ubaa8\ub378 \ubcc0\ud658')}</button>
    </div></section>${modelPicker()}`;
}
function navigation(nav,tensorVisible) {
  const model=state.server.model;
  const links=nav.map(([id,i,label])=>{
    const active=state.tab===id;
    return `<button class="nav-button ${active?'active':''}" data-action="tab" data-tab="${id}"
      aria-current="${active?'page':'false'}" ${!model&&!['start','library','convert','experiments'].includes(id)?'disabled title="Open a checkpoint first."':''}>
      ${icon(i)}${label}</button>`;
  });
  return `<aside class="sidebar" id="navigation" aria-label="Workspace navigation">
    <a class="brand" href="#" data-action="home"><span class="brand-mark">${brand}</span><span class="brand-name">Neural Weight Lab</span></a>
    <button class="ghost icon-button sidebar-close" data-action="menu" aria-label="Close navigation menu">${icon('cross')}</button>
    <nav class="side-nav" aria-label="Main menu">${links.slice(0,5).join('')}
      ${model?`<details class="more-nav" data-disclosure="more-nav">
        <summary>${icon('flask')}${localize('Experiments','\uc2e4\ud5d8 \ub3c4\uad6c')}${icon('chevron')}</summary>
        ${links.slice(5,-2).join('')}
      </details>`:''}
      ${links.slice(-2).join('')}</nav>
    <div class="tensor-navigation ${tensorVisible?'':'collapsed'}">
      <details class="sidebar-tensors" data-disclosure="sidebar-tensors">
        <summary>All checkpoint tensors <span class="tensor-count">${count(state.tensors.length)}</span></summary>
        <div class="search-wrap">${icon('search')}<input id="tensor-search" type="search" placeholder="Find a tensor" value="${esc(state.query)}" aria-label="Search tensors" autocomplete="off"></div>
        <div class="tensor-list" id="tensor-list">${tensorVisible?tensorList():''}</div>
      </details>
    </div>
    <div class="sidebar-footer"><span class="live-dot"></span>${localize("Local server","\ub85c\uceec \uc11c\ubc84")}<span class="version">v${esc(state.server.version)}</span></div>
  </aside>`;
}
function header(model) {
  const light=document.documentElement.dataset.theme==='light';
  return `<header class="topbar">
    <button class="ghost icon-button menu-toggle" data-action="menu" aria-label="Open navigation menu" aria-controls="navigation" aria-expanded="${state.menu}">${icon('menu')}</button>
    <div class="breadcrumb">${icon('folder')}<span class="current">${esc(model?.name||localize('No model open','\ubaa8\ub378 \ubbf8\uc120\ud0dd'))}</span>
      ${model?`<span class="badge neutral">r${model.revision}</span>`:''}</div>
    <div class="topbar-right">
      ${model?`<button class="small ghost change-model" data-action="change-model" aria-label="Change model">${icon('refresh')}<span>${localize('Change model','\ubaa8\ub378 \ubcc0\uacbd')}</span></button>
        <button class="small export-link ${hasUnexportedChanges()?'pending':''}" data-action="tab" data-tab="history">
          <span class="save-state">${saveStatus()}</span>${icon('down')}${localize('Export','\ub0b4\ubcf4\ub0b4\uae30')}</button>`:''}
      <button class="ghost icon-button" data-action="theme" title="Use ${light?'dark':'light'} theme" aria-label="Use ${light?'dark':'light'} theme">${icon(light?'moon':'sun')}</button>
    </div>
  </header>`;
}
function pageContent(page) {
  if(state.tab==='library')return library.view();
  if(state.tab==='convert')return converter.view();
  if(!state.server.model&&state.tab!=='experiments')return emptyView();
  if(state.tab==='start')return startView();
  if(state.tab==='studio')return studio.view();
  const actions=state.tab==='explorer'?`${historyButtons()}<button class="primary small" data-action="tab" data-tab="compare">Compare effects${icon('arrow')}</button>`:
    state.tab==='experiments'?`<button class="small" data-action="download-experiments">${icon('down')}Download history</button><button class="small" data-action="refresh-experiments">${icon('refresh')}Refresh</button>`:'';
  const views={
    explorer:()=>`<details class="checkpoint-details" data-disclosure="checkpoint-details"><summary>Checkpoint details</summary>${modelSummary()}</details>`+explorer(),
    atlas:atlas.view,influence:influence.view,analysis:analysisView,experiments:experimentsView,history:historyView
  };
  return `<div class="page-head"><div><h1>${page[0]}</h1><p>${page[1]}</p></div><div class="head-actions">${actions}</div></div>
    ${views[state.tab]?views[state.tab]():research.view(state.tab)}`;
}
function setTheme(theme) {
  document.documentElement.dataset.theme=theme;
  document.documentElement.style.colorScheme=theme;
  window.dispatchEvent(new Event('nwl-theme-change'));
  const button=$('[data-action="theme"]');
  if(button) {
    const label=`Use ${theme==='light'?'dark':'light'} theme`;
    button.title=label;button.setAttribute('aria-label',label);
    button.innerHTML=icon(theme==='light'?'moon':'sun');
  }
}
try{setTheme(localStorage.getItem('nwl-theme')==='light'?'light':'dark');}catch{setTheme('dark');}


// Background refreshes must not detach a sidebar button between pointerdown
// and click, or replace the main landmark while it holds keyboard focus.
function renderPane(tab) {
  if(state.tab!==tab)return;
  const selector=tab==='library'?'#library-root':'.convert-page';
  const root=$(selector);
  if(!root)return;
  const pane=tab==='library'?library:converter;
  const focused=root.contains(document.activeElement)?focusSnapshot():null;
  root.querySelectorAll('details[data-disclosure]').forEach(node=>{state.disclosures[node.dataset.disclosure]=node.open;});
  root.outerHTML=pane.view();
  $(selector).querySelectorAll('details[data-disclosure]').forEach(node=>{node.open=Boolean(state.disclosures[node.dataset.disclosure]);});
  pane.bind();
  restoreFocus(focused);
}
function render() {
  if(!state.server||!$('#app'))return;
  const focused=focusSnapshot();
  state.disclosures ||= {};
  document.querySelectorAll('details[data-disclosure]').forEach(node=>{state.disclosures[node.dataset.disclosure]=node.open;});
  const m=state.server.model;
  const pages={atlas:['Weight atlas','Search a full scan by behavior, layer or exact coordinate.'],influence:['Influence map','Find a weight from an answer, or see what changes when you adjust a weight.'],start:['Start','Choose a task for your current model.'],explorer:['Experts and weights','Choose a component, preview a change, then compare the model.'],compare:['Compare effects','Evaluate original and edited weights on the same examples.'],edit:['Guided edit','Define a goal, preserve examples, and review a measured proposal.'],analysis:['Weight experiments','Measure the effects of a selected weight or tensor.'],research:['Advanced tools','Choose a specific research question and keep its supporting evidence.'],experiments:['Saved results','Measurements remain linked to their model and revision.'],history:['Export and history','Review reversible edits and save a separate checkpoint.']};
  const page=pages[state.tab]||pages.start;
  document.documentElement.lang=state.uiKo?'ko':'en';
  const nav=[['start','grid',localize('Start','\uc2dc\uc791')],['library','folder',localize('Model library','\ubaa8\ub378 \ub77c\uc774\ube0c\ub7ec\ub9ac')],
    ['convert','layers',localize('Convert models','\ubaa8\ub378 \ubcc0\ud658')],['studio','sliders',localize('Weight studio','\uac00\uc911\uce58 \uc2a4\ud29c\ub514\uc624')],
    ['explorer','grid',localize('Weights','\uac00\uc911\uce58 \ud45c')],['atlas','layers',localize('Weight atlas','\uc804\uccb4 \uac00\uc911\uce58 \uac80\uc0c9')],['influence','search',localize('Influence map','\uc601\ud5a5 \ubd84\uc11d')],['compare','graph',localize('Compare effects','\uc751\ub2f5 \ube44\uad50')],['edit','target',localize('Guided edit','\ubaa9\ud45c\uc5d0 \ub9de\uac8c \uc218\uc815')],['research','flask',localize('Advanced tools','\uace0\uae09 \ub3c4\uad6c')],['experiments','layers',localize('Saved results','\uc800\uc7a5\ud55c \uacb0\uacfc')],['history','clock',localize('Export and history','\ub0b4\ubcf4\ub0b4\uae30 \ubc0f \uae30\ub85d')]];
  const tensorVisible=['explorer','analysis','edit'].includes(state.tab);
  $('#app').innerHTML=`<div class="shell ${state.menu?'menu-open':''}">
    ${navigation(nav,tensorVisible)}
    <div class="workspace">${header(m)}
      <main id="main" tabindex="-1">
        ${state.lastError?`<div class="callout warning workspace-error" role="alert"><div><strong>Action interrupted</strong>
          <p>${esc(state.lastError)}</p>${state.staleContext?'<button data-action="reload-workspace">Reload current workspace</button>':''}</div>
          <button class="small ghost" data-action="dismiss-error" aria-label="Dismiss error">${icon('cross')}</button></div>`:''}
        ${pageContent(page)}
        ${m&& !['library','convert'].includes(state.tab)?`<div class="evidence-footer">${icon('shield')}<span>${localize('Measurements cover the tested inputs and model revision only.','\uc2e4\uce21 \uacb0\uacfc\ub294 \uc774 \uc785\ub825\uacfc \ubaa8\ub378 \ubc84\uc804\uc5d0\uc11c \ud655\uc778\ud55c \uac12\uc785\ub2c8\ub2e4.')}</span></div>`:''}
      </main>
    </div></div>${assistant.view()}`;
  if(state.menu)$('.workspace').inert=true;
  document.querySelectorAll('details[data-disclosure]').forEach(node=>{node.open=Boolean(state.disclosures[node.dataset.disclosure]);});
  for(const select of document.querySelectorAll('.impact select,select[data-research-field="module"]')){
    const option=select.querySelector('option[selected]');
    if(option)select.value=option.value;
  }
  const selectedExpert=expertContext();
  for(const [id,value] of [['expert-layer',selectedExpert?.layer.index],['expert-choice',selectedExpert?.expert.id],['expert-component',selectedExpert?.component.id]]){const select=document.getElementById(id);if(select)select.value=value===undefined?'':String(value);}
  document.querySelectorAll('[data-tensor-picker],[data-edit-tensor]').forEach(select=>{select.value=state.tensor||'';});
  library.bind();
  converter.bind();
  assistant.bind();
  const more=$('.more-nav');
  if(more?.querySelector('.active'))more.open=true;
  atlas.bind();
  restoreFocus(focused);
}
function modelOptions(){return `<option value="">${localize("Select a checkpoint","\ubaa8\ub378 \uc120\ud0dd")}</option>${state.models.filter(m=>m.kind!=='gguf').map(m=>`<option value="${esc(m.path)}" ${m.path===state.modelPath?'selected':''}>${esc(m.path===m.name||!m.name?m.path:m.name+" · "+m.path)}</option>`).join('')}`;}

function componentLabel(component){return ({down:'Output weights',up:'Input expansion',gate:'Input gate'})[component?.id]||component?.label||'Weight component';}
function componentDescription(component){return ({down:'Combines the expert’s intermediate values into its output.',up:'Projects incoming values into the expert’s intermediate dimension.',gate:'The internal gate projection used in this expert’s feed-forward computation.'})[component?.id]||'';}
function currentTargetLabel(){const context=expertContext();return context?`${context.layer.label} → ${context.expert.label} → ${componentLabel(context.component)}`:state.tensor||'Choose a weight tensor';}
function tensorPicker(){return `${tensorSearchControl('weights')}<label>Weight tensor<select data-tensor-picker aria-label="Choose a weight tensor">${tensorChoices().items.map(t=>`<option value="${esc(t.name)}" ${t.name===state.tensor?'selected':''}>${esc(t.name)} · ${esc(t.shape?.join(' × ')||'scalar')}${t.editable===false?' · read-only':''}</option>`).join('')}</select></label>${tensorChoiceSummary()}`;}
function expertBrowser(){
  const catalog=state.expertCatalog,context=expertContext(),layers=catalog?.layers||[],supported=catalog?.status==='supported'&&layers.length;
  const tensor=state.tensors.find(t=>t.name===state.tensor);
  return `<section class="panel weight-browser" id="expert-browser" aria-label="Choose model weights"><div class="panel-head"><h2>1. Choose weights</h2><span class="badge neutral">${supported?'MoE experts':catalog?.status==='no_experts'?'Dense model':'Checkpoint tensors'}</span></div><div class="panel-body">${supported?`<div class="expert-selectors"><label>Layer<select id="expert-layer" data-expert-level="layer" aria-label="Layer"><option value="" ${context?'':'selected'} disabled>Choose a layer</option>${layers.map(layer=>`<option value="${layer.index}" ${context?.layer.index===layer.index?'selected':''}>${esc(layer.label)}</option>`).join('')}</select></label><label>Expert<select id="expert-choice" data-expert-level="expert" aria-label="Expert" ${context?'':'disabled'}>${context?context.layer.experts.map(expert=>`<option value="${esc(expert.id)}" ${expert.id===context.expert.id?'selected':''}>${esc(expert.label)}</option>`).join(''):'<option>Choose a layer first</option>'}</select></label><label>Component<select id="expert-component" data-expert-level="component" aria-label="Component" ${context?'':'disabled'}>${context?context.expert.components.map(component=>`<option value="${esc(component.id)}" ${component.id===context.component.id?'selected':''}>${esc(componentLabel(component))}${component.editable===false?' · read-only':''}</option>`).join(''):'<option>Choose an expert first</option>'}</select></label></div><p class="component-description">${context?esc(componentDescription(context.component)):'Choose a layer to browse its experts, or keep the tensor selected below.'}</p><p class="hint">Expert numbers are checkpoint identities. Their names and weight sizes do not identify an ability.</p><details class="weight-details" data-disclosure="browse-all-tensors"><summary>Browse all checkpoint tensors</summary>${tensorPicker()}</details>`:`<p class="component-description">${esc(catalog?.message||state.expertError||'Expert metadata is unavailable. Choose a checkpoint tensor to inspect its values.')}</p>${tensorPicker()}${state.expertError?'<button class="small" data-action="refresh-experts">Retry expert discovery</button>':''}`}
  ${tensor?`<details class="weight-details" data-disclosure="component-metadata"><summary>Exact checkpoint name, shape and storage</summary><dl class="component-metadata"><dt>Tensor</dt><dd><code>${esc(tensor.name)}</code></dd><dt>Shape</dt><dd>${esc(tensor.shape?.join(' × ')||'scalar')}</dd><dt>Storage</dt><dd>${esc(tensor.dtype)} · ${count(tensor.count??tensor.shape?.reduce((a,b)=>a*b,1))} values</dd>${context?`<dt>Projection</dt><dd>${esc(context.component.label)} · ${esc(context.component.id)}</dd>`:''}</dl></details>`:''}</div></section>`;
}
function manualEditDraft(){
  const key=JSON.stringify([state.server?.session_id,state.server?.model?.revision,state.tensor,state.row,state.col,state.view?.values?.length,state.view?.values?.[0]?.length]);
  const cellKey=JSON.stringify(state.selection?.indices);
  if(state.manualDraft?.key!==key){state.manualDraft={key,cellKey,scope:'window',percent:'5',cellValue:String(state.selection?.value??'')};clearManualPreview();}
  else if(state.manualDraft.cellKey!==cellKey){state.manualDraft.cellKey=cellKey;state.manualDraft.cellValue=String(state.selection?.value??'');clearManualPreview();}
  return state.manualDraft;
}
function manualSignature(){const draft=manualEditDraft();return JSON.stringify([draft.key,draft.cellKey,draft.scope,draft.percent,draft.cellValue]);}
function manualRequest(){
  const draft=manualEditDraft(),text=draft.scope==='cell'?draft.cellValue:draft.percent;
  if(!String(text).trim()||!Number.isFinite(Number(text)))throw new Error('Enter a finite number for the requested change.');
  if(!state.view||!state.selection)throw new Error('Read and select a weight before previewing a change.');
  const request={session_id:state.server.session_id,revision:state.server.model.revision,tensor:state.tensor,scope:draft.scope,operation:draft.scope==='cell'?'set':'scale',value:draft.scope==='cell'?Number(text):1+Number(text)/100};
  return draft.scope==='cell'?{...request,indices:state.selection.indices.slice()}:{...request,row:state.row,col:state.col,rows:state.view.values.length,cols:state.view.values[0]?.length||0};
}
function manualDescription(){
  const draft=manualEditDraft();
  if(draft.scope==='cell')return `Set only W[${state.selection?.indices.join(', ')}] to the requested value. The server will show its stored value before you apply it.`;
  const percentage=Number(draft.percent);
  return String(draft.percent).trim()&&Number.isFinite(percentage)?`Multiply each displayed value by ${Number((1+percentage/100).toPrecision(12))}. This changes this window of weights; it does not measure expert behavior.`:'Enter the percentage change to preview.';
}
function manualPreviewView(){
  const record=state.manualPreview;
  if(!record||record.signature!==manualSignature())return '<p class="hint preview-hint">Preview the stored result, then apply it when the scope and values are right.</p>';
  const p=record.result,samples=p.samples||[],shown=samples.slice(0,3);
  return `<section class="weight-preview" aria-label="Weight change preview"><div class="preview-heading"><h3 id="weight-preview-heading" tabindex="-1">Review the stored change</h3><span class="badge">${esc(p.dtype)}</span></div><p><strong>${count(p.changed)} of ${count(p.count)} values will change.</strong> ${count(p.rounding_count)} requested values round to the storage format.</p><p class="preview-scope">${esc(record.target)}<br>${p.scope==='cell'?`Weight [${esc(p.request.indices.join(', '))}]`:`Rows ${p.bounds.row}–${p.bounds.row+p.bounds.rows-1} · Columns ${p.bounds.col}–${p.bounds.col+p.bounds.cols-1}`} · revision ${p.revision}</p>
  <div class="preview-actions"><button class="primary" data-action="weight-apply" ${p.changed>0?'':'disabled'}>${p.changed>0?`Apply to ${count(p.count)} ${p.scope==='cell'?'selected value':'displayed values'}`:'No stored values would change'}</button><button class="ghost" data-action="clear-weight-preview">Cancel preview</button></div>
  <p class="hint preview-sample-label">${count(shown.length)} sample ${shown.length===1?'value':'values'} · scroll across to read the complete numbers</p><div class="table-wrap"><table class="preview-table"><thead><tr><th>Weight</th><th>Current</th><th>Stored after</th></tr></thead><tbody>${shown.map(sample=>`<tr><td class="mono">[${esc(sample.indices.join(', '))}]</td><td><code>${esc(sample.before)}</code></td><td><code>${esc(sample.after)}</code></td></tr>`).join('')}</tbody></table></div>
  <details class="weight-details" data-disclosure="preview-requested-values"><summary>All ${count(samples.length)} exact sample values and rounding</summary><p class="hint">${samples.length<p.count?`These samples come from the ${count(p.count)} values in the stated scope. `:''}The server calculates stored values using the checkpoint’s storage format.</p><div class="table-wrap"><table class="preview-details-table"><thead><tr><th>Weight</th><th>Current</th><th>Requested</th><th>Stored after</th></tr></thead><tbody>${samples.map(sample=>`<tr><td>[${esc(sample.indices.join(', '))}]</td><td><code>${esc(sample.before)}</code></td><td><code>${esc(sample.requested)}</code></td><td><code>${esc(sample.after)}</code></td></tr>`).join('')}</tbody></table></div></details></section>`;
}
function updateManualPreview(){
  const preview=$('#manual-preview');if(preview)preview.innerHTML=manualPreviewView();
  const description=$('#manual-change-description');if(description)description.textContent=manualDescription();
}
function manualPanel(){
  const draft=manualEditDraft(),values=state.view.values,visible=values.length*(values[0]?.length||0),tensor=state.tensors.find(t=>t.name===state.tensor),total=tensor?.count??state.view.shape?.reduce((a,b)=>a*b,1)??visible;
  const applied=state.manualApplied?.session===state.server.session_id&&state.manualApplied?.revision===state.server.model.revision?state.manualApplied:null;
  return `<section class="panel manual-controls" aria-label="Adjust weights"><div class="panel-head"><h2 id="adjust-weights" tabindex="-1">3. Preview a weight change</h2></div><div class="panel-body"><div class="manual-target"><strong>${esc(currentTargetLabel())}</strong><span>${draft.scope==='cell'?'1 selected value':`${count(visible)} displayed values`} of ${count(total)} in this component</span><span>${draft.scope==='cell'?`Weight [${state.selection.indices.join(', ')}]`:`Rows ${state.row}–${state.row+values.length-1} · Columns ${state.col}–${state.col+(values[0]?.length||0)-1}`}</span></div>${!editable()?'<p class="callout warning">This storage type is read-only. Select an editable component to change its values.</p>':''}<form data-form="weight-preview" class="form-stack"><fieldset class="manual-scope"><legend>What should change?</legend><div><button type="button" data-action="manual-scope" data-scope="window" class="${draft.scope==='window'?'active':''}" aria-pressed="${draft.scope==='window'}">Displayed window (${count(visible)})</button><button type="button" data-action="manual-scope" data-scope="cell" class="${draft.scope==='cell'?'active':''}" aria-pressed="${draft.scope==='cell'}">One selected weight</button></div></fieldset>${draft.scope==='window'?`<div class="percent-presets" role="group" aria-label="Percentage presets">${[-10,-5,-1,1,5,10].map(percent=>`<button type="button" data-action="manual-percent" data-percent="${percent}" aria-pressed="${draft.percent===String(percent)}" class="${draft.percent===String(percent)?'active':''}">${percent>0?'+':''}${percent}%</button>`).join('')}</div><label>Change by (%)<input type="number" step="any" name="percent" data-manual-field="percent" value="${esc(draft.percent)}" required></label>`:`<div class="value-pair"><div><div class="label">Original</div><div class="value mono">${esc(state.selection.original)}</div></div><div><div class="label">Current</div><div class="value mono">${esc(state.selection.value)}</div></div></div><label>Requested weight value<input type="number" step="any" name="cellValue" data-manual-field="cellValue" value="${esc(draft.cellValue)}" required></label>`}<p class="hint" id="manual-change-description">${esc(manualDescription())}</p><button type="submit" class="primary" ${editable()?'':'disabled'}>${icon('sliders')}Preview change</button></form><div id="manual-preview" aria-live="polite">${manualPreviewView()}</div>${applied?`<div class="manual-applied" role="status"><strong>Applied ${count(applied.changes)} stored value changes.</strong><p>${esc(applied.target)} · revision ${applied.revision}</p><div class="inline-actions"><button data-action="undo" data-session-id="${esc(applied.session)}" data-revision="${applied.revision}">${icon('undo')}Undo this change</button><button data-action="tab" data-tab="compare">Compare effects${icon('arrow')}</button></div></div>`:''}<p class="compare-scope-note">Compare effects measures all current edits in this model, including changes made earlier in this session.</p></div></section>`;
}
function matrixDimensions(){
  return state.view.matrix_shape || [state.view.values.length, state.view.values[0].length];
}
function focusWeightCell(){
  const cell = $('.cell.selected');
  cell?.focus({preventScroll:true});
  cell?.scrollIntoView?.({block:'nearest',inline:'nearest'});
}
async function navigateToWeight(row, col){
  const values = state.view.values;
  const isVisible = (target, start, size) => start <= target && target < start + size;
  const insideRows = isVisible(row, state.row, values.length);
  const insideCols = isVisible(col, state.col, values[0].length);
  const viewport = $('.matrix-wrapper');
  const scroll = {top:viewport?.scrollTop || 0, left:viewport?.scrollLeft || 0};
  if(!insideRows || !insideCols){
    await loadView(false,{
      row:insideRows ? state.row : Math.floor(row / state.rows) * state.rows,
      col:insideCols ? state.col : Math.floor(col / state.cols) * state.cols
    });
  }
  selectCell(row - state.row, col - state.col);
  const nextViewport = $('.matrix-wrapper');
  if(nextViewport){
    if(insideRows)nextViewport.scrollTop = scroll.top;
    if(insideCols)nextViewport.scrollLeft = scroll.left;
  }
  focusWeightCell();
}
function handleWeightKeys(event){
  const cell = event.target.closest?.('[data-action="cell"]');
  if(!cell || event.altKey || event.shiftKey)return;
  const wholeMatrix = event.ctrlKey || event.metaKey;
  if(wholeMatrix && !['Home','End'].includes(event.key))return;
  const [height,width] = matrixDimensions();
  let row = state.row + Number(cell.dataset.row);
  let col = state.col + Number(cell.dataset.col);
  switch(event.key){
    case 'ArrowUp': row--; break;
    case 'ArrowDown': row++; break;
    case 'ArrowLeft': col--; break;
    case 'ArrowRight': col++; break;
    case 'PageUp': row -= state.rows; break;
    case 'PageDown': row += state.rows; break;
    case 'Home': col = 0; if(wholeMatrix)row = 0; break;
    case 'End': col = width - 1; if(wholeMatrix)row = height - 1; break;
    default: return;
  }
  event.preventDefault();
  if(state.busy)return;
  row = Math.max(0, Math.min(height - 1, row));
  col = Math.max(0, Math.min(width - 1, col));
  if(row === state.selection.row && col === state.selection.col)return;
  const insideWindow = row >= state.row && row < state.row + state.view.values.length &&
    col >= state.col && col < state.col + state.view.values[0].length;
  if(insideWindow)navigateToWeight(row,col);
  else action('Reading the requested weight…',() => navigateToWeight(row,col));
}
function coordinateDraft(){
  const key = JSON.stringify([state.server.session_id,state.server.model.revision,state.tensor]);
  if(state.weightCoordinateDraft?.key !== key)state.weightCoordinateDraft = {key,value:'',error:''};
  return state.weightCoordinateDraft;
}
function weightCoordinateForm(shape){
  if(!shape.length)return '';
  const draft = coordinateDraft();
  const example = shape.map(() => '0').join(', ');
  return `<form class="weight-coordinate-form" data-weight-coordinate>
    <div class="weight-coordinate-fields"><label for="weight-coordinate">Weight indices</label><input
      id="weight-coordinate" name="coordinate" type="text" placeholder="${example}" value="${esc(draft.value)}"
      maxlength="512" autocapitalize="off" autocomplete="off" spellcheck="false"
      aria-invalid="${Boolean(draft.error)}" aria-describedby="weight-coordinate-help weight-coordinate-error">
    <button type="submit">Go to weight</button></div>
    <p class="caption" id="weight-coordinate-help">Enter ${count(shape.length)} zero-based ${shape.length===1?'index':'indices separated by commas'}.</p>
    <p class="caption" id="weight-coordinate-error" role="alert" ${draft.error?'':'hidden'}>${esc(draft.error)}</p>
  </form>`;
}
function parseWeightCoordinate(text,shape){
  const cleaned = text.replace(/^(?:w\s*)?\[([^\]]*)\]$/i,'$1');
  const entries = cleaned.split(',').map(value => value.trim());
  if(entries.length !== shape.length || entries.some(entry => !/^\d+$/.test(entry)))
    throw new Error(`Enter ${shape.length} zero-based ${shape.length===1?'integer index':'integer indices separated by commas'}.`);
  const indices = entries.map(Number);
  for(let axis=0;axis<indices.length;axis++){
    if(!Number.isSafeInteger(indices[axis]) || indices[axis] >= shape[axis])
      throw new Error(`Index ${axis+1} must be between 0 and ${count(shape[axis]-1)}.`);
  }
  const row = indices.slice(0,-1).reduce((flat,index,axis) => flat * shape[axis] + index,0);
  return {row,col:indices.at(-1)};
}
document.addEventListener('input',event => {
  if(event.target.id !== 'weight-coordinate')return;
  Object.assign(coordinateDraft(),{value:event.target.value,error:''});
  event.target.setAttribute('aria-invalid','false');
  const error = $('#weight-coordinate-error');
  error.textContent = '';
  error.hidden = true;
});
document.addEventListener('submit',event => {
  if(!event.target.matches?.('[data-weight-coordinate]'))return;
  event.preventDefault();
  if(state.busy)return;
  const input = $('#weight-coordinate',event.target);
  const draft = coordinateDraft();
  draft.value = input.value;
  let position;
  try{
    position = parseWeightCoordinate(draft.value.trim(),state.view.shape);
  }catch(error){
    draft.error = error.message;
    const feedback = $('#weight-coordinate-error');
    feedback.hidden = false;
    feedback.textContent = draft.error;
    input.setAttribute('aria-invalid','true');
    input.focus();
    return;
  }
  draft.error = '';
  action('Reading the requested weight…',() => navigateToWeight(position.row,position.col));
});
function selectedWeightSummary(selection, view){
  const row = selection.row - view.row;
  const col = selection.col - view.col;
  const original = view.original_values?.[row] ? view.original_values[row][col] : selection.value;
  return `<div class="selected-weight-summary">
    <button class="primary small" data-action="studio-coordinate">${icon('sliders')}Try in studio</button>
    <button class="small" data-action="atlas-coordinate">${icon('layers')}View in atlas</button>
    <button class="small" data-action="inspect-impact">${icon('search')}Measure influence</button>
    <span>Selected <code>W[${selection.indices.join(', ')}]</code></span>
    <span>Current <code>${esc(selection.value ?? 'Non-finite')}</code></span>
    ${original!==selection.value?`<span>Original <code>${esc(original ?? 'Non-finite')}</code></span>`:''}
  </div>`;
}
function explorer(){
  if(state.manualApplied?.refreshWarning){
    const applied=state.manualApplied;
    return `<section class="panel manual-applied" role="status" data-session-id="${esc(applied.session)}" data-revision="${applied.revision}"><div class="panel-head"><h2>Change applied</h2></div><div class="panel-body"><p><strong>${count(applied.changes)} stored value changes</strong> · revision ${applied.revision}</p><p>${esc(applied.target)}</p><p class="callout warning">${esc(applied.refreshWarning)}</p><div class="inline-actions">${applied.reopenRequired?'':'<button class="primary" data-action="refresh-manual-applied">Refresh current weights</button>'}<button data-action="tab" data-tab="start">Choose a checkpoint</button></div></div></section>`;
  }
  if(!state.view)return expertBrowser()+`<div class="panel"><div class="history-empty">Choose a component above to read its weights.</div></div>`;
  const v=state.view,selected=state.selection,values=v.values||[],ncols=values[0]?.length||0;
  if(!values.length||!ncols)return expertBrowser()+`<section class="panel empty-weight-view"><div class="history-empty"><h2>This tensor has no weight values.</h2><p>Choose another component above to inspect or change its weights.</p></div></section>`;
  const windowDraft=editorDraft('window'),transformDraft=editorDraft('transform');
  const dims=matrixDimensions(),stats=v.stats||{};
  const max=Math.max(Math.abs(stats.min ?? 0),Math.abs(stats.max ?? 0));
  const headers = Array.from({length:ncols},(_,col) =>
    `<span class="matrix-label" role="columnheader" aria-colindex="${state.col+col+2}">${state.col+col}</span>`
  );
  const matrixRows = values.map((valuesInRow,visibleRow) => {
    const row = state.row + visibleRow;
    const cells = valuesInRow.map((value,visibleCol) => {
      const col = state.col + visibleCol;
      const intensity = max && Number.isFinite(value) ? Math.abs(value) / max * 100 : 0;
      const sign = value < 0 ? 'negative' : value > 0 ? 'positive' : 'zero';
      const current = selected.row === row && selected.col === col;
      const original = v.original_values?.[visibleRow] ? v.original_values[visibleRow][visibleCol] : value;
      const changed = original !== value;
      const index = indicesFor(row,col).join(', ');
      const exactValue = value ?? 'Non-finite';
      return `<div class="matrix-gridcell" role="gridcell" aria-colindex="${col+2}" aria-selected="${current}">
        <button class="cell ${current?'selected':''} ${changed?'changed':''}" data-sign="${sign}"
          style="--weight-intensity:${intensity}%" tabindex="${current?0:-1}"
          data-action="cell" data-row="${visibleRow}" data-col="${visibleCol}"
          title="W[${index}] = ${esc(exactValue)}${changed?' (modified)':''}"
          aria-label="Weight ${index||'scalar'}: ${esc(exactValue)}" aria-pressed="${current}">${state.numeric?esc(number(value,3)):''}</button>
      </div>`;
    });
    return `<div class="matrix-row" role="row" aria-rowindex="${row+2}"><span class="matrix-label row" role="rowheader" aria-colindex="1">${row}</span>${cells.join('')}</div>`;
  });
  const lastRow = state.row + values.length - 1;
  const lastCol = state.col + ncols - 1;
  const rowHeaderWidth = Math.max(3,String(lastRow).length+1);
  return `${expertBrowser()}<div class="explorer-grid manual-workspace"><section class="panel manual-matrix">
  <div class="panel-head"><div><h2>2. Inspect weights</h2>
  <div class="tensor-title">${esc(expertContext()?componentLabel(expertContext().component):v.name)}</div>
  <div class="tensor-meta"><span class="badge">${esc(v.shape?.length?v.shape.join(' × '):'scalar')}</span><span class="badge">${esc(v.dtype)}</span></div></div>
  <div class="inspect-options"><button class="small jump-to-adjust" data-action="jump-to-adjust">Edit settings ${icon('sliders')}</button>
  <div class="toggle-group" role="group" aria-label="Weight display mode">
    <button class="${state.numeric?'':'active'}" data-action="display" data-mode="heatmap" aria-label="Show heatmap" aria-pressed="${!state.numeric}">Heatmap</button>
    <button class="${state.numeric?'active':''}" data-action="display" data-mode="numeric" aria-label="Show numeric matrix" aria-pressed="${state.numeric}">Numbers</button>
  </div></div></div>
  ${weightCoordinateForm(v.shape)}
  <details class="weight-details matrix-address" data-disclosure="matrix-address"><summary>Set window start</summary><form class="matrix-toolbar" data-form="window"><div class="matrix-coordinates"><label>Row <input type="number" name="row" data-editor-field="row" value="${esc(windowDraft.row)}" min="0" max="${Math.max(0,dims[0]-1)}" aria-label="Starting row" required></label><label>Column <input type="number" name="col" data-editor-field="col" value="${esc(windowDraft.col)}" min="0" max="${Math.max(0,dims[1]-1)}" aria-label="Starting column" required></label><button type="submit">Show window</button></div><span class="caption mono">${values.length} × ${ncols} window</span></form></details>
  <div class="matrix-wrapper"><div class="matrix ${state.numeric?'numeric':''}"
    style="grid-template-columns:${rowHeaderWidth}ch repeat(${ncols}, minmax(${state.numeric?'13ch':'var(--gap-6)'}, 1fr))"
    role="grid" aria-label="Actual weight matrix" aria-rowcount="${dims[0]+1}" aria-colcount="${dims[1]+1}"
    aria-describedby="weight-keyboard-hint">
    <div class="matrix-row" role="row" aria-rowindex="1"><span class="matrix-label" role="columnheader" aria-colindex="1" aria-label="Row index"></span>${headers.join('')}</div>
    ${matrixRows.join('')}
  </div></div>
  ${selectedWeightSummary(selected,v)}
  <div class="matrix-caption"><span id="weight-keyboard-hint">Arrow keys move between weights. Home and End go to the row edges. Page Up and Page Down move by a window.${v.shape.length>2?' Matrix rows combine the leading tensor dimensions.':''}</span>
  ${!state.numeric&&max>0?`<span class="legend"><span>−${number(max,2)}</span><span class="legend-scale"></span><span>+${number(max,2)}</span></span>`:''}</div>
  <div class="page-controls matrix-nav"><span class="mono">Rows ${count(state.row)}–${count(lastRow)} of ${count(dims[0])}<br>Columns ${count(state.col)}–${count(lastCol)} of ${count(dims[1])}</span>
  <div class="page-control-group" aria-label="Page through the matrix">
  <button class="small ghost" data-action="page" data-axis="row" data-step="-1" ${state.row===0?'disabled':''}>Previous rows</button>
  <button class="small ghost" data-action="page" data-axis="row" data-step="1" ${lastRow+1>=dims[0]?'disabled':''}>Next rows</button>
  <button class="small ghost" data-action="page" data-axis="col" data-step="-1" ${state.col===0?'disabled':''}>Previous columns</button>
  <button class="small ghost" data-action="page" data-axis="col" data-step="1" ${lastCol+1>=dims[1]?'disabled':''}>Next columns</button>
  </div></div>
  <details class="weight-details matrix-statistics" data-disclosure="matrix-statistics"><summary>Window statistics and color scale</summary><div class="stats-grid">${[['MIN',stats.min],['MAX',stats.max],['MEAN',stats.mean],['STD',stats.std]].map(([label,val])=>`<div><div class="stat-label">${label}</div><div class="stat-number">${number(val,5)}</div></div>`).join('')}</div><p class="caption">Statistics scope: ${esc(stats.scope||'Current window')} · Colors show relative magnitude within the current window.</p></details>
  </section>${manualPanel()}</div><details class="advanced-weight-tools" data-disclosure="advanced-weight-tools"><summary>Advanced direct edits and weight analysis</summary><p class="caption">These controls apply immediately. Use Preview change above to review storage-rounded values first.</p><div class="right-stack">${editorPanel()}<section class="panel"><div class="panel-head"><h3>${icon('sliders')}Edit the visible window</h3></div><div class="panel-body"><form class="form-stack" data-form="transform"><label>Operation<select name="operation" data-editor-field="operation"><option value="scale" ${transformDraft.operation==='scale'?'selected':''}>Scale · multiply values</option><option value="add" ${transformDraft.operation==='add'?'selected':''}>Add · offset values</option><option value="zero" ${transformDraft.operation==='zero'?'selected':''}>Zero · set values to 0</option></select></label><label>Operation value<input name="value" data-editor-field="value" type="number" value="${esc(transformDraft.value)}" step="any" required></label><button type="submit" ${editable()?'':'disabled'}>Apply to ${values.length*ncols} displayed values</button></form><p class="hint">Only the current window is changed. The edit is recorded as one undoable operation.</p></div></section><div class="callout">${icon('info')}<p>Weight magnitude and color do not establish meaning or importance. Use <strong>Analyze this weight</strong> to measure effects on selected inputs.</p></div></div></details>`;
}
function editable(){return state.tensors.find(t=>t.name===state.tensor)?.editable!==false;}
function editorPanel(){const s=state.selection;if(!s)return'';const draft=editorDraft('edit');return `<section class="panel"><div class="panel-head"><h3>${icon('target')}Selected weight</h3><span class="badge ${s.value!==s.original?'accent':''}">${s.value!==s.original?'MODIFIED':'ORIGINAL'}</span></div><div class="panel-body"><div class="selection-index"><span class="muted">PARAMETER INDEX</span>W[${s.indices.join(', ')}]</div><div class="value-pair"><div><div class="label">Original</div><div class="value muted" title="${esc(s.original)}">${number(s.original,6)}</div></div><div><div class="label">Current</div><div class="value" title="${esc(s.value)}">${number(s.value,6)}</div></div></div><form class="form-stack" data-form="edit"><label>New weight value<input name="value" data-editor-field="value" type="number" step="any" value="${esc(draft.value)}" required ${editable()?'':'disabled'} aria-label="New weight value"></label><button class="primary form-action" type="submit" ${editable()?'':'disabled'}>${icon('check')}Apply edit</button></form><button class="ghost form-action" data-action="analyze-selection">${icon('flask')}Analyze this weight</button><p class="hint">${editable()?'The applied value is rounded to the storage dtype.':'This dtype is read-only.'} Source files are unchanged.</p></div></section>`;}
function analysisView(){
  const runtime=state.server.runtime||{},available=runtime.available!==false;
  const kinds=[['sensitivity','Sensitivity'],['evaluate','Evaluation'],['rank','Find candidates'],['ablate','Ablation'],['decompose','SVD'],['optimize','Constrained editing'],['predict','Generation'],['activations','Activations']];
  return `<div class="run-context"><span class="badge ${available?'accent':'warn'}">${available?'RUNTIME READY':'RUNTIME UNAVAILABLE'}</span><span>${esc(runtime.backend||'Unknown')}</span><span class="dot-separator">·</span><span>r${state.server.model.revision??0}</span><span class="dot-separator">·</span><span>${esc(runtime.model_type||'')}</span></div>${!available?`<div class="callout warning mb">${icon('info')}<p>${esc(runtime.reason||'The execution backend is unavailable for this checkpoint. Check its dependencies and model configuration, or use the offline demo.')}</p></div>`:''}
  <div class="analysis-tabs" role="group" aria-label="Analysis method">${kinds.map(([id,label])=>`<button class="${state.analysis===id?'active':''}" data-action="analysis-tab" data-kind="${id}" aria-pressed="${state.analysis===id}">${label}</button>`).join('')}</div>
  <div class="analysis-layout"><section class="panel"><div class="panel-head"><h2>${icon('flask')}Experiment settings</h2><span class="badge">${esc(state.analysis.toUpperCase())}</span></div><div class="panel-body">${analysisForm(available)}</div></section><section class="panel analysis-result"><div class="panel-head"><h2>${icon('graph')}Measured results</h2>${state.results[state.analysis]?`<span class="badge ${resultStale(state.analysis)?'warn':'accent'}">${resultStale(state.analysis)?'PREVIOUS REVISION':'MEASURED'} · r${state.resultMeta[state.analysis]?.revision??'?'}</span>`:`<span class="badge">NOT RUN</span>`}</div><div class="panel-body">${state.results[state.analysis]?resultView(state.analysis,state.results[state.analysis]):`<div class="result-placeholder">${icon('graph')}<h3>No experiment results yet.</h3><p>Review the settings and run an experiment.<br>This panel displays actual server measurements only.</p></div>`}</div></section></div>`;
}
function selectedContext(){return `<div class="section-label">SELECTED TENSOR</div><div class="tensor-title mb">${esc(state.tensor||'Select a tensor')}</div>${state.selection?`<div class="selection-index"><span class="muted">PARAMETER INDEX</span>W[${state.selection.indices.join(', ')}] <span class="muted" style="display:inline">= ${number(state.selection.value,6)}</span></div>`:''}`;}
function examplesField(key='examples',label='Evaluation data · JSON'){return `<label>${label}<textarea name="${key}" data-field="${key}" rows="8" spellcheck="false" required>${esc(state.fields[key])}</textarea></label><p class="hint">An array of prompt, target, and optional group fields. Measures mean target-token log probability.</p>`;}
function analysisForm(available){
  const kind=state.analysis,f=state.fields;let content='',tip='';
  if(kind==='sensitivity') {content=selectedContext()+`<label>Input prompt<textarea rows="2" name="prompt" data-field="prompt" required>${esc(f.prompt)}</textarea></label><label>Target text to score<input name="target" data-field="target" value="${esc(f.target)}" required></label><label>Temporary change Δw<input name="delta" type="number" step="any" data-field="delta" value="${esc(f.delta)}" required></label>`;tip='Compare the first-order prediction ∂score/∂w × Δw with the measured score after editing. Temporary values are restored automatically.';}
  if(kind==='evaluate'){content=examplesField();tip='The score is mean log probability of the specified target. It is not overall language or coding accuracy.';}
  if(kind==='rank'){content=selectedContext()+examplesField()+`<label>Candidate count<input name="topk" type="number" min="1" max="100" value="${esc(f.topk)}" data-field="topk"></label>`;tip='Find coordinates with large gradients for the selected objective. A large gradient does not establish a unique meaning.';}
  if(kind==='ablate'){content=selectedContext()+examplesField()+`<div class="form-row"><label>Ablation rows<input name="ablateRows" type="number" min="1" max="64" value="${esc(f.ablateRows)}" data-field="ablateRows"></label><label>Ablation columns<input name="ablateCols" type="number" min="1" max="64" value="${esc(f.ablateCols)}" data-field="ablateCols"></label></div>`;tip='Temporarily zero the specified region starting at the selected cell and compare scores. Edit history and source files are preserved.';}
  if(kind==='decompose'){content=selectedContext()+`<label>Singular values to display<input name="rank" type="number" min="1" max="32" value="${esc(f.rank)}" data-field="rank"></label>`;tip='This is numerical singular value decomposition (SVD). Components are not established functional units, and this is not SAE/VPD semantic analysis.';}
  if(kind==='optimize'){content=selectedContext()+examplesField('examples','Target examples · JSON')+examplesField('preserve','Preservation examples · JSON')+`<label>Edit step size<input type="number" name="step" step="any" min="0.00000001" value="${esc(f.step)}" data-field="step"></label>`;tip='Propose and measure an edit direction orthogonal to preservation-data gradients. This does not guarantee global capability preservation, and proposals are not applied automatically.';}
  if(kind==='activations'){content=`<label>Input prompt<textarea name="prompt" data-field="prompt" rows="6" required>${esc(f.prompt)}</textarea></label>`;tip='Actual module activation statistics recorded for the selected input. Activation magnitude does not establish conceptual meaning or causal importance.';}
  if(kind==='predict'){content=`<label>Input prompt<textarea name="prompt" data-field="prompt" rows="6" required>${esc(f.prompt)}</textarea></label><label>Maximum generated tokens<input name="maxTokens" data-field="maxTokens" type="number" min="1" max="128" value="${esc(f.maxTokens)}"></label>`;tip='Generate using the model with its current edits. Demo responses verify functionality and do not demonstrate general language ability.';}
  const canRun=(available||kind==='decompose')&&((kind==='evaluate'||kind==='predict'||kind==='activations')||state.tensor);
  return `<form class="form-stack" data-form="analysis">${content}<button class="primary form-action" type="submit" ${canRun?'':'disabled'}>${icon('play')}${kind==='optimize'?'Propose and measure edit':'Run experiment'}</button></form><div class="info-note">${esc(tip)}</div>`;
}
function rawDetails(result){return `<details class="json-details"><summary>View raw measurements</summary><pre>${esc(JSON.stringify(result,null,2))}</pre></details>`;}
function resultStale(kind){const m=state.resultMeta[kind];return m && (m.revision!==state.server.model.revision||m.session!==state.server.session_id);}
function resultView(kind,r){
  let html='';
  if(kind==='sensitivity'){
    const pred=Number(r.predicted_change??0),actual=Number(r.actual_change??0),scale=Math.max(Math.abs(pred),Math.abs(actual),1e-12);
    html=`<div class="score-grid"><div class="score-card"><div class="label">Gradient · ∂score / ∂w</div><div class="value">${number(r.gradient)}</div></div><div class="score-card accent"><div class="label">Observed score change</div><div class="value">${signed(r.actual_change)}</div></div><div class="score-card"><div class="label">Baseline score</div><div class="value">${number(r.baseline_score,4)}</div></div><div class="score-card"><div class="label">Score after edit</div><div class="value">${number(r.edited_score,4)}</div></div></div><div class="comparison-chart">${[['First-order prediction',pred,false],['Observed change',actual,true]].map(([label,value,real])=>`<div class="bar-row"><span>${label}</span><div class="bar-track"><div class="bar ${real?'real':''}" style="width:${Math.abs(value)/scale*48}%;left:${value>=0?50:50-Math.abs(value)/scale*48}%"></div></div><span class="bar-value">${signed(value)}</span></div>`).join('')}</div><div class="result-meta">Absolute prediction error <code>${number(r.absolute_error,7)}</code><br>Requested Δw <code>${number(r.delta,7)}</code> · Effective Δw <code>${number(r.effective_delta??r.delta,7)}</code><br>Score: ${esc(r.score_name||'target token log probability')} · Model r${r.revision??state.server.model.revision}</div><div class="callout neutral mt">${icon('info')}<p>This is a local experiment for this input and change size. Other inputs and larger changes require separate validation.</p></div>`;
  }else if(kind==='evaluate'){
    html=`<div class="score-card accent"><div class="label">${esc(r.score_name||'Mean target log probability')}</div><div class="value">${number(r.mean_score,5)}</div></div>`;
    const groups=Array.isArray(r.groups)?r.groups:Object.entries(r.groups||{}).map(([name,value])=>({group:name,...(typeof value==='object'?value:{mean_score:value})}));
    if(groups.length)html+=`<div class="table-wrap mt"><table><thead><tr><th>GROUP</th><th class="numeric">SCORE</th><th class="numeric">EXAMPLES</th></tr></thead><tbody>${groups.map(g=>`<tr><td>${esc(g.group||g.name)}</td><td class="numeric">${number(g.mean_score??g.score)}</td><td class="numeric">${count(g.count??g.examples??0)}</td></tr>`).join('')}</tbody></table></div>`;
    if(Array.isArray(r.examples))html+=`<div class="table-wrap mt"><table><thead><tr><th>INPUT / TARGET</th><th class="numeric">SCORE</th></tr></thead><tbody>${r.examples.map(e=>`<tr><td>${esc(e.prompt)}<br><span class="muted mono">→ ${esc(e.target)}</span></td><td class="numeric">${number(e.score??e.mean_score??e.log_prob)}</td></tr>`).join('')}</tbody></table></div>`;
    html+='<p class="result-meta">Compare revisions with the same data, tokenizer, and score definition. A higher mean score does not imply improvement on every example.</p>';
  }else if(kind==='rank'){
    const candidates=r.candidates||[];
    html=`<p class="caption">Objective-specific sensitivity ranking within the selected tensor. Select a candidate to test an actual intervention.</p><div class="table-wrap"><table><thead><tr><th>#</th><th>INDEX</th><th class="numeric">GRADIENT</th><th></th></tr></thead><tbody>${candidates.map((c,i)=>`<tr><td class="mono muted">${i+1}</td><td class="mono">[${esc(c.indices?.join(', '))}]</td><td class="numeric ${Number(c.gradient)>=0?'positive':'negative'}">${signed(c.gradient)}</td><td><button class="small" data-action="candidate" data-indices="${esc(JSON.stringify(c.indices))}">Select</button></td></tr>`).join('')}</tbody></table></div>`;
  }else if(kind==='ablate'){
    const score=v=>typeof v==='number'?v:v?.mean_score??v?.score;
    html=`<div class="score-grid"><div class="score-card"><div class="label">Score before ablation</div><div class="value">${number(score(r.baseline))}</div></div><div class="score-card"><div class="label">Score after ablation</div><div class="value">${number(score(r.modified))}</div></div></div><div class="score-card accent mt"><div class="label">Observed change · modified − baseline</div><div class="value">${signed(typeof r.difference==='number'?r.difference:score(r.modified)-score(r.baseline))}</div></div><p class="result-meta">Measured effects of zero ablation. Reversing an ablation direction is not guaranteed to improve a capability.</p>`;
  }else if(kind==='decompose'){
    const values=r.singular_values||r.singularValues||[],total=r.explained_variance_ratio||r.energy_ratios||r.components?.map(c=>c.energy_fraction)||[];
    html=`<div class="callout warning">${icon('info')}<p>Numerical decomposition results. The singular vectors have no verified function or semantic meaning.</p></div>${values.length?`<div class="table-wrap mt"><table><thead><tr><th>COMPONENT</th><th class="numeric">SINGULAR VALUE</th><th class="numeric">ENERGY</th></tr></thead><tbody>${values.map((v,i)=>`<tr><td class="mono">${i+1}</td><td class="numeric">${number(v)}</td><td class="numeric">${Number.isFinite(total[i])?(total[i]*100).toFixed(2)+'%':'—'}</td></tr>`).join('')}</tbody></table></div>`:''}`;
  }else if(kind==='optimize'){
    html=`<div class="callout neutral">${icon('info')}<p>This proposal has not been applied to the checkpoint. Preservation scores are measurements on this evaluation data only.</p></div>`;
    const before=r.target_before??r.before?.target??r.baseline_target,after=r.target_after??r.after?.target??r.modified_target;
    if(before!==undefined)html+=`<div class="score-grid mt"><div class="score-card"><div class="label">Target score · before</div><div class="value">${number(typeof before==='number'?before:before?.mean_score)}</div></div><div class="score-card accent"><div class="label">Target score · after</div><div class="value">${number(typeof after==='number'?after:after?.mean_score)}</div></div></div>`;
    html+=`<div class="score-grid mt"><div class="score-card"><div class="label">Preservation score change</div><div class="value">${signed(r.preserve_change)}</div></div><div class="score-card"><div class="label">Proposed weight count</div><div class="value">${count(r.proposed_parameters??r.changes?.length)}</div></div></div><p class="result-meta">Local projection and measurement of the edit direction. Applying ${count(r.changes?.length)} changes records one operation.</p>${r.experiment_id?`<button class="primary form-action" data-action="apply-proposal" ${r.applied||resultStale('optimize')?'disabled':''}>${icon('check')}${r.applied?'Proposal applied':resultStale('optimize')?'Model changed · rerun experiment':'Apply measured edit proposal'}</button>`:''}`;
  }else if(kind==='activations'){
    html=`<p class="caption">Module outputs observed for the current input. See the raw result for the sampling scope.</p><div class="table-wrap"><table><thead><tr><th>MODULE / SHAPE</th><th class="numeric">MEAN</th><th class="numeric">STD</th><th class="numeric">MIN / MAX</th></tr></thead><tbody>${(r.activations||[]).map(a=>`<tr><td class="mono">${esc(a.module)}<br><span class="faint">${esc(a.shape?.join(' × '))}</span></td><td class="numeric">${number(a.mean,4)}</td><td class="numeric">${number(a.std,4)}</td><td class="numeric">${number(a.min,3)}<br>${number(a.max,3)}</td></tr>`).join('')}</tbody></table></div>`;
  }else if(kind==='predict'){
    html=`<div class="section-label">MODEL OUTPUT</div><div class="text-result">${esc(r.text??r.generated_text??'')}</div><p class="result-meta">${esc(r.backend||state.server.runtime?.backend||'')} · Current model r${r.revision??state.server.model.revision}</p>`;
  }
  return html+rawDetails(r);
}
function historyView(){
  const {model}=state.server;
  const rows=state.history.map((entry,index)=>{
    const active=entry.active!==false;
    const changed=typeof entry.changes==='number'?entry.changes:entry.changes?.length??entry.count??1;
    return `<li class="history-row ${active?'':'inactive'}">
      <span class="history-marker">${index+1}</span><div>
        <div class="history-label">${esc(entry.label||entry.operation||'Weight edit')}</div>
        <div class="history-desc">${count(changed)} ${changed===1?'value':'values'}${entry.created_at?' · '+esc(time(entry.created_at)):''}</div>
      </div><span class="badge ${active?'accent':''}">${active?'Applied':'Undone'}</span></li>`;
  }).reverse().join('');
  return `<div class="history-layout">
    <div class="right-stack save-options">
      <section class="panel">
        <div class="panel-head"><h2>${icon('down')}Save a checkpoint</h2></div>
        <div class="panel-body">
          <p>${esc(model.name)} · ${esc(saveStatus())} · Revision ${model.revision}</p>
          <p class="caption">Save a separate copy on the server. Allow about ${bytes(model.bytes)} for the weights plus space for any model files.</p>
          <form class="form-stack" data-form="export">
            <label>Export name<input name="exportName" data-field="exportName" value="${esc(state.fields.exportName)}" maxlength="96" required
              pattern="[A-Za-z0-9][A-Za-z0-9_.\\-]*" aria-describedby="export-guide"></label>
            <div class="caption" id="export-guide">Start with a letter or number. Use letters, numbers, underscores, single dots or hyphens. Existing files are never overwritten.</div>
            <button type="submit" class="primary">${icon('down')}Export checkpoint</button>
          </form>
          ${state.exportPath?`<div class="export-path" role="status">Saved revision ${state.savedRevision}<br><code>${esc(state.exportPath)}</code>
            ${state.savedRevision!==model.revision?'<p>Export again to include newer edits.</p>':''}</div>`:''}
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h2>${icon('code')}Edit patch</h2><span class="badge">JSON</span></div>
        <div class="panel-body">
          <p class="caption">Keep only the edited values and source fingerprint. You need the same original weights to apply this file again.</p>
          <div class="export-actions">
            <button data-action="download-patch">${icon('down')}Download patch</button>
            <button data-action="import-patch">${icon('up')}Choose patch</button>
            <input class="file-input" type="file" id="patch-file" accept="application/json,.json" aria-label="Edit patch JSON file">
          </div>
          ${state.pendingPatch?`<div class="patch-review"><h3>Review import</h3>
            <p>${esc(state.pendingPatch.name)} · ${count(state.pendingPatch.patch.edits.length)} entries</p>
            <p class="caption">The server will check the source and reject conflicts before applying any edits.</p>
            <div class="export-actions"><button class="primary" data-action="apply-patch">Check and apply</button>
            <button data-action="cancel-patch">Cancel</button></div></div>`:''}
        </div>
      </section>
    </div>
    <section class="panel">
      <div class="panel-head"><h2>${icon('clock')}Edit history</h2><div class="inline-actions">${historyButtons()}</div></div>
      ${rows?`<ol class="history-list">${rows}</ol>`:`<div class="history-empty"><p>No edits in this session.</p>
        <button data-action="tab" data-tab="explorer">Inspect weights</button></div>`}
    </section>
  </div>`;
}
function suggestExportName(){
  return `edited-checkpoint-r${state.server.model?.revision??0}`;
}
function goToModelPicker(){
  const input=$('#model-select');
  input?.focus({preventScroll:true});
  input?.closest('.model-switcher')?.scrollIntoView?.({block:'start'});
}
function followRoute(){
  $('#main')?.focus({preventScroll:true});
  if(window.scrollY)window.scrollTo(0,0);
}
function handleNavigationKeys(event){
  if(!state.menu||event.key!=='Tab')return;
  const links=Array.from($('.sidebar').querySelectorAll('a,button:enabled,summary,input'))
    .filter(node=>node.getClientRects().length>0);
  const first=links[0],last=links.at(-1);
  if(!first)return;
  if(!$('.sidebar').contains(document.activeElement)||(event.shiftKey?document.activeElement===first:document.activeElement===last)){
    event.preventDefault();(event.shiftKey?last:first).focus();
  }
}
document.addEventListener('keydown',handleNavigationKeys);


const experimentKindLabels = {
  atlas:'Weight atlas',influence:'Influence map',
  sensitivity: 'Weight sensitivity', evaluate: 'Dataset evaluation', rank: 'Sensitivity candidate search',
  ablate: 'Ablation experiment', decompose: 'Singular value decomposition', predict: 'Text generation',
  optimize: 'Constrained edit proposal', activations: 'Module activation observation',
  runtime_check: 'Execution check', benchmark: 'Generation evaluation', evaluation_suite: 'Task suite evaluation',
  multiple_choice: 'Multiple-choice evaluation', campaign: 'Cumulative editing', replication: 'Replication study',
  guarded_optimize: 'Guided edit proposal', activation_patch: 'Activation patching', profile: 'Contrastive profile',
  sae_train: 'Sparse autoencoder training', sae_import: 'External sparse autoencoder import',
  sae_evaluate: 'Sparse autoencoder evaluation', semantic_validate: 'Semantic hypothesis',
  framework_alignment: 'Framework alignment', directional: 'Directional sensitivity', certificate: 'Linear circuit bounds',
  apply_proposal: 'Applied edit proposal'
};
const journalFilters = {query:'', scope:'all', kind:''};
const journalDateFormat = new Intl.DateTimeFormat('en-US', {dateStyle:'medium', timeStyle:'short'});
const journalPageSize = 40;
const journalPreviewLimit = 80000;
let journalShown = journalPageSize;
let journalEntries = [];
const loadingJournalRecords = new WeakSet();

function experimentTitle(kind) {
  return Object.hasOwn(experimentKindLabels,kind)?experimentKindLabels[kind]:String(kind||'Experiment').replaceAll('_',' ');
}

function matchingExperiments() {
  const terms = journalFilters.query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  return journalEntries.filter(entry => {
    const current = Boolean(entry.record.session_id && entry.record.session_id === state.server?.session_id);
    return (journalFilters.scope === 'all' || current === (journalFilters.scope === 'current'))
      && (!journalFilters.kind || entry.record.kind === journalFilters.kind)
      && terms.every(term => entry.searchText.includes(term));
  });
}

function experimentCard({record,index,title,revision}) {
  const {id,kind,created_at:created,checkpoint,session_id:session,app_version:version,weight_snapshot_sha256:snapshot} = record;
  const currentSession = Boolean(session && session === state.server?.session_id);
  const stamped = Number.isFinite(Date.parse(created))?journalDateFormat.format(Date.parse(created)):'Date unavailable';
  const metricLabels = [['mean_score','Mean score'],['actual_change','Observed change'],['absolute_error','Prediction error']];
  const metrics = metricLabels.filter(([key]) => typeof record.result?.[key] === 'number');
  const key = String(id || `${kind}-${index}`);
  const cardKey = `experiment-${key}`;
  const rawKey = `experiment-json-${key}`;
  return `<details class="experiment-card" data-disclosure="${esc(cardKey)}" ${state.disclosures?.[cardKey]?'open':''}>
    <summary><span class="history-marker">${icon('flask')}</span><div>
      <div class="experiment-title">${esc(title)}</div>
      <div class="experiment-time"><time datetime="${esc(created)}" title="${esc(created)}">${esc(stamped)}</time> · ${esc(checkpoint || 'Checkpoint unavailable')}</div>
    </div><span class="badge neutral" aria-label="${esc(revision === '—'?'Revision unavailable':`Revision ${revision}`)}">${revision === '—'?'—':`r${esc(revision)}`}</span></summary>
    <div class="experiment-body">
      <dl class="experiment-meta">
        <dt>Checkpoint</dt><dd>${esc(checkpoint||'Unavailable')}</dd>
        <dt>Revision</dt><dd>${esc(revision)}</dd>
        <dt>Session</dt><dd>${session?`<span>${currentSession?'Current session':'Another session'}</span> <code>${esc(session)}</code>`:'Unavailable'}</dd>
        <dt>Record ID</dt><dd><code>${esc(id||'Unavailable')}</code></dd>
        ${version?`<dt>App version</dt><dd>${esc(version)}</dd>`:''}
        ${snapshot?`<dt>Weight snapshot SHA-256</dt><dd><code>${esc(snapshot)}</code></dd>`:''}
      </dl>
      ${metrics.length?`<div class="result-metrics">${metrics.map(([name,label]) => `<div class="inline-metric">${label}<strong>${number(record.result[name])}</strong></div>`).join('')}</div>`:''}
      <div class="experiment-actions">
        <a class="button small" data-journal-download href="/api/experiments/${esc(id)}?download=true" download>${icon('down')}Download full record</a>
        ${/^[a-f0-9]{64}$/.test(snapshot||'')?`<button type="button" class="small" data-action="download-snapshot" data-snapshot="${esc(snapshot)}">${icon('down')}Download weight patch</button>`:''}
      </div>
      <details class="experiment-record json-details" data-disclosure="${esc(rawKey)}" data-journal-record="${esc(id)}" ${state.disclosures?.[rawKey]?'open':''}>
        <summary>View record JSON</summary><div data-journal-json></div>
      </details>
    </div>
  </details>`;
}

function journalStatus(matches) {
  return matches.length
    ? `Showing ${count(Math.min(journalShown,matches.length))} of ${count(matches.length)} matching records`
    : 'No matching records';
}

function refreshJournal(more=false) {
  const list = $('#journal-list');
  if (!list) return;
  const matches = matchingExperiments();
  if (more) {
    const start = journalShown;
    journalShown += journalPageSize;
    list.insertAdjacentHTML('beforeend', matches.slice(start,journalShown).map(experimentCard).join(''));
    list.children[start]?.querySelector('summary')?.focus();
  } else {
    list.querySelectorAll('details[data-disclosure]').forEach(node => {state.disclosures[node.dataset.disclosure]=node.open;});
    journalShown = journalPageSize;
    list.innerHTML = matches.slice(0,journalShown).map(experimentCard).join('');
  }
  $('#journal-status').textContent = journalStatus(matches);
  $('#journal-empty').hidden = matches.length > 0;
  $('#journal-more').hidden = journalShown >= matches.length;
}

function experimentsView() {
  if (!state.experiments.length) return `<section class="panel"><div class="result-placeholder">${icon('flask')}<h3>No recorded experiments yet.</h3><p>Run an experiment to save its inputs, model revision and results here.</p><button class="primary mt" data-action="tab" data-tab="${state.server.model?'compare':'start'}">${state.server.model?'Compare effects':'Open a model'} ${icon('arrow')}</button></div></section>`;
  journalEntries = state.experiments.slice()
    .sort((a,b) => String(b.created_at).localeCompare(String(a.created_at)))
    .map((record,index) => {
      const title = experimentTitle(record.kind);
      const revision = record.model_revision ?? record.result?.revision ?? '—';
      const relation = record.session_id && record.session_id === state.server?.session_id ? 'current session' : 'another session';
      const searchText = [title,record.kind,record.checkpoint,record.id,record.session_id,record.created_at,
        record.app_version,record.weight_snapshot_sha256,`r${revision}`,`revision ${revision}`,relation].join(' ').toLocaleLowerCase();
      return {record,index,title,revision,searchText};
    });
  const kinds = [...new Set(journalEntries.map(({record}) => record.kind).filter(kind => typeof kind === 'string'))]
    .sort((a,b) => experimentTitle(a).localeCompare(experimentTitle(b)));
  if (!kinds.includes(journalFilters.kind)) journalFilters.kind = '';
  const matches = matchingExperiments();
  return `<section class="panel journal-filters" aria-label="Filter saved results">
    <label>Search records<input id="journal-search" type="search" value="${esc(journalFilters.query)}" placeholder="Checkpoint, experiment, record ID or revision" autocomplete="off"></label>
    <label>Session<select id="journal-scope"><option value="all">All sessions</option><option value="current" ${journalFilters.scope==='current'?'selected':''}>Current session</option><option value="other" ${journalFilters.scope==='other'?'selected':''}>Other sessions</option></select></label>
    <label>Experiment type<select id="journal-kind"><option value="">All types</option>${kinds.map(kind => `<option value="${esc(kind)}" ${kind===journalFilters.kind?'selected':''}>${esc(experimentTitle(kind))}</option>`).join('')}</select></label>
    <p class="journal-status" id="journal-status" role="status">${journalStatus(matches)}</p>
  </section>
  <div id="journal-list">${matches.slice(0,journalShown).map(experimentCard).join('')}</div>
  <div class="panel result-placeholder journal-empty" id="journal-empty" ${matches.length?'hidden':''}><h3>No matching records</h3><p>Clear the search and filters to see more saved results.</p><button type="button" class="small" id="journal-clear">Clear filters</button></div>
  <button type="button" id="journal-more" ${matches.length<=journalShown?'hidden':''}>Show more records</button>`;
}

document.addEventListener('input', event => {
  if (event.target.id !== 'journal-search') return;
  journalFilters.query = event.target.value;
  refreshJournal();
});

document.addEventListener('change', event => {
  const {id,value} = event.target;
  if (id === 'journal-scope') journalFilters.scope = value;
  else if (id === 'journal-kind') journalFilters.kind = value;
  else return;
  refreshJournal();
});

document.addEventListener('click', event => {
  const button = event.target.closest?.('button');
  if (button?.id === 'journal-clear') {
    Object.assign(journalFilters,{query:'',scope:'all',kind:''});
    $('#journal-search').value = '';
    $('#journal-scope').value = 'all';
    $('#journal-kind').value = '';
    refreshJournal();
    $('#journal-search').focus();
  } else if (button?.id === 'journal-more') {
    refreshJournal(true);
  } else if (button?.hasAttribute('data-journal-retry')) {
    const details = button.closest('[data-journal-record]');
    if (details) void showJournalRecord(details);
  }
});

async function showJournalRecord(details) {
  const content = details.querySelector('[data-journal-json]');
  const id = details.dataset.journalRecord;
  if (!/^[a-f0-9]{32}$/.test(id) || loadingJournalRecords.has(details)) return;
  loadingJournalRecords.add(details);
  content.innerHTML = '<p class="caption" role="status">Loading record…</p>';
  try {
    const record = await api(`/experiments/${id}`);
    if (!details.isConnected || !details.open) return;
    const json = JSON.stringify(record,null,2);
    content.replaceChildren();
    if (json.length > journalPreviewLimit) {
      const note = document.createElement('p');
      note.className = 'caption';
      note.textContent = 'This preview shows the beginning of a large report. Download the full record for all data.';
      content.append(note);
    }
    const pre = document.createElement('pre');
    pre.className = 'json-block';
    pre.textContent = json.slice(0,journalPreviewLimit);
    content.append(pre);
  } catch (error) {
    if (!details.isConnected || !details.open) return;
    content.innerHTML = `<p class="caption" role="alert">Could not load this record. ${esc(error.message)}</p>
      <button class="small" type="button" data-journal-retry>Try again</button>`;
  } finally {
    loadingJournalRecords.delete(details);
  }
}

document.addEventListener('toggle', event => {
  const details = event.target;
  if (details.dataset?.journalRecord === undefined) return;
  const content = details.querySelector('[data-journal-json]');
  if (!details.open) content.replaceChildren();
  else if (details.isConnected && !content.childElementCount) void showJournalRecord(details);
},true);
async function prepareEditTensor(){
  const limit=compatibilityReport()?.resources?.limits?.gradient_tensor_elements;
  if(state.expertCatalog?.status==='supported'&&state.expertCatalog.session_id===state.server?.session_id) {
    const eligibility=window.NWLWorkflow.gradientEligibility(state.tensors.find(t=>t.name===state.tensor),limit);
    state.tensorChoiceNote=eligibility.eligible?`Keeping ${currentTargetLabel()}.`:`Keeping ${currentTargetLabel()}. ${eligibility.reason} Choose another tensor explicitly if you want a different target.`;
    return;
  }
  const choice=window.NWLWorkflow.chooseGradientTensor(state.tensors,state.tensor,limit);
  state.tensorChoiceNote='';
  if(choice&&choice.name!==state.tensor){await loadView(true,{tensor:choice.name});state.tensorChoiceNote=`Selected ${choice.name} because it fits the ${count(limit)}-value gradient limit. This is a resource choice, not a claim about the tensor's meaning or usefulness.`;}
}
async function setTab(tab){
  if(!state.server.model&&!['start','library','convert','experiments'].includes(tab)){state.tab='start';state.menu=false;render();followRoute();return;}
  state.tab=tab;state.menu=false;
  if(tab!=='history')state.pendingPatch=null;
  if(tab==='history')state.history=(await api('/history')).history||[];
  if(tab==='experiments')state.experiments=(await api('/experiments?view=summary')).experiments||[];
  if(tab==='influence')await influence.resume();
  if(tab==='compare')research.selectCompare();
  if(tab==='edit'){research.select('guarded_optimize');await prepareEditTensor();}
  if(['research','compare','edit','start'].includes(tab))await research.load();
  render();followRoute();
}
function parseExamples(key){let parsed;try{parsed=JSON.parse(state.fields[key]);}catch{throw new Error('Evaluation data is not valid JSON.');}if(!Array.isArray(parsed)||!parsed.length)throw new Error('Provide at least one evaluation example.');for(const e of parsed){if(typeof e.prompt!=='string'||typeof e.target!=='string'||!e.target.length)throw new Error('Every example requires a string prompt and a nonempty string target.');}return parsed;}
async function runAnalysis(){
  const kind=state.analysis,f=state.fields;let payload;
  if(kind==='sensitivity'){if(!state.selection)throw new Error('Select a weight first.');payload={prompt:f.prompt,target:f.target,tensor:state.tensor,indices:state.selection.indices,delta:Number(f.delta)};}
  else if(kind==='evaluate')payload={examples:parseExamples('examples')};
  else if(kind==='rank')payload={examples:parseExamples('examples'),tensor:state.tensor,top_k:Number(f.topk)};
  else if(kind==='ablate')payload={examples:parseExamples('examples'),tensor:state.tensor,row:state.selection?.row??0,col:state.selection?.col??0,rows:Number(f.ablateRows),cols:Number(f.ablateCols)};
  else if(kind==='decompose')payload={tensor:state.tensor,rank:Number(f.rank)};
  else if(kind==='optimize')payload={target_examples:parseExamples('examples'),preserve_examples:parseExamples('preserve'),tensor:state.tensor,step_size:Number(f.step),max_parameters:4096};
  else if(kind==='activations')payload={prompt:f.prompt};
  else if(kind==='predict')payload={prompt:f.prompt,max_new_tokens:Number(f.maxTokens)};
  state.results[kind]=await api('/'+kind,payload);state.resultMeta[kind]={revision:state.server.model.revision,session:state.server.session_id};render();toast('Measurement complete. Review the results and experiment history.');
}
async function download(path,filename){const result=await api(path);const blob=new Blob([JSON.stringify(result,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
document.addEventListener('input',event=>{
  research.input(event);
  rememberEditorInput(event.target);
  if(event.target.dataset.manualField){manualEditDraft()[event.target.dataset.manualField]=event.target.value;clearManualPreview();updateManualPreview();}
  const el=event.target;if(el.id==='tensor-search'||el.dataset.tensorQuery){state.query=el.value;render();return;}
  if(el.dataset.field)state.fields[el.dataset.field]=el.value;
  if(el.dataset.field==='relativePath'){state.pathPreview=null;state.pathError='';const preview=$('#relative-path-preview');if(preview)preview.innerHTML='';}
});
document.addEventListener('click',event=>{
  const button=event.target.closest('[data-action]');if(!button){if(state.menu&&(event.target.classList?.contains('shell')||event.target.closest('.workspace'))){state.menu=false;render();}return;}event.preventDefault();const act=button.dataset.action;
  if(act.startsWith('research-')){research.handleAction(button);return;}
  if(act==='studio-coordinate' && state.selection){
    action('Opening weight studio…',()=>openStudio({tensor:state.tensor,indices:state.selection.indices}));return;
  }
  if(act==='atlas-coordinate'){action('Looking up weight…',async()=>{await atlas.pick();await setTab('atlas');});return;}
  if(act==='inspect-impact'){action('Opening influence map…',async()=>{influence.pick();await setTab('influence');});return;}
  if(act==='menu'){
    state.menu=!state.menu;render();
    $(state.menu?'.sidebar-close':'.menu-toggle')?.focus();return;
  }
  if(act==='theme'){
    const next=document.documentElement.dataset.theme==='light'?'dark':'light';
    setTheme(next);
    try{localStorage.setItem('nwl-theme',next);}catch{ /* Storage is optional. */ }
    return;
  }
  if(act==='jump-to-adjust'){
    const heading=$('#adjust-weights');
    heading?.focus({preventScroll:true});heading?.scrollIntoView?.({block:'start'});return;
  }
  if(act==='readiness'){
    const details=$('.start-model-details');details.open=true;
    const next=$('[data-action="research-check-runtime"]',details)||$('summary',details);
    next.focus({preventScroll:true});details.scrollIntoView?.({block:'nearest'});return;
  }
  if(act==='reload-workspace'){window.location.reload();return;}
  if(act==='cancel-patch'){state.pendingPatch=null;render();$('[data-action="import-patch"]')?.focus();return;}
  if(act==='home'){state.pendingPatch=null;state.tab='start';state.menu=false;render();followRoute();return;}
  if(act==='dismiss-error'){state.lastError='';render();return;}
  if(act==='focus-model'){$('#model-select')?.focus();return;}
  if(act==='cell'){navigateToWeight(state.row+Number(button.dataset.row),state.col+Number(button.dataset.col));return;}
  if(act==='display'){state.numeric=button.dataset.mode==='numeric';render();return;}
  if(act==='manual-scope'){manualEditDraft().scope=button.dataset.scope;clearManualPreview();render();return;}
  if(act==='manual-percent'){manualEditDraft().percent=button.dataset.percent;clearManualPreview();render();return;}
  if(act==='clear-weight-preview'){clearManualPreview();updateManualPreview();return;}
  if(act==='analysis-tab'){state.analysis=button.dataset.kind;render();return;}
  if(act==='import-patch'){$('#patch-file')?.click();return;}
  action(act==='demo'?'Preparing the offline demo…':act==='tensor'?'Reading the weight window…':'Processing…',async()=>{
    if(act==='demo'){
      const previous=state.server.session_id;
      await openModel('',true);
      if(state.server.session_id!==previous && state.server.runtime?.demo){
        await setTab('studio');
        await studio.startExample();
      }
    }
    else if(act==='tab'){
      if(button.dataset.source==='hub')library.chooseHub();
      await setTab(button.dataset.tab);
    }
    else if(act==='change-model'){
      if(state.tab!=='start')await setTab('start');
      goToModelPicker();
    }
    else if(act==='apply-patch'&&state.pendingPatch){
      const {patch,expected}=state.pendingPatch;
      const result=await api('/patch',{patch,...expected});
      state.pendingPatch=null;
      await refreshAfterEdit();
      toast(`Verified patch. ${count(result.changes)} values changed.`);
    }
    else if(act==='analyze-selection'){state.analysis='sensitivity';await setTab('analysis');}
    else if(act==='tensor'){await loadView(true,{tensor:button.dataset.name});state.results={};state.resultMeta={};if(!['analysis','edit'].includes(state.tab))state.tab='explorer';state.menu=false;render();}
    else if(act==='refresh-experts'){await loadExperts();render();}
    else if(act==='weight-apply'){
      const preview=state.manualPreview;
      if(!preview||preview.signature!==manualSignature()||preview.result.session_id!==state.server.session_id||preview.result.revision!==state.server.model.revision)throw new Error('The target or settings changed. Preview the weight change again.');
      let result;
      try{result=await api('/weight-apply',{...preview.result.request,preview_id:preview.result.preview_id});}
      catch(error){await recoverManualState();throw error;}
      const applied={session:preview.result.session_id,revision:result.revision,changes:result.changes,target:preview.target};
      if(result.state_refresh_required)showManualRefreshWarning(applied,result.warning||'The change succeeded, but model state could not be refreshed. Reopen the checkpoint before another change.',true);
      else await refreshManualApplied(applied);
    }
    else if(act==='refresh-manual-applied'&&state.manualApplied)await refreshManualApplied(state.manualApplied);
    else if(act==='apply-proposal'){const result=state.results.optimize;if(!result?.experiment_id)throw new Error('Run an edit proposal first.');const outcome=await api('/proposals/apply',{experiment_id:result.experiment_id});result.applied=true;state.server.model=outcome.model;toast(outcome.journal_warning?'The edit was applied, but experiment journal persistence could not be confirmed. Export the patch to keep a copy.':'Applied the measured edit proposal. You can undo this operation.',Boolean(outcome.journal_warning));try{await refreshAfterEdit();}catch(error){render();throw new Error('The edit was applied, but the display could not be refreshed. Reconnect. '+error.message);}}
    else if(act==='undo'||act==='redo'){
      const context={session_id:button.dataset.sessionId??state.server.session_id,revision:Number(button.dataset.revision??state.server.model.revision)};
      try{await api('/'+act,context);}catch(error){await recoverManualState();throw error;}
      await refreshAfterEdit();toast(act==='undo'?'Undid the latest edit.':'Reapplied the edit.');
    }
    else if(act==='page'){const axis=button.dataset.axis;await loadView(false,{[axis]:Math.max(0,state[axis]+Number(button.dataset.step)*(axis==='row'?state.rows:state.cols))});render();}
    else if(act==='refresh-models'){await loadModels();render();toast(`${state.models.length} checkpoints found.`);}
    else if(act==='refresh-compatibility'){state.compatibility=await api('/compatibility');render();}
    else if(act==='check-model'||act==='check-model-path'){const manual=act==='check-model-path',path=manual?state.fields.relativePath:state.modelPath;if(!path)throw new Error('Select a checkpoint or enter its relative path first.');if(manual){state.pathPreview=null;state.pathError='';}else{state.modelPreview=null;state.modelCheckError='';}try{const result=(await api('/models/check',{path})).compatibility;if((manual?state.fields.relativePath:state.modelPath)===path){if(manual)state.pathPreview=result;else state.modelPreview=result;}}catch(error){if((manual?state.fields.relativePath:state.modelPath)===path){if(manual)state.pathError=error.message;else state.modelCheckError=error.message;}}render();}
    else if(act==='open-selected'){const path=$('#model-select')?.value;if(!path)throw new Error('Select a checkpoint to open.');await openModel(path);}
    else if(act==='download-snapshot'){const id=button.dataset.snapshot;if(!/^[a-f0-9]{64}$/.test(id))throw new Error('Invalid snapshot identifier.');await download('/snapshots/'+id,`weight-state-${id.slice(0,12)}.json`);}
    else if(act==='download-patch')await download('/patch?'+new URLSearchParams(workspaceContext()),`neural-weight-lab-r${state.server.model.revision}.patch.json`);
    else if(act==='download-experiments')await download('/experiments/export','neural-weight-lab-experiments.json');
    else if(act==='refresh-experiments'){state.experiments=(await api('/experiments?view=summary')).experiments||[];render();}
    else if(act==='candidate'){
      const indices=JSON.parse(button.dataset.indices);const shape=state.view.shape;let row=0;for(let i=0;i<indices.length-1;i++)row=row*shape[i]+indices[i];const col=indices.at(-1)??0;
      await loadView(false,{row:Math.floor(row/state.rows)*state.rows,col:Math.floor(col/state.cols)*state.cols});selectCell(row-state.row,col-state.col,false);state.analysis='sensitivity';render();toast(`W[${indices.join(', ')}] selected.`);
    }
  });
});
document.addEventListener('submit',event=>{
  const researchForm=event.target.closest('[data-research-form]');if(researchForm){event.preventDefault();research.submit(researchForm.dataset.researchForm);return;}
  const form=event.target.closest('[data-form]');if(!form)return;event.preventDefault();const data=new FormData(form),kind=form.dataset.form;
  action(kind==='analysis'?'Running the model and measuring effects…':kind==='export'?'Saving edits to a new checkpoint…':'Processing…',async()=>{
    if(kind==='open')await openModel(String(data.get('path')));
    if(kind==='open-path')await openModel(String(data.get('relative_path')));
    if(kind==='window'){await loadView(false,{row:Number(data.get('row')),col:Number(data.get('col'))});delete state.drafts.window;render();}
    if(kind==='weight-preview'){
      const draft=manualEditDraft();
      if(draft.scope==='cell')draft.cellValue=String(data.get('cellValue'));else draft.percent=String(data.get('percent'));
      const request=manualRequest(),signature=manualSignature(),target=currentTargetLabel();
      clearManualPreview();updateManualPreview();
      let result;
      try{result=await api('/weight-preview',request);}
      catch(error){await recoverManualState();throw error;}
      if(signature===manualSignature()&&result.session_id===state.server.session_id&&result.revision===state.server.model.revision){state.manualPreview={signature,result,target};render();$('#weight-preview-heading')?.focus({preventScroll:true});$('.weight-preview')?.scrollIntoView?.({block:'nearest',inline:'nearest'});}
    }
    if(kind==='edit'){if(!state.selection)throw new Error('Select a weight.');const value=Number(data.get('value'));if(!Number.isFinite(value))throw new Error('Enter a finite number.');await api('/edit',{tensor:state.tensor,indices:state.selection.indices,value,...workspaceContext()});await refreshAfterEdit();toast('Updated the selected weight. Source files are preserved.');}
    if(kind==='transform'){await api('/transform',{tensor:state.tensor,operation:data.get('operation'),value:Number(data.get('value')),row:state.row,col:state.col,rows:state.view.values.length,cols:state.view.values[0]?.length||0,...workspaceContext()});await refreshAfterEdit();toast('Applied the operation to the current window.');}
    if(kind==='analysis')await runAnalysis();
    if(kind==='export'){
      const name=String(data.get('exportName')??state.fields.exportName);
      if(!/^[a-z0-9][a-z0-9_.-]{0,95}$/i.test(name)||name.includes('..'))
        throw new Error('Choose an export name of up to 96 characters without consecutive dots.');
      const expected=workspaceContext();
      const result=await api('/export',{name,...expected});
      state.exportPath=result.path||result.destination||JSON.stringify(result);
      state.savedRevision=expected.revision;state.savedSession=expected.session_id;
      render();toast('Saved the new checkpoint.');
    }
  });
});
document.addEventListener('change',event=>{
  research.change(event);
  rememberEditorInput(event.target);
  if(event.target.dataset.manualField){manualEditDraft()[event.target.dataset.manualField]=event.target.value;clearManualPreview();updateManualPreview();return;}
  if(event.target.dataset.expertLevel){
    const level=event.target.dataset.expertLevel,value=event.target.value,context=expertContext();
    event.target.value=String((level==='layer'?context?.layer.index:level==='expert'?context?.expert.id:context?.component.id)??'');
    action('Reading the selected expert component…',async()=>{
      clearManualPreview();
      const catalog=level==='layer'?await api('/experts?'+new URLSearchParams({layer:value})):null;
      if(catalog&&(catalog.session_id!==state.server.session_id||catalog.status!=='supported'))throw new Error(catalog.message||'The model session changed. Reopen the checkpoint before selecting experts.');
      const layer=level==='layer'?catalog.layers.find(item=>String(item.index)===value):context?.layer;
      const expert=level==='expert'?layer?.experts.find(item=>item.id===value):layer?.experts.find(item=>item.id===context?.expert.id)||layer?.experts[0];
      const component=level==='component'?expert?.components.find(item=>item.id===value):preferredComponent(expert,context?.component.id||'down');
      if(!component)throw new Error('Choose an available expert component.');
      await loadView(true,{tensor:component.tensor});
      if(catalog)acceptExpertCatalog(catalog);
      state.results={};state.resultMeta={};render();
    });return;
  }
  if(event.target.hasAttribute('data-tensor-picker')){const tensor=event.target.value;event.target.value=state.tensor||'';action('Reading the selected component…',async()=>{clearManualPreview();await loadView(true,{tensor});state.results={};state.resultMeta={};render();});return;}
  if(event.target.hasAttribute('data-edit-tensor')){const name=event.target.value;event.target.value=state.tensor||'';action('Reading the selected tensor…',async()=>{await loadView(true,{tensor:name});render();});return;}
  if(event.target.id==='model-select'){state.modelPath=event.target.value;state.modelPreview=null;state.modelCheckError='';render();$('#model-select')?.focus();return;}
  if(event.target.id!=='patch-file')return;const file=event.target.files?.[0];if(!file)return;
  const expected=workspaceContext();
  event.target.value='';
  action('Reading the patch…',async()=>{
    state.pendingPatch=null;
    if(file.size>10*1024*1024)throw new Error('Choose a patch file of 10 MiB or less.');
    let patch;
    try{patch=JSON.parse(await file.text());}catch{throw new Error('Invalid patch JSON file.');}
    if(!Array.isArray(patch?.edits))throw new Error('Choose a weight patch with an edits array.');
    if(new Blob([JSON.stringify({patch,...expected})]).size>8*1024*1024)
      throw new Error('The patch exceeds the 8 MiB server request limit. Use a smaller patch.');
    state.pendingPatch={patch,expected,name:file.name};render();
    $('[data-action="apply-patch"]')?.focus();
  });
});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&state.menu){state.menu=false;render();$('.menu-toggle')?.focus();return;}handleWeightKeys(event);});
window.matchMedia?.('(max-width: 700px)')?.addEventListener?.('change',event=>{
  if(state.menu&&!event.matches){state.menu=false;render();}
});
let bootTimer=null, bootPending=false;
async function boot(){
  if(bootPending)return;
  bootPending=true;clearTimeout(bootTimer);
  try{
    await loadState();await loadModels();
    if(['#library','#library-ko','#library-en','#convert'].includes(window.location.hash))state.tab=window.location.hash.slice(1).split('-')[0];
    if(state.server.model && ['#studio','#studio-ko','#studio-ko-example'].includes(window.location.hash))state.tab='studio';
    if(state.server.model && ['#atlas','#atlas-exact'].includes(window.location.hash))state.tab='atlas';
    if(state.server.exact_running){
      state.tab='atlas';
      atlas.resumeExact();
      render();
      bootTimer=setTimeout(boot,3000);
      return;
    }
    if(state.server.model){state.fields.exportName=suggestExportName();research.configureModel();await loadTensors();await loadExperts();state.tensor=initialTensor();await loadView(true);}
    render();
    if(state.tab==='studio' && window.location.hash==='#studio-ko-example') await studio.startExample();
  }catch(error){
    if(error.status===409){
      try{
        state.server=await api('/session');
        const response=await api('/jobs');
        const active=response.jobs.filter(job=>['queued','running'].includes(job.status));
        $('#app').innerHTML=`<div class="error-screen"><div class="page-kicker">RESEARCH IN PROGRESS</div><h1>An experiment is running on the model.</h1><p>The workspace will open automatically when the job finishes. You can also cancel the running job.</p>${active.map(job=>`<p>${esc(job.kind)} · ${job.status==='running'?'Running':'Queued'} <button data-boot-cancel="${esc(job.id)}" ${job.cancel_requested?'disabled':''}>${job.cancel_requested?'Cancellation requested':'Cancel job'}</button></p>`).join('')}<button class="primary" id="retry-boot">Check again</button></div>`;
        $('#retry-boot').onclick=boot;
        document.querySelectorAll('[data-boot-cancel]').forEach(button=>{button.onclick=async()=>{
          button.disabled=true;
          try{await api('/jobs/'+button.dataset.bootCancel+'/cancel',{});toast('Cancellation requested. It takes effect after the current computation reaches a safe stopping point.');}
          catch(cancelError){toast(cancelError.message,true);button.disabled=false;}
          await boot();
        };});
        bootTimer=setTimeout(boot,1000);
        return;
      }catch(sessionError){error=sessionError;}
    }
    $('#app').innerHTML=`<div class="error-screen"><div class="page-kicker">CONNECTION REQUIRED</div><h1>Could not connect to the local server.</h1><p>${esc(error.message)}</p><p>Check that the Neural Weight Lab server is running, then reconnect.</p><button class="primary" id="retry-boot">Reconnect</button></div>`;
    $('#retry-boot').onclick=boot;
  }finally{bootPending=false;}
}
boot();
