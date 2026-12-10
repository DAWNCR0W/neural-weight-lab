const $ = (selector, root = document) => root.querySelector(selector);
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const icons = {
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
let tensorChoiceCache=null;
const research = window.NWLResearch({api,state,esc,number,toast,render,refreshAfterEdit,refreshState:loadState,prepareTensor:prepareEditTensor,runAction:action,tensorChoices,tensorSearchControl,tensorChoiceSummary});
function toast(message, error = false) {
  const node = document.createElement('div'); node.className = 'toast' + (error ? ' error' : '');
  node.textContent = message;
  const close = document.createElement('button'); close.className='close-toast';close.setAttribute('aria-label','Dismiss notification');close.textContent='×';close.onclick=()=>node.remove();node.append(close);
  $('#toast-region').append(node);setTimeout(()=>node.remove(), error?15000:7500);
}
async function api(path, data) {
  const options = {headers:{'Accept':'application/json'}};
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
  state.lastError='';
  try {await fn();}catch(error){state.lastError=error.message;render();toast(error.message,true);}finally{state.busy=false;$('#busy-overlay').hidden=true;document.body.removeAttribute('aria-busy');}
}
async function loadState() {state.server=await api('/state');state.compatibility=state.server.compatibility||state.server.runtime?.compatibility||null;}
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
async function recoverManualState(){
  clearManualPreview();
  let current;try{current=await api('/state');}catch{return;}
  const changedSession=current.session_id!==state.server?.session_id;
  if(!changedSession&&current.model?.revision===state.server?.model?.revision)return;
  state.server=current;state.compatibility=current.compatibility||current.runtime?.compatibility||null;
  state.drafts={};state.manualDraft=null;state.manualApplied=null;
  try {
    if(changedSession){
      state.view=null;state.selection=null;state.tensor=null;state.expertCatalog=null;state.expertByTensor=new Map();state.results={};state.resultMeta={};state.history=[];state.savedRevision=null;state.savedSession=null;
      research.reset();
      if(!current.model)return;
      await loadTensors();await loadExperts();state.tensor=initialTensor();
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
  state.server=await api(demo?'/demo':'/open',demo?{}:{path});
  state.compatibility=state.server.compatibility||state.server.runtime?.compatibility||null;
  state.query='';state.modelPath=demo?'tiny-demo':path;state.modelPreview=null;state.modelCheckError='';state.pathPreview=null;state.pathError='';state.lastError='';state.savedRevision=null;state.savedSession=null;
  research.reset();
  state.results={};state.resultMeta={};state.drafts={};state.exportPath='';state.history=[];state.experiments=[];state.selection=null;state.view=null;
  state.expertCatalog=null;state.expertByTensor=new Map();state.expertError='';state.manualDraft=null;state.manualPreview=null;state.manualApplied=null;
  await loadTensors();await loadExperts();await loadModels();state.tensor=initialTensor();
  await loadView(true);if(!state.models.some(model=>model.path===state.modelPath))state.modelPath='';state.tab='start';state.menu=false;render();toast(demo?'Opened the executable demo checkpoint.':'Opened the checkpoint. Source files remain read-only.');
}
async function refreshAfterEdit() {
  state.drafts={};state.manualDraft=null;state.manualPreview=null;state.manualApplied=null;
  try{await loadState();await loadView();}
  catch(error){state.view=null;state.selection=null;throw new Error('The model action completed, but current values could not be refreshed. Select a tensor to reload its values. '+error.message);}
  const h=await api('/history');state.history=h.history||[];render();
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
  if(!report)return `<div class="readiness-card"><div><h3>Check model readiness</h3><p>Inspect the local configuration, then verify execution before running experiments.</p></div>${preview?'':`<button class="small" data-action="refresh-compatibility">Check requirements</button>`}</div>`;
  const blocked=report.status==='inspection_only', loaded=report.status==='loaded', checked=report.execution_check?.status==='passed'&&report.execution_check.checked_revision===state.server?.model?.revision;
  const title=blocked?'Weight inspection available':checked?'Execution checked':loaded?'Model loaded':'Ready for an execution check';
  const blockers=report.blockers||[], warnings=report.warnings||[];
  const operations=report.operations||{};
  const available=key=>typeof operations[key]==='object'?operations[key].available:operations[key];
  const capabilities=[['inspect','Inspect'],['edit','Edit'],['export','Export'],['inference','Run model'],['research','Run experiments']];
  return `<section class="readiness-card ${blocked?'limited':''}" aria-label="Model readiness"><div class="readiness-heading"><div><span class="eyebrow">${preview?'Selected checkpoint':'Current checkpoint'}</span><h3>${title}</h3><p>${esc(report.model_type||'Local model')} · ${esc(report.compute_dtype||'reference precision')} · ${esc(typeof report.device==='string'?report.device:report.device?.requested||report.device?.type||'local device')}</p></div><span class="badge ${blocked?'warn':loaded?'accent':'neutral'}">${blocked?'Limited execution':checked?'Forward pass verified':loaded?'Loaded':'Not yet run'}</span></div><div class="capability-list">${capabilities.map(([key,label])=>`<span class="capability ${available(key)?'available':'unavailable'}">${available(key)?'✓':'—'} ${label}</span>`).join('')}</div>${blockers.length?`<ul class="readiness-issues">${blockers.map(item=>`<li><strong>${esc(item.message||item)}</strong>${item.action?`<span>${esc(item.action)}</span>`:''}</li>`).join('')}</ul>`:''}${warnings.length?`<details class="readiness-details"><summary>${warnings.length} execution note${warnings.length===1?'':'s'}</summary>${warnings.map(item=>`<p>${esc(item.message||item)}</p>`).join('')}</details>`:''}${report.context?.effective_limit?`<p class="caption">Current input limit: ${count(report.context.effective_limit)} tokens, including the target or generated continuation.</p>`:''}<p class="caption">${checked?'Exact checkpoint binding and a bounded forward pass passed. Answer quality and other operations need separate evaluation.':loaded?'Loaded weights are bound to this checkpoint. Run an execution check to test a forward pass.':'Configuration checks do not establish that inference works or that the model answers correctly.'}</p>${!preview&&report.available?`<button class="small" data-action="research-check-runtime">${icon('check')}Verify execution</button>`:''}<details class="json-details"><summary>Compatibility details</summary><pre>${esc(JSON.stringify(report,null,2))}</pre></details></section>`;
}
function modelPicker(){return `<section class="panel model-switcher"><div class="panel-head"><h2>${state.server.model?'Open another checkpoint':'Open a local checkpoint'}</h2><button class="small ghost" type="button" data-action="refresh-models" aria-label="Refresh checkpoint list">${icon('refresh')}Refresh</button></div><div class="panel-body"><form class="model-picker" data-form="open"><label>Checkpoint<select id="model-select" name="path" required>${modelOptions()}</select><span class="small-label">${esc(state.server.models_dir||'Configured model directory')}</span></label><button type="button" data-action="check-model" ${state.modelPath?'':'disabled'}>Check requirements</button><button class="primary" type="submit" ${state.modelPath?'':'disabled'}>Open checkpoint</button></form>${!state.models.length?'<p class="caption">No checkpoints found. Put a SafeTensors checkpoint folder in the configured models directory, then refresh. The demo works without downloading a model.</p>':''}${state.server.model?.edits?'<p class="info-note">Export your current edits before opening another checkpoint. A new model starts a new editing session.</p>':''}${state.modelCheckError?`<div class="callout warning" role="alert"><p>${esc(state.modelCheckError)}</p></div>`:''}${state.modelPreview?readinessCard(state.modelPreview,true):''}<details class="readiness-details" data-disclosure="open-by-path"><summary>Open by relative path</summary><p>Use a known checkpoint below the configured models directory when it is not in the discovery list.</p><form class="model-picker" data-form="open-path"><label>Path relative to the models directory<input name="relative_path" data-field="relativePath" value="${esc(state.fields.relativePath)}" placeholder="team/model-checkpoint" required></label><button type="button" data-action="check-model-path">Check requirements</button><button class="primary" type="submit">Open this path</button></form><div id="relative-path-preview">${state.pathError?`<div class="callout warning" role="alert"><p>${esc(state.pathError)}</p></div>`:''}${state.pathPreview?readinessCard(state.pathPreview,true):''}</div></details><details class="readiness-details"><summary>Which files can I open?</summary><p>Single or sharded SafeTensors checkpoints can be inspected. Model execution also needs a supported local causal language model configuration and tokenizer. Use Check requirements to see what is available for a checkpoint.</p><p>GGUF and packed quantized execution are not supported. The application does not download model files or execute custom remote code.</p></details></div></section>`;}
function taskCards(){return `<div class="task-grid">${[['explorer','grid','Browse experts and weights',state.expertCatalog?.status==='supported'?'Choose a layer, expert and component. Preview a weight change before applying it.':'Choose a component and preview a weight change before applying it.','Choose weights'],['compare','graph','Compare your changes','Measure all current edits against the original model using the same examples.','Compare effects'],['edit','target','Let examples guide an edit','Set a goal and examples to preserve, then review a measured proposal.','Set an edit goal']].map(([tab,i,title,description,action])=>`<section class="task-card ${tab==='explorer'?'primary-task':''}">${icon(i)}<h2>${title}</h2><p>${description}</p><button class="${tab==='explorer'?'primary':''}" data-action="tab" data-tab="${tab}">${action}${icon('arrow')}</button></section>`).join('')}</div>`;}
function startView(){const execution=compatibilityReport()?.execution_check;return `<div class="workspace-overview"><div><h2>${esc(state.server.model.name)}</h2><p>${count(state.server.model.parameters)} stored values · ${count(state.tensors.length)} tensors · revision ${state.server.model.revision}</p></div><span class="badge neutral">${count(state.server.model.edits)} changed values</span></div><div class="readiness-summary"><span>${operationAvailable('edit')?'Weight editing available':'Weight inspection available'}</span><span>${execution?.status==='passed'&&execution.checked_revision===state.server.model.revision?'Execution checked at this revision':operationAvailable('inference')?'Model execution can be checked':'Model execution unavailable'}</span></div>${taskCards()}<details class="start-model-details" data-disclosure="start-model-readiness"><summary>Model readiness and execution checks</summary>${readinessCard()}${research.checkView()}</details><div class="start-secondary"><button class="ghost" data-action="tab" data-tab="research">Advanced experiments</button><button class="ghost" data-action="tab" data-tab="experiments">Saved results</button></div>${modelPicker()}`;}
function render() {
  if(!state.server||!$('#app'))return;
  const focused=focusSnapshot();
  state.disclosures ||= {};
  document.querySelectorAll('details[data-disclosure]').forEach(node=>{state.disclosures[node.dataset.disclosure]=node.open;});
  const m=state.server.model;
  const pages={start:['Start','Choose a task for your current model.'],explorer:['Experts and weights','Choose a component, preview a change, then compare the model.'],compare:['Compare effects','Evaluate original and edited weights on the same examples.'],edit:['Guided edit','Define a goal, preserve examples, and review a measured proposal.'],analysis:['Weight experiments','Measure the effects of a selected weight or tensor.'],research:['Advanced tools','Choose a specific research question and keep its supporting evidence.'],experiments:['Saved results','Measurements remain linked to their model and revision.'],history:['Export and history','Review reversible edits and save a separate checkpoint.']};
  const page=pages[state.tab]||pages.start;
  const nav=[['start','folder','Start'],['explorer','grid','Weights'],['compare','graph','Compare effects'],['edit','target','Guided edit'],['research','flask','Advanced tools'],['experiments','layers','Saved results'],['history','clock','Export and history']];
  const tensorVisible=['explorer','analysis','edit'].includes(state.tab);
  $('#app').innerHTML=`<div class="shell ${state.menu?'menu-open':''}"><aside class="sidebar" aria-label="Workspace navigation"><a class="brand" href="#" data-action="home"><span class="brand-mark">${brand}</span><span class="brand-name">Neural Weight Lab<small>LOCAL MODEL WORKSPACE</small></span></a><button class="ghost icon-button sidebar-close" data-action="menu" aria-label="Close navigation menu">${icon('cross')}</button><nav class="side-nav" aria-label="Main menu">${nav.map(([id,i,label])=>`<button class="nav-button ${state.tab===id?'active':''}" data-action="tab" data-tab="${id}" aria-current="${state.tab===id?'page':'false'}" ${!m&&id!=='start'?'disabled title="Open a checkpoint first."':''}>${icon(i)}${label}</button>`).join('')}</nav><div class="tensor-navigation ${tensorVisible?'':'collapsed'}"><details class="sidebar-tensors" data-disclosure="sidebar-tensors"><summary>All checkpoint tensors <span class="tensor-count">${count(state.tensors.length)}</span></summary><div class="search-wrap">${icon('search')}<input id="tensor-search" type="search" placeholder="Find a tensor" value="${esc(state.query)}" aria-label="Search tensors" autocomplete="off"></div><div class="tensor-list" id="tensor-list">${tensorList()}</div></details></div>${!tensorVisible?'<div class="sidebar-note">Start with a task. Advanced tools keep the full research protocols available.</div>':''}<div class="sidebar-footer"><span class="live-dot"></span>Running locally<span class="version">v${esc(state.server.version||'0.6.0')}</span></div></aside><div class="workspace"><header class="topbar"><button class="ghost icon-button menu-toggle" data-action="menu" aria-label="Open navigation menu" aria-expanded="${state.menu}">${icon('menu')}</button><div class="breadcrumb">${icon('folder')}<span class="current">${esc(m?.name||'No model open')}</span>${m?`<span class="badge neutral">r${m.revision??0}</span>`:''}</div><div class="topbar-right">${m?`<button class="small" data-action="tab" data-tab="start">Change model</button><button class="small ghost" data-action="tab" data-tab="history">${icon('down')}Export</button>`:`<button class="small" data-action="demo">${icon('play')}Try demo</button>`}</div></header><main id="main" tabindex="-1">${state.lastError?`<div class="callout warning workspace-error" role="alert"><div><strong>That action could not be completed.</strong><p>${esc(state.lastError)}</p></div><button class="small ghost" data-action="dismiss-error" aria-label="Dismiss error">${icon('cross')}</button></div>`:''}${!m?emptyView():`<div class="page-head"><div><h1>${page[0]}</h1><p>${page[1]}</p></div><div class="head-actions">${state.tab==='explorer'?`<button class="small" data-action="undo" title="Undo the latest edit" ${state.manualApplied?.refreshWarning?'disabled':''}>${icon('undo')}Undo</button><button class="small" data-action="redo" title="Redo the edit" ${state.manualApplied?.refreshWarning?'disabled':''}>${icon('redo')}Redo</button><button class="primary small" data-action="tab" data-tab="compare">Compare effects${icon('arrow')}</button>`:state.tab==='experiments'?`<button class="small" data-action="download-experiments">${icon('down')}Download history</button><button class="small" data-action="refresh-experiments">${icon('refresh')}Refresh</button>`:''}</div></div>${state.tab==='start'?startView():state.tab==='explorer'?`<details class="checkpoint-details" data-disclosure="checkpoint-details"><summary>Checkpoint details</summary>${modelSummary()}</details>`+explorer():state.tab==='analysis'?analysisView():['research','compare','edit'].includes(state.tab)?research.view(state.tab):state.tab==='experiments'?experimentsView():historyView()}`}<div class="evidence-footer">${icon('shield')}<span>Measurements apply to the tested inputs and model revision. Broader abilities need separate evaluation.</span></div></main></div></div>`;
  document.querySelectorAll('details[data-disclosure]').forEach(node=>{node.open=Boolean(state.disclosures[node.dataset.disclosure]);});
  const selectedExpert=expertContext();
  for(const [id,value] of [['expert-layer',selectedExpert?.layer.index],['expert-choice',selectedExpert?.expert.id],['expert-component',selectedExpert?.component.id]]){const select=document.getElementById(id);if(select)select.value=value===undefined?'':String(value);}
  document.querySelectorAll('[data-tensor-picker],[data-edit-tensor]').forEach(select=>{select.value=state.tensor||'';});
  restoreFocus(focused);
}
function modelOptions(){return `<option value="">Select a checkpoint</option>${state.models.map(m=>`<option value="${esc(m.path)}" ${m.path===state.modelPath?'selected':''}>${esc(m.name||m.path)}</option>`).join('')}`;}
function emptyView(){return `<section class="welcome-start"><div class="page-kicker">LOCAL WEIGHTS. MEASURABLE CHANGES.</div><h1>Understand what your<br>weight edits actually change.</h1><p>Open a checkpoint, make a small edit, and compare the model before and after. Keep the original files and the evidence.</p><button class="primary" data-action="demo">${icon('play')}Try the built-in demo</button><p class="caption">No model download or API key needed. The demo trains a small model locally.</p></section>${modelPicker()}<div class="welcome-steps"><span><strong>1</strong> Open a model</span><span><strong>2</strong> Inspect or propose an edit</span><span><strong>3</strong> Compare and export</span></div>`;}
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
  return `<section class="panel manual-controls" aria-label="Adjust weights"><div class="panel-head"><h2>2. Preview a weight change</h2></div><div class="panel-body"><div class="manual-target"><strong>${esc(currentTargetLabel())}</strong><span>${draft.scope==='cell'?'1 selected value':`${count(visible)} displayed values`} of ${count(total)} in this component</span><span>${draft.scope==='cell'?`Weight [${state.selection.indices.join(', ')}]`:`Rows ${state.row}–${state.row+values.length-1} · Columns ${state.col}–${state.col+(values[0]?.length||0)-1}`}</span></div>${!editable()?'<p class="callout warning">This storage type is read-only. Select an editable component to change its values.</p>':''}<form data-form="weight-preview" class="form-stack"><fieldset class="manual-scope"><legend>What should change?</legend><div><button type="button" data-action="manual-scope" data-scope="window" class="${draft.scope==='window'?'active':''}" aria-pressed="${draft.scope==='window'}">Displayed window (${count(visible)})</button><button type="button" data-action="manual-scope" data-scope="cell" class="${draft.scope==='cell'?'active':''}" aria-pressed="${draft.scope==='cell'}">One selected weight</button></div></fieldset>${draft.scope==='window'?`<div class="percent-presets" role="group" aria-label="Percentage presets">${[-10,-5,-1,1,5,10].map(percent=>`<button type="button" data-action="manual-percent" data-percent="${percent}" aria-pressed="${draft.percent===String(percent)}" class="${draft.percent===String(percent)?'active':''}">${percent>0?'+':''}${percent}%</button>`).join('')}</div><label>Change by (%)<input type="number" step="any" name="percent" data-manual-field="percent" value="${esc(draft.percent)}" required></label>`:`<div class="value-pair"><div><div class="label">Original</div><div class="value mono">${esc(state.selection.original)}</div></div><div><div class="label">Current</div><div class="value mono">${esc(state.selection.value)}</div></div></div><label>Requested weight value<input type="number" step="any" name="cellValue" data-manual-field="cellValue" value="${esc(draft.cellValue)}" required></label>`}<p class="hint" id="manual-change-description">${esc(manualDescription())}</p><button type="submit" class="primary" ${editable()?'':'disabled'}>${icon('sliders')}Preview change</button></form><div id="manual-preview" aria-live="polite">${manualPreviewView()}</div>${applied?`<div class="manual-applied" role="status"><strong>Applied ${count(applied.changes)} stored value changes.</strong><p>${esc(applied.target)} · revision ${applied.revision}</p><div class="inline-actions"><button data-action="undo" data-session-id="${esc(applied.session)}" data-revision="${applied.revision}">${icon('undo')}Undo this change</button><button data-action="tab" data-tab="compare">Compare effects${icon('arrow')}</button></div></div>`:''}<p class="compare-scope-note">Compare effects measures all current edits in this model, including changes made earlier in this session.</p></div></section>`;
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
  const dims=v.matrix_shape||[values.length,ncols],stats=v.stats||{};
  let max=Math.max(...values.flat().filter(Number.isFinite).map(Math.abs),.000001);
  const cells=[];cells.push('<span class="matrix-label"></span>');
  for(let c=0;c<ncols;c++)cells.push(`<span class="matrix-label">${c+state.col}</span>`);
  values.forEach((row,r)=>{cells.push(`<span class="matrix-label row">${r+state.row}</span>`);row.forEach((value,c)=>{
    const intensity=Number.isFinite(value)?Math.min(1,Math.abs(value)/max):0;const base=value>=0?[31,52,48]:[55,36,32],to=value>=0?[88,168,147]:[178,107,91];const color=base.map((b,i)=>Math.round(b+(to[i]-b)*intensity));
    const current=selected?.row===r+state.row&&selected?.col===c+state.col;const original=v.original_values?.[r]?.[c]??value,changed=original!==value;
    cells.push(`<button class="cell ${current?'selected':''} ${changed?'changed':''}" style="--cell-color:rgb(${color.join(',')})" tabindex="${current?0:-1}" data-action="cell" data-row="${r}" data-col="${c}" title="[${indicesFor(r+state.row,c+state.col).join(', ')}] = ${esc(value)}${changed?' (modified)':''}" aria-label="Weight ${indicesFor(r+state.row,c+state.col).join(', ')}: ${esc(value)}" aria-pressed="${current}">${state.numeric?esc(number(value,3)):''}</button>`);
  });});
  return `${expertBrowser()}<div class="explorer-grid manual-workspace">${manualPanel()}<section class="panel manual-matrix"><div class="panel-head"><div><h2>3. Inspect values</h2><div class="tensor-title">${esc(expertContext()?componentLabel(expertContext().component):v.name)}</div><div class="tensor-meta"><span class="badge">${esc(v.shape?.length?v.shape.join(' × '):'scalar')}</span><span class="badge">${esc(state.tensors.find(t=>t.name===state.tensor)?.dtype||'')}</span><span class="badge neutral">LIVE VALUES</span></div></div><div class="toggle-group" aria-label="Weight display mode"><button class="${state.numeric?'':'active'}" data-action="display" data-mode="heatmap" aria-label="Show heatmap" aria-pressed="${!state.numeric}">${icon('grid')}</button><button class="${state.numeric?'active':''}" data-action="display" data-mode="numeric" aria-label="Show numeric matrix" aria-pressed="${state.numeric}">123</button></div></div>
  <details class="weight-details matrix-address" data-disclosure="matrix-address"><summary>Jump to exact rows and columns</summary><form class="matrix-toolbar" data-form="window"><div class="matrix-coordinates"><label>ROW <input type="number" name="row" data-editor-field="row" value="${esc(windowDraft.row)}" min="0" max="${Math.max(0,dims[0]-1)}" aria-label="Starting row"></label><label>COL <input type="number" name="col" data-editor-field="col" value="${esc(windowDraft.col)}" min="0" max="${Math.max(0,dims[1]-1)}" aria-label="Starting column"></label><button type="submit">Go</button></div><span class="caption mono">${values.length} × ${ncols} window</span></form></details>
  <div class="matrix-wrapper"><div class="matrix ${state.numeric?'numeric':''}" style="grid-template-columns:25px repeat(${Math.max(1,ncols)}, minmax(0, 1fr))" role="group" aria-label="Actual weight matrix">${cells.join('')}</div></div>
  <div class="matrix-caption"><span>Select a cell or use arrow keys. Scroll the grid to see every column.</span><span class="legend"><span>−${number(max,2)}</span><span class="legend-scale"></span><span>+${number(max,2)}</span></span></div>
  <div class="page-controls"><span class="mono">${state.row}–${state.row+values.length-1} / ${count(dims[0])} rows</span><div class="page-control-group"><button class="small ghost" data-action="page" data-axis="row" data-step="-1" ${state.row===0?'disabled':''}>↑ Previous rows</button><button class="small ghost" data-action="page" data-axis="row" data-step="1" ${state.row+values.length>=dims[0]?'disabled':''}>↓ Next rows</button><button class="small ghost" data-action="page" data-axis="col" data-step="-1" ${state.col===0?'disabled':''}>←</button><button class="small ghost" data-action="page" data-axis="col" data-step="1" ${state.col+ncols>=dims[1]?'disabled':''}>→</button></div></div>
  <details class="weight-details matrix-statistics" data-disclosure="matrix-statistics"><summary>Window statistics and color scale</summary><div class="stats-grid">${[['MIN',stats.min],['MAX',stats.max],['MEAN',stats.mean],['STD',stats.std]].map(([label,val])=>`<div><div class="stat-label">${label}</div><div class="stat-number">${number(val,5)}</div></div>`).join('')}</div><p class="caption">Statistics scope: ${esc(stats.scope||'Current window')} · Colors show relative magnitude within the current window.</p></details>
  </section></div><details class="advanced-weight-tools" data-disclosure="advanced-weight-tools"><summary>Advanced direct edits and weight analysis</summary><p class="caption">These controls apply immediately. Use Preview change above to review storage-rounded values first.</p><div class="right-stack">${editorPanel()}<section class="panel"><div class="panel-head"><h3>${icon('sliders')}Edit the visible window</h3></div><div class="panel-body"><form class="form-stack" data-form="transform"><label>Operation<select name="operation" data-editor-field="operation"><option value="scale" ${transformDraft.operation==='scale'?'selected':''}>Scale · multiply values</option><option value="add" ${transformDraft.operation==='add'?'selected':''}>Add · offset values</option><option value="zero" ${transformDraft.operation==='zero'?'selected':''}>Zero · set values to 0</option></select></label><label>Operation value<input name="value" data-editor-field="value" type="number" value="${esc(transformDraft.value)}" step="any" required></label><button type="submit" ${editable()?'':'disabled'}>Apply to ${values.length*ncols} displayed values</button></form><p class="hint">Only the current window is changed. The edit is recorded as one undoable operation.</p></div></section><div class="callout">${icon('info')}<p>Weight magnitude and color do not establish meaning or importance. Use <strong>Analyze this weight</strong> to measure effects on selected inputs.</p></div></div></details>`;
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
  return `<div class="model-open-strip"><select id="model-select" aria-label="Select another checkpoint">${modelOptions()}</select><button class="small" data-action="open-selected">${icon('folder')}Open</button><button class="small ghost" data-action="refresh-models" title="Refresh list">${icon('refresh')}</button></div><div class="history-layout"><section class="panel"><div class="panel-head"><h2>${icon('clock')}Edit history</h2><div class="inline-actions"><button class="small ghost" data-action="undo" title="Undo">${icon('undo')}</button><button class="small ghost" data-action="redo" title="Redo">${icon('redo')}</button></div></div>${state.history.length?state.history.map((h,i)=>`<div class="history-row ${h.active===false?'inactive':''}"><div class="history-marker">${i+1}</div><div><div class="history-label">${esc(h.label||h.operation||'Weight edit')}</div><div class="history-desc">${count(typeof h.changes==='number'?h.changes:Array.isArray(h.changes)?h.changes.length:h.count||1)} values${h.created_at?' · '+esc(time(h.created_at)):''}</div></div><span class="badge ${h.active===false?'':'accent'}">${h.active===false?'UNDONE':'APPLIED'}</span></div>`).join(''):`<div class="history-empty">No weight edits yet.<br><br>Select a cell in the weight explorer to edit it.</div>`}</section><div class="right-stack" style="grid-template-columns:1fr"><section class="panel"><div class="panel-head"><h2>${icon('down')}Save a new checkpoint</h2></div><div class="panel-body"><p class="caption">Save a new checkpoint with your edits in the server exports directory.</p><form class="form-stack" data-form="export"><label>Export name<input name="exportName" data-field="exportName" value="${esc(state.fields.exportName)}" required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" title="Use letters, digits, underscores, periods, and hyphens."></label><button type="submit" class="primary">${icon('down')}Export checkpoint</button></form>${state.exportPath?`<div class="export-path">Saved at revision ${state.savedRevision}<br>${esc(state.exportPath)}${state.savedRevision!==state.server.model.revision?'<p>Newer edits need a new export.</p>':''}</div>`:''}<p class="file-note">Existing files are not overwritten. Large models require free space comparable to their source size and time to copy.</p></div></section><section class="panel"><div class="panel-head"><h2>${icon('code')}Edit patch</h2><span class="badge">JSON</span></div><div class="panel-body"><p class="caption">Store the source fingerprint and edited values instead of weight files. The patch can be validated and reapplied to the same source.</p><div class="export-actions"><button data-action="download-patch">${icon('down')}Download patch</button><button data-action="import-patch">${icon('up')}Import patch</button><input class="file-input" type="file" id="patch-file" accept="application/json,.json" aria-label="Edit patch JSON file"></div></div></section></div></div>`;
}
function experimentsView(){
  if(!state.experiments.length)return `<section class="panel"><div class="result-placeholder">${icon('flask')}<h3>No recorded experiments yet.</h3><p>Run an intervention experiment to save its model revision and results here.</p><button class="primary mt" data-action="tab" data-tab="analysis">Start an experiment ${icon('arrow')}</button></div></section>`;
  return state.experiments.slice().sort((a,b)=>String(b.created_at).localeCompare(String(a.created_at))).map(e=>{const r=e.result||{},metrics=[['mean_score','Mean score'],['actual_change','Observed change'],['absolute_error','Prediction error']].filter(([key])=>r[key]!==undefined);return `<details class="experiment-card"><summary><span class="history-marker">${icon('flask')}</span><div><div class="experiment-title">${esc(({sensitivity:'Weight sensitivity',evaluate:'Dataset evaluation',rank:'Sensitivity candidate search',ablate:'Ablation experiment',decompose:'Singular value decomposition',predict:'Text generation',optimize:'Constrained edit proposal',activations:'Module activation observation'})[e.kind]||e.kind)}</div><div class="experiment-time">${esc(time(e.created_at))} · ${esc(String(e.id||'').slice(0,12))}</div></div><span class="badge neutral">r${e.model_revision??r.revision??'?'}</span></summary>${metrics.length?`<div class="result-metrics">${metrics.map(([key,label])=>`<div class="inline-metric">${label}<strong>${number(r[key])}</strong></div>`).join('')}</div>`:''}<div style="padding:0 20px 15px"><p class="caption mono">${esc(e.checkpoint||'')} · session ${esc(String(e.session_id||'').slice(0,8))}</p>${e.weight_snapshot_sha256?`<button class="small" data-action="download-snapshot" data-snapshot="${esc(e.weight_snapshot_sha256)}">${icon('down')}Weight patch from this experiment</button><p class="hint mono">SHA-256 ${esc(e.weight_snapshot_sha256)}</p>`:''}</div><pre class="json-block">${esc(JSON.stringify(e,null,2))}</pre></details>`;}).join('');
}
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
  if(!state.server.model){state.tab=tab;state.menu=false;render();return;}
  state.tab=tab;state.menu=false;
  if(tab==='history'){state.history=(await api('/history')).history||[];await loadModels();}
  if(tab==='experiments')state.experiments=(await api('/experiments')).experiments||[];
  if(tab==='compare')research.selectCompare();
  if(tab==='edit'){research.select('guarded_optimize');await prepareEditTensor();}
  if(['research','compare','edit','start'].includes(tab))await research.load();
  render();$('#main')?.focus({preventScroll:true});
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
  if(act==='menu'){state.menu=!state.menu;render();return;}
  if(act==='home'){state.tab='start';state.menu=false;render();return;}
  if(act==='dismiss-error'){state.lastError='';render();return;}
  if(act==='focus-model'){$('#model-select')?.focus();return;}
  if(act==='cell'){selectCell(Number(button.dataset.row),Number(button.dataset.col));$('.cell.selected')?.focus({preventScroll:true});return;}
  if(act==='display'){state.numeric=button.dataset.mode==='numeric';render();return;}
  if(act==='manual-scope'){manualEditDraft().scope=button.dataset.scope;clearManualPreview();render();return;}
  if(act==='manual-percent'){manualEditDraft().percent=button.dataset.percent;clearManualPreview();render();return;}
  if(act==='clear-weight-preview'){clearManualPreview();updateManualPreview();return;}
  if(act==='analysis-tab'){state.analysis=button.dataset.kind;render();return;}
  if(act==='import-patch'){$('#patch-file')?.click();return;}
  action(act==='demo'?'Preparing the offline demo…':act==='tensor'?'Reading the weight window…':'Processing…',async()=>{
    if(act==='demo')await openModel('',true);
    else if(act==='tab')await setTab(button.dataset.tab);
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
    else if(act==='download-patch')await download('/patch',`neural-weight-lab-r${state.server.model.revision}.patch.json`);
    else if(act==='download-experiments')await download('/experiments/export','neural-weight-lab-experiments.json');
    else if(act==='refresh-experiments'){state.experiments=(await api('/experiments')).experiments||[];render();}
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
    if(kind==='edit'){if(!state.selection)throw new Error('Select a weight.');const value=Number(data.get('value'));if(!Number.isFinite(value))throw new Error('Enter a finite number.');await api('/edit',{tensor:state.tensor,indices:state.selection.indices,value,revision:state.server.model.revision});await refreshAfterEdit();toast('Updated the selected weight. Source files are preserved.');}
    if(kind==='transform'){await api('/transform',{tensor:state.tensor,operation:data.get('operation'),value:Number(data.get('value')),row:state.row,col:state.col,rows:state.view.values.length,cols:state.view.values[0]?.length||0,revision:state.server.model.revision});await refreshAfterEdit();toast('Applied the operation to the current window.');}
    if(kind==='analysis')await runAnalysis();
    if(kind==='export'){const result=await api('/export',{name:state.fields.exportName});state.exportPath=result.path||result.destination||JSON.stringify(result);state.savedRevision=state.server.model.revision;state.savedSession=state.server.session_id;render();toast('Saved the new checkpoint.');}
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
  action('Validating the source and applying the patch…',async()=>{
    if(file.size>10*1024*1024)throw new Error('UI patch uploads support files up to 10 MiB.');let patch;try{patch=JSON.parse(await file.text());}catch{throw new Error('Invalid patch JSON file.');}
    await api('/patch',{patch});await refreshAfterEdit();toast('Validated the source and applied the patch.');
  });
});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&state.menu){state.menu=false;render();$('.menu-toggle')?.focus();return;}const cell=event.target.closest?.('[data-action=cell]');if(!cell||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End'].includes(event.key))return;event.preventDefault();let r=Number(cell.dataset.row),c=Number(cell.dataset.col);if(event.key==='ArrowLeft')c--;if(event.key==='ArrowRight')c++;if(event.key==='ArrowUp')r--;if(event.key==='ArrowDown')r++;if(event.key==='Home')c=0;if(event.key==='End')c=state.view.values[0].length-1;r=Math.max(0,Math.min(state.view.values.length-1,r));c=Math.max(0,Math.min(state.view.values[0].length-1,c));selectCell(r,c);const selectedCell=$('.cell.selected');selectedCell?.focus({preventScroll:true});selectedCell?.scrollIntoView?.({block:'nearest',inline:'nearest'});});
let bootTimer=null, bootPending=false;
async function boot(){
  if(bootPending)return;
  bootPending=true;clearTimeout(bootTimer);
  try{
    await loadState();await loadModels();
    if(state.server.model){research.configureModel();await loadTensors();await loadExperts();state.tensor=initialTensor();await loadView(true);}
    render();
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
