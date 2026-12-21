const $ = (selector, root = document) => root.querySelector(selector);
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const icons = {
  copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 5V3H4v12h1"/>',
  home:'<path d="M3 10 12 3l9 7v10H14v-7h-4v7H3Z"/>',
  convert:'<path d="M4 7h16l-4-4M20 17H4l4 4"/>',
  records:'<path d="M6 3h12a2 2 0 0 1 2 2v16l-8-5-8 5V5a2 2 0 0 1 2-2Z"/>',
  globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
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
const count = value => Number(value || 0).toLocaleString(intl.locale);
const compact = value => new Intl.NumberFormat(intl.locale, {notation:'compact', maximumFractionDigits:2}).format(Number(value || 0));
const bytes = value => {
  const n = Number(value || 0);
  if (n < 1024) return `${n} B`;
  const i = Math.min(4, Math.floor(Math.log(n) / Math.log(1024)));
  return `${(n / 1024 ** i).toFixed(i < 2 ? 1 : 2)} ${['B','KiB','MiB','GiB','TiB'][i]}`;
};
const time = value => { try { return new Date(value).toLocaleString(intl.locale, {month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}); } catch { return String(value); } };
const defaults = [{prompt:'hello',target:' world',group:'sample'},{prompt:'good',target:' morning',group:'sample'}];
const state = {
  server:null, models:[], tensors:[], tensor:null, view:null, selection:null,
  tab:'start', analysis:'sensitivity', query:'', numeric:false, row:0,col:0,rows:16,cols:16,
  modelPath:'',modelPreview:null,modelCheckError:'',pathPreview:null,pathError:'',compatibility:null,lastError:'',savedRevision:null,savedSession:null,
  history:[],experiments:[],results:{},resultMeta:{},drafts:{},busy:false,menu:false,exportPath:'',
  expertCatalog:null,expertError:'',expertByTensor:new Map(),manualDraft:null,manualPreview:null,manualApplied:null,
  fields:{relativePath:'',prompt:'hello',target:' world',delta:'0.01',examples:JSON.stringify(defaults,null,2),preserve:JSON.stringify([{prompt:'good',target:' morning',group:'preserve'}],null,2),step:'0.01',rank:'6',topk:'12',exportName:'edited-checkpoint',maxTokens:'32',ablateRows:'1',ablateCols:'1'}
};
const intl = window.NWLI18n;
const ui = intl.translator('shell');
const tw = intl.translator('weights');
const th = intl.translator('history');
const problem = intl.translator('issues');
const displayError = message => problem(ui(message));
function issueText(issue, field='message') {
  const key = `${issue?.code}.${field}`;
  const text = problem(key);
  return text === key ? problem(issue?.[field] ?? issue) : text;
}
function localizeShell() {
  const skip = $('.skip-link'), bootText = $('.boot p');
  if(skip) skip.textContent = ui('Skip to content');
  if(bootText) bootText.textContent = ui('Connecting to Neural Weight Lab…');
}
localizeShell();
let tensorChoiceCache=null;
async function openWeight(weight) {
  const meta=state.tensors.find(t=>t.name===weight.tensor);
  if(!meta || meta.shape.length!==weight.indices.length ||
     weight.indices.some((n,i)=>!Number.isSafeInteger(n)||n<0||n>=meta.shape[i]))throw new Error(ui('This coordinate is unavailable in the current checkpoint.'));
  const row=weight.indices.slice(0,-1).reduce((flat,n,i)=>flat*meta.shape[i]+n,0);
  const col=weight.indices.at(-1)??0;
  await loadView(false,{tensor:weight.tensor,row,col});
  selectCell(row-state.row,col-state.col,false);
  state.query='';state.drafts={};state.manualDraft=null;clearManualPreview();
  manualEditDraft().scope='cell';
  await setTab('explorer');focusWeightCell();
}
const studio = window.NWLStudio({api, streamApi, state, esc, icon, render, toast, action, refreshAfterEdit, openWeight,
  canRun:()=>operationAvailable('inference'),
  requirements:()=>action(ui('Check requirements'),async()=>{await setTab('start');$('[data-action="readiness"]')?.click();}),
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
  node.textContent = error ? displayError(message) : message;
  if(!error)document.querySelectorAll('.toast:not(.error)').forEach(item=>item.remove());
  const close = document.createElement('button'); close.className='close-toast';close.setAttribute('aria-label',ui('Dismiss notification'));close.textContent='×';close.onclick=()=>node.remove();node.append(close);
  $('#toast-region').append(node);setTimeout(()=>node.remove(), error?15000:4200);
}
function requestApi(path, data, extraHeaders) {
  const options = {headers:{'Accept':'application/json', ...extraHeaders}};
  if (data !== undefined) {options.method='POST';options.headers['Content-Type']='application/json';options.headers['X-NWL-Token']=state.server?.token || '';options.body=JSON.stringify(data);}
  return fetch('/api'+path, options);
}
async function api(path, data, extraHeaders = {}) {
  return readJson(await requestApi(path, data, extraHeaders));
}
async function readJson(response) {
  let result;try {result=await response.json();} catch {throw new Error(ui('The server returned an unreadable response ({status}).',{status:response.status}));}
  if (!response.ok) {
    const detail = typeof result.detail === 'string' ? result.detail : result.detail ? JSON.stringify(result.detail) : result.error || ui('Request failed ({status})',{status:response.status});
    const error=new Error(detail);error.status=response.status;throw error;
  }
  return result;
}
async function* streamApi(path, data) {
  const response = await requestApi(path, data, {Accept:'application/x-ndjson'});
  if (!response.ok) return await readJson(response);
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let pending = '';
  try {
    while (true) {
      const {done,value} = await reader.read();
      pending += decoder.decode(value,{stream:!done});
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const item = JSON.parse(line);
        if (item.error) throw new Error(item.error);
        yield item;
      }
      if (done) break;
    }
    if (pending.trim()) throw new Error(ui('The server returned an unreadable response ({status}).',{status:response.status}));
  } finally {
    try { await reader.cancel(); } finally { reader.releaseLock(); }
  }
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
    state.lastError=ui('The workspace changed in another tab. Reload to see the current model and weights.');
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
  if((unrefreshedApply||(edits&&(state.savedRevision!==state.server.model.revision||state.savedSession!==state.server.session_id)))&&!window.confirm(ui('Opening a checkpoint resets this session and discards {changes}. Any edits you have not exported will be lost. Cancel to export first. Continue?',{changes:unrefreshedApply?ui('the applied changes'):ui('{n} current value changes',{n:count(edits)})})))return;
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
  await loadView(true);state.menu=false;render();followRoute();if(!demo)toast(ui('Opened the checkpoint. Source files remain read-only.'));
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
  catch(error){state.view=null;state.selection=null;throw new Error(ui('The model action completed, but current values could not be refreshed. Select a tensor to reload its values. {error}',{error:displayError(error.message)}));}
  if(state.tab==='history'&&state.server.model)state.history=(await api('/history')).history||[];
  render();
}
function showManualRefreshWarning(applied,message,reopenRequired=false){
  state.manualDraft=null;state.manualPreview=null;state.view=null;state.selection=null;
  state.manualApplied={...applied,refreshWarning:message,reopenRequired};
  render();toast(ui('Applied {n} stored value changes.',{n:count(applied.changes)})+' '+message);
}
async function refreshManualApplied({session,revision,changes,target}){
  const applied={session,revision,changes,target};
  try{await refreshAfterEdit();}
  catch{showManualRefreshWarning(applied,ui('The change succeeded, but the current weights could not be read. Refresh the current weights before making another change.'));return;}
  state.manualApplied=session===state.server.session_id&&revision===state.server.model.revision?applied:null;
  render();toast(state.manualApplied?ui('Applied {n} stored value changes. Undo is available.',{n:count(changes)}):ui('The change was applied to an earlier model state. Review the current weights before continuing.'));
}
function modelSummary(){const m=state.server.model;return `<div class="model-summary">
  <div class="metric"><div class="metric-label">${ui('STORED SCALARS')} ${icon('cpu')}</div><div class="metric-value">${compact(m.parameters)}</div><div class="metric-desc">${ui('{n} elements · weights and buffers',{n:count(m.parameters)})}</div></div>
  <div class="metric"><div class="metric-label">${ui('TENSORS')} ${icon('layers')}</div><div class="metric-value">${count(typeof m.tensors==='number'?m.tensors:state.tensors.length)}</div><div class="metric-desc">${esc(m.format||'SafeTensors')} · ${bytes(m.bytes)}</div></div>
  <div class="metric"><div class="metric-label">${ui('CURRENT REVISION')} ${icon('clock')}</div><div class="metric-value">r${m.revision??0}</div><div class="metric-desc">${ui('Original weights + reversible edits')}</div></div>
  <div class="metric"><div class="metric-label">${ui('MODIFIED VALUES')} ${icon('sliders')}</div><div class="metric-value">${count(typeof m.edits==='number'?m.edits:0)}<small>${ui('weights')}</small></div><div class="metric-desc">${ui('Export to a new checkpoint')}</div></div>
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
  const total=count(choice.total);
  const description=choice.query
    ? ui('Showing {shown} of {matched} matches in {total} tensors.',{shown:count(choice.matchedShown),matched:count(choice.matched),total})
    : ui('Showing {shown} of {total} tensors.',{shown:count(choice.items.length),total});
  const extra=choice.selectedOutsideQuery?' '+ui('Current selection is also shown.'):'';
  return `<p class="tensor-match-count">${description}${extra}${choice.matched>choice.matchedShown?' '+ui('Search to find any tensor in the checkpoint.'):''}</p>`;
}
function tensorSearchControl(context){return state.tensors.length>200||state.query?`<label class="tensor-search-label">${ui('Search all checkpoint tensors')}<input type="search" id="${esc(context)}-tensor-search" data-tensor-query="${esc(context)}" value="${esc(state.query)}" placeholder="${esc(ui('Find by layer, expert or tensor name'))}" autocomplete="off"></label>`:'';}
function tensorList(){
  const matching=tensorChoices().items;
  return tensorChoiceSummary()+(matching.length?matching.map(t=>`<button class="tensor-item ${state.tensor===t.name?'selected':''}" data-action="tensor" data-name="${esc(t.name)}" title="${esc(t.name)}" aria-pressed="${state.tensor===t.name}"><span class="name">${esc(t.name)}</span><span class="shape">${esc(t.shape?.length?t.shape.join(' × '):ui('scalar'))} <span class="dot-separator">·</span> ${esc(t.dtype)}</span></button>`).join(''):`<div class="side-placeholder">${state.server?.model?ui('No matching tensors.'):ui('Open a checkpoint to view its tensors here.')}</div>`);
}
function compatibilityReport(){return state.compatibility||state.server?.compatibility||state.server?.runtime?.compatibility;}
function operationAvailable(name){const op=compatibilityReport()?.operations?.[name];return op===undefined?Boolean(state.server?.runtime?.available):typeof op==='object'?op.available:op;}
function readinessCard(report=compatibilityReport(),preview=false){
  if(!report)return `<div class="readiness-card"><div><h3>${ui('Check model readiness')}</h3><p>${ui('Inspect the local configuration, then verify execution before running experiments.')}</p></div>${preview?'':`<button class="small" data-action="refresh-compatibility">${ui('Check requirements')}</button>`}</div>`;
  const blocked=report.status==='inspection_only', loaded=report.status==='loaded', checked=report.execution_check?.status==='passed'&&report.execution_check.checked_revision===state.server?.model?.revision;
  const title=blocked?ui('Weight inspection available'):checked?ui('Execution checked'):loaded?ui('Model loaded'):ui('Ready for an execution check');
  const blockers=report.blockers||[], warnings=report.warnings||[];
  const operations=report.operations||{};
  const available=key=>typeof operations[key]==='object'?operations[key].available:operations[key];
  const capabilities=[['inspect',ui('Inspect')],['edit',ui('Edit')],['export',ui('Export')],['inference',ui('Run model')],['research',ui('Run experiments')]];
  return `<section class="readiness-card ${blocked?'limited':''}" aria-label="${esc(ui('Model readiness'))}"><div class="readiness-heading"><div><span class="eyebrow">${preview?ui('Selected checkpoint'):ui('Current checkpoint')}</span><h3>${title}</h3><p>${esc(report.model_type||ui('Local model'))} · ${esc(report.compute_dtype||ui('reference precision'))} · ${esc(typeof report.device==='string'?report.device:report.device?.requested||report.device?.type||ui('local device'))}</p></div><span class="badge ${blocked?'warn':loaded?'accent':'neutral'}">${blocked?ui('Limited execution'):checked?ui('Forward pass verified'):loaded?ui('Loaded'):ui('Not yet run')}</span></div><div class="capability-list">${capabilities.map(([key,label])=>`<span class="capability ${available(key)?'available':'unavailable'}">${available(key)?'✓':'—'} ${label}</span>`).join('')}</div>${blockers.length?`<ul class="readiness-issues">${blockers.map(item=>`<li><strong>${esc(issueText(item))}</strong>${item.action?`<span>${esc(issueText(item,"action"))}</span>`:''}</li>`).join('')}</ul>`:''}${warnings.length?`<details class="readiness-details"><summary>${ui(warnings.length===1?'{n} execution note':'{n} execution notes',{n:count(warnings.length)})}</summary>${warnings.map(item=>`<p>${esc(issueText(item))}</p>`).join('')}</details>`:''}${report.context?.effective_limit?`<p class="caption">${ui('Current input limit: {n} tokens, including the target or generated continuation.',{n:count(report.context.effective_limit)})}</p>`:''}<p class="caption">${checked?ui('Exact checkpoint binding and a bounded forward pass passed. Answer quality and other operations need separate evaluation.'):loaded?ui('Loaded weights are bound to this checkpoint. Run an execution check to test a forward pass.'):ui('Configuration checks do not establish that inference works or that the model answers correctly.')}</p>${!preview&&report.available?`<button class="small" data-action="research-check-runtime">${icon('check')}${ui('Verify execution')}</button>`:''}<details class="json-details"><summary>${ui('Compatibility details')}</summary><pre>${esc(JSON.stringify(report,null,2))}</pre></details></section>`;
}
function modelPicker(){
  const hasModels=state.models.some(m=>m.kind!=='gguf');
  const folder=esc(state.server.models_dir||ui('Configured model directory'));
  const title=state.server.model?ui('Open another checkpoint'):ui('Open a local checkpoint');
  return `<section class="panel model-switcher" aria-labelledby="model-picker-title">
    <div class="panel-head"><h2 id="model-picker-title">${icon('folder')}${title}</h2>
      <button class="small ghost" type="button" data-action="refresh-models" aria-label="${esc(ui('Refresh checkpoint list'))}">${icon('refresh')}${ui('Refresh')}</button>
    </div>
    <div class="panel-body">
      ${hasUnexportedChanges()?`<div class="info-note">${ui('Export your current edits before opening another checkpoint. A new model starts a new editing session.')}
        <button type="button" data-action="tab" data-tab="history">${icon('down')}${ui('Review the changes')}</button></div>`:''}
      <form class="model-picker" data-form="open" ${hasModels?'':'hidden'}>
        <label>${ui('Checkpoint')}<select id="model-select" name="path" required>${modelOptions()}</select></label>
        <button type="button" data-action="check-model" ${state.modelPath?'':'disabled'}>${ui('Check requirements')}</button>
        <button class="primary" type="submit" ${state.modelPath?'':'disabled'}>${ui('Open checkpoint')}${icon('arrow')}</button>
      </form>
      ${!hasModels?`<p class="model-empty">${ui('No checkpoints found. Put a SafeTensors checkpoint folder in the configured models directory, then refresh. The demo works without downloading a model.')}</p>`:''}
      ${state.modelCheckError?`<div class="callout warning" role="alert"><p>${esc(displayError(state.modelCheckError))}</p></div>`:''}
      ${state.modelPreview?readinessCard(state.modelPreview,true):''}
      <div class="picker-extras">
        <details class="readiness-details" data-disclosure="open-by-path">
          <summary>${ui('Open by relative path')}</summary>
          <p>${ui('Use a known checkpoint below the configured models directory when it is not in the discovery list.')}</p>
          <p>${ui('Models folder')} <code>${folder}</code></p>
          <form class="model-picker" data-form="open-path">
            <label>${ui('Path relative to the models directory')}<input name="relative_path" data-field="relativePath" value="${esc(state.fields.relativePath)}" placeholder="team/model-checkpoint" required></label>
            <button type="button" data-action="check-model-path">${ui('Check requirements')}</button>
            <button class="primary" type="submit">${ui('Open this path')}</button>
          </form>
          <div id="relative-path-preview">${state.pathError?`<div class="callout warning" role="alert"><p>${esc(displayError(state.pathError))}</p></div>`:''}
            ${state.pathPreview?readinessCard(state.pathPreview,true):''}</div>
        </details>
        <details class="readiness-details" data-disclosure="file-help">
          <summary>${ui('Which files can I open?')}</summary>
          <p>${ui('Single or sharded SafeTensors checkpoints can be inspected. Model execution also needs a supported local causal language model configuration and tokenizer. Use Check requirements to see what is available for a checkpoint.')}</p>
          <p>${ui('Use Model library to download from Hugging Face. Convert supported GGUF and packed formats to a separate floating-point copy first. Custom remote code is disabled.')}</p>
        </details>
      </div>
    </div>
  </section>`;
}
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
  if(state.manualApplied?.refreshWarning)return ui('Refresh needed');
  if(!model?.edits)return ui('Original values');
  return hasUnexportedChanges()?ui('{n} unexported',{n:count(model.edits)}):ui('Exported r{n}',{n:model.revision});
}
function historyButtons() {
  return ['undo','redo'].map(key=>{
    const label=key==='undo'?ui('Undo'):ui('Redo');
    const disabled=state.manualApplied?.refreshWarning||!state.server.model['can_'+key];
    return `<button class="small" data-action="${key}" ${disabled?'disabled':''}
      title="${disabled?(key==='undo'?ui('No edit available to undo'):ui('No edit available to redo')):(key==='undo'?ui('Undo the latest edit'):ui('Redo the latest edit'))}">${icon(key)}${label}</button>`;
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
    <svg role="img" aria-label="${ui('Current {rows} by {cols} weight window, scaled by magnitude',{rows,cols})}"
      viewBox="0 0 ${cols*10} ${rows*10}">${cells}</svg>
    <figcaption><code>${esc(state.tensor)}</code>${ui('{rows} × {cols} window',{rows,cols})}</figcaption>
  </figure>`;
}
function taskCards() {
  const edited=state.server.model.edits>0,available=operationAvailable('inference');
  const tasks=[
    ['influence','search',ui('Find influential weights'),available?
      ui('Start with an answer. See which weights change it.'):ui('Search past measurements or check model requirements.')],
    ['compare','graph',edited?ui('Compare your edits'):ui('Measure a baseline'),available?
      ui('See original and current answers side by side.'):ui('Check what this model needs to generate answers.')],
    ['edit','target',ui('Guide an edit with examples'),available?
      ui('Choose what to improve and which answers to preserve.'):ui('Review the requirements for a measured proposal.')]
  ];
  return `<section class="task-grid" aria-label="${esc(ui('Model tasks'))}">
    <div class="task-card primary-task">
      <div class="start-copy">
        <h2>${available?ui('Which weight changes the next word?'):ui('Explore weights')}</h2>
        <p>${available?ui('Choose a sentence, adjust one value, then compare the two answers.'):ui('Inspect the matrix or map how each weight affects a set of answers.')}</p>
        ${available?'<button class="primary ws-cta" data-action="tab" data-tab="studio">'+icon('sliders')+ui('Open weight studio')+'</button>':''}
        <div class="start-weight-actions"><button class="${available?'':'primary'}" data-action="tab" data-tab="explorer">${icon('grid')}${edited?ui('Continue editing'):ui('Inspect weights')}</button>
          <button data-action="tab" data-tab="atlas">${icon('layers')}${ui('Weight atlas')}</button></div>
      </div>${state.view?.values?.[0]?.length?`<button class="matrix-shortcut" data-action="tab" data-tab="explorer" aria-label="${esc(ui('View this matrix'))}">${tensorPreview()}</button>`:''}
    </div>
    ${tasks.map(([tab,i,label,description])=>`<button class="task-card next-task" data-action="tab" data-tab="${tab}">
      ${icon(i)}<span><strong>${label}</strong><span>${description}</span></span>${icon('chevron')}</button>`).join('')}
  </section>`;
}
function executionHelp(model) {
  const blockers=compatibilityReport()?.blockers||[];
  const first=blockers[0];
  const sizeHint=blockers.some(issue=>issue.code==='parameter_limit') && Number.isSafeInteger(model.parameters);
  return `<div class="info-note"><p>${esc((first && issueText(first))||ui('Open model readiness to see what is missing for inference.'))}</p>
    ${sizeHint?`<p>${ui('If memory permits, restart with this additional option')} <code>--max-runtime-parameters ${model.parameters}</code></p>`:''}</div>`;
}
function startView() {
  const model=state.server.model,execution=compatibilityReport()?.execution_check;
  const passed=execution?.status==='passed'&&execution.checked_revision===model.revision;
  const runnable=operationAvailable('inference');
  return `<div class="workspace-overview">
    <div><h1>${esc(model.name)}</h1><p>${ui('{n} stored values in {t} tensors',{n:count(model.parameters),t:count(state.tensors.length)})} · ${bytes(model.bytes)} · ${ui('Revision {n}',{n:model.revision})}</p></div>
    <button class="status-link" data-action="readiness">${icon(runnable?'cpu':'info')}${passed?ui('Execution verified'):runnable?ui('Check execution'):ui('Inspection only')}${icon('chevron')}</button>
  </div>
  ${hasUnexportedChanges()?`<div class="edit-reminder">${icon('clock')}<span>${saveStatus()}</span>
    <button data-action="tab" data-tab="history">${ui('Review the changes')}${icon('arrow')}</button></div>`:''}
  ${!runnable?executionHelp(model):''}
  ${taskCards()}
  <details class="start-model-details" data-disclosure="start-model-readiness">
    <summary>${ui('Model readiness and execution checks')}</summary>${readinessCard()}${research.checkView()}
  </details>${modelPicker()}`;
}
function demoDiagram() {
  // An illustration of the built-in exercise. Only Studio displays measured probabilities.
  const cells = Array.from({length:77},(_,i)=>{
    const x=(i%11)*11+12, y=Math.floor(i/11)*11+14;
    const intensity=(2+(i*17+i*i*7)%13)/22;
    return `<rect x="${x}" y="${y}" width="8" height="8" rx="1.5" opacity="${intensity}"/>`;
  }).join('');
  return `<div class="demo-diagram" aria-hidden="true">
    <div class="demo-pair"><span>${ui('Before')}</span><span>${ui('Trial')}</span></div>
    <div class="demo-answer"><b>4</b>${icon('arrow')}<b>6</b></div>
    <svg viewBox="0 0 240 104" fill="none"><g fill="currentColor">${cells}</g>
      <g stroke="var(--positive)" stroke-width="1.6">
        <rect x="87" y="44" width="12" height="12" rx="3" fill="var(--positive)"/>
        <path d="M99 50H145C173 50 174 19 200 19H224"/>
        <circle cx="224" cy="19" r="4" fill="var(--positive)"/>
      </g>
      <path d="M99 50H145C173 50 174 79 200 79H224" stroke="currentColor" stroke-width="1.5" stroke-dasharray="4 4"/>
      <circle cx="224" cy="79" r="4" fill="currentColor"/>
    </svg>
  </div>`;
}
function emptyView() {
  return `<div class="welcome-start">
    <section class="demo-launch">
      <div class="demo-copy">
        <h1>${ui('Start with one weight')}</h1>
        <p>${ui('In this demo, change the answer from 4 to 6. You can undo the edit.')}</p>
        <button class="primary" data-action="demo">${icon('play')}${ui('Try the demo')}</button>
        <p class="caption">${ui('A tiny model trains locally. No download or key required.')}</p>
      </div>
      ${demoDiagram()}
    </section>
    ${modelPicker()}
    <section class="model-sources" aria-label="${esc(ui('More ways to open a model'))}">
      <button data-action="tab" data-tab="library" data-source="hub">${icon('search')}${ui('Find a model on Hugging Face')}${icon('chevron')}</button>
      <button data-action="tab" data-tab="convert">${icon('layers')}${ui('Convert a quantized model')}${icon('chevron')}</button>
    </section></div>`;
}

const screens = [
  ['start','home','Start','Open a model or try the local demo.'],
  ['library','folder','Model library','Find, download and manage Hugging Face models.'],
  ['convert','convert','Convert models','Prepare an editable copy of a GGUF or quantized checkpoint.'],
  ['studio','sliders','Weight studio','Choose a sentence, adjust one value, then compare the two answers.'],
  ['explorer','grid','Weights','Choose a component, preview a change, then compare the model.'],
  ['atlas','layers','Weight atlas','Search a full scan by behavior, layer or exact coordinate.'],
  ['influence','search','Influence map','Find a weight from an answer, or see what changes when you adjust a weight.'],
  ['compare','graph','Compare effects','Evaluate original and edited weights on the same examples.'],
  ['edit','target','Guided edit','Define a goal, preserve examples, and review a measured proposal.'],
  ['research','flask','Advanced tools','Choose a specific research question and keep its supporting evidence.'],
  ['experiments','records','Saved results','Measurements remain linked to their model and revision.'],
  ['history','clock','Export and history','Review reversible edits and save a separate checkpoint.']
];
function destinations() {
  return screens.filter(([id])=>state.server.model || ['start','library','convert','experiments'].includes(id))
    .map(([id,icon,key,hint])=>({id,icon,key,label:ui(key),hint:ui(hint)}));
}
const analysisKinds=[['sensitivity','Sensitivity'],['evaluate','Evaluation'],['rank','Find candidates'],['ablate','Ablation'],['decompose','SVD'],['optimize','Constrained editing'],['predict','Generation'],['activations','Activations']];
function searchableDestinations(typed) {
  const items=destinations();
  if(!typed || !state.server.model) return items;
  const ta=intl.translator('atlas');
  items.push({id:'atlas', hash:'#atlas-exact', icon:'layers', key:'Exact analysis', label:ta('Exact analysis'),
    hint:ta('Choose specific weights to measure directly and search the measured effects.')});
  for(const [kind,key] of analysisKinds) {
    items.push({id:'analysis',kind,key,label:tw(key),icon:'graph',hint:ui('Weight experiments')});
  }
  for(const tool of research.searchableTools()) {
    const compare=['benchmark','evaluation_suite','multiple_choice'].includes(tool.kind);
    const id=compare?'compare':tool.kind==='guarded_optimize'?'edit':'research';
    items.push({...tool,id,icon:compare?'graph':'flask'});
  }
  return items;
}
const routes=window.NWLRoutes({state,setTab,action:fn=>action(th('Processing…'),fn)});
const finder=window.NWLFind({state,icon,esc,entries:searchableDestinations,visit:item=>{
  state.menu=false;
  action(th('Processing…'),async()=>{
    if(item.weight)return openWeight(item.weight);
    if(item.tensor) {
      await loadView(true,{tensor:item.tensor});
      state.results={};state.resultMeta={};state.query='';
      await setTab('explorer');
      focusWeightCell();
      return;
    }
    if(item.kind && item.id==='analysis') state.analysis=item.kind;
    else if(item.kind) {
      research.select(item.kind);
      const picker=$('.tool-picker');
      if(picker) picker.open=false;
      state.disclosures['tool-picker']=false;
    }
    await setTab(item.id,item.hash);
  });
}});
function navigation(nav,tensorVisible) {
  const model=state.server.model;
  const link=item=>{
    const active=state.tab===item.id || (state.tab==='analysis' && item.id==='explorer');
    return `<button class="nav-button ${active?'active':''}" data-action="tab" data-tab="${item.id}"
      aria-current="${active?'page':'false'}">${icon(item.icon)}${item.label}</button>`;
  };
  const mac=/Mac|iPhone|iPad/.test(navigator.platform);
  const section=(name,items)=>`<div class="nav-group"><div class="nav-section">${name}</div>${items.map(link).join('')}</div>`;
  return `<aside class="sidebar" id="navigation" aria-label="${esc(ui('Workspace navigation'))}">
    <a class="brand" href="#" data-action="home"><span class="brand-mark">${brand}</span><span class="brand-name">Neural Weight Lab</span></a>
    <button class="ghost icon-button sidebar-close" data-action="menu" aria-label="${esc(ui('Close navigation menu'))}">${icon('cross')}</button>
    <nav class="side-nav" aria-label="${esc(ui('Main menu'))}">
      <button class="find-trigger" data-action="quick-find" aria-haspopup="dialog" aria-keyshortcuts="Control+k Meta+k">
        ${icon('search')}${ui('Quick search')}<kbd>${mac?'⌘ K':'Ctrl K'}</kbd>
      </button>
      ${section(ui('Models'),nav.slice(0,3))}
      ${model?`${section(ui('Workspace'),nav.slice(3,5))}
        <details class="more-nav" data-disclosure="more-nav">
          <summary>${icon('flask')}${ui('Experiments')}${icon('chevron')}</summary>
          ${nav.slice(5,-2).map(link).join('')}
        </details>`:''}
      ${section(ui('Results'),nav.slice(model?-2:-1))}
    </nav>
    <div class="tensor-navigation ${tensorVisible?'':'collapsed'}">
      <details class="sidebar-tensors" data-disclosure="sidebar-tensors">
        <summary>${ui('All checkpoint tensors')} <span class="tensor-count">${count(state.tensors.length)}</span></summary>
        <div class="search-wrap">${icon('search')}<input id="tensor-search" type="search" placeholder="${esc(ui('Find a tensor'))}" value="${esc(state.query)}" aria-label="${esc(ui('Search tensors'))}" autocomplete="off"></div>
        <div class="tensor-list" id="tensor-list">${tensorVisible?tensorList():''}</div>
      </details>
    </div>
    <div class="sidebar-footer"><span class="live-dot"></span>${ui('Local server')}<span class="version">v${esc(state.server.version)}</span></div>
  </aside>`;
}
function languagePicker() {
  const {locale, preference, languages}=intl;
  const label=ui('Language'), current=languages[locale];
  const option=(code,name,lang) =>
    `<option value="${code}" lang="${lang}" ${code===preference?'selected':''}>${esc(name)}</option>`;
  return `<label class="language-picker" title="${esc(label+' · '+current)}">
    ${icon('globe')}
    <span class="language-current" id="nwl-current-language" lang="${locale}">${esc(current)}</span>
    <span class="language-compact" aria-hidden="true">${locale.split('-')[0].toUpperCase()}</span>
    <span class="language-chevron" aria-hidden="true">${icon('chevron')}</span>
    <select id="nwl-language" aria-label="${esc(label)}" ${preference==='auto'?'aria-describedby="nwl-current-language"':''}>
      ${option('auto',ui('Automatic'),locale)}
      ${Object.keys(languages).map(code=>option(code,intl.optionLabel(code),locale==='en'?'en':code)).join('')}
    </select>
  </label>`;
}
document.addEventListener('change', event => {
  if (event.target.id !== 'nwl-language') return;
  const details = [...document.querySelectorAll('#main details:not([data-disclosure])')].map(node=>node.open);
  // The HTML parser discards one leading newline immediately after <textarea>.
  // Keep literal draft whitespace across this same-view rebuild.
  const multiline = [...document.querySelectorAll('#main textarea')].map(field=>field.value);
  intl.select(event.target.value);
  localizeTensorChoiceNote();
  render();
  const fields = document.querySelectorAll('#main textarea');
  if (fields.length === multiline.length) fields.forEach((field,i) => {
    if (multiline[i] === '\n' + field.value) field.value = multiline[i];
  });
  const restored = document.querySelectorAll('#main details:not([data-disclosure])');
  if (restored.length===details.length) restored.forEach((node,i)=>{node.open=details[i];});
  $('#nwl-language')?.focus({preventScroll:true});
});
function header(model) {
  const light=document.documentElement.dataset.theme==='light';
  const themeLabel=light?ui('Use dark theme'):ui('Use light theme');
  return `<header class="topbar">
    <button class="ghost icon-button menu-toggle" data-action="menu" aria-label="${esc(ui('Open navigation menu'))}" aria-controls="navigation" aria-expanded="${state.menu}">${icon('menu')}</button>
    <div class="breadcrumb">${icon('folder')}<span class="current" title="${esc(model?.name)}">${esc(model?.name||ui('No model open'))}</span>
      ${model?`<span class="badge neutral">r${model.revision}</span>`:''}</div>
    <div class="topbar-right">
      <button class="ghost icon-button mobile-find" data-action="quick-find" aria-haspopup="dialog" aria-label="${esc(ui('Quick search'))}">${icon('search')}</button>
      ${languagePicker()}
      ${model?`<button class="small ghost change-model" data-action="change-model" aria-label="${esc(ui('Change model'))}">${icon('refresh')}<span>${ui('Change model')}</span></button>
        <button class="small export-link ${hasUnexportedChanges()?'pending':''}" data-action="tab" data-tab="history" aria-label="${esc(ui('Export'))}">
          <span class="save-state">${saveStatus()}</span>${icon('down')}${ui('Export')}</button>`:''}
      <button class="ghost icon-button" data-action="theme" title="${esc(themeLabel)}" aria-label="${esc(themeLabel)}">${icon(light?'moon':'sun')}</button>
    </div>
  </header>`;
}
function pageContent(page) {
  if(state.tab==='library')return library.view();
  if(state.tab==='convert')return converter.view();
  if(!state.server.model&&state.tab!=='experiments')return emptyView();
  if(state.tab==='start')return startView();
  if(state.tab==='studio')return studio.view();
  const actions=state.tab==='explorer'?`${historyButtons()}<button class="primary small" data-action="tab" data-tab="compare">${ui('Compare effects')}${icon('arrow')}</button>`:
    state.tab==='experiments'?`<button class="small" data-action="download-experiments" ${state.experiments.length?'':'disabled'}>${icon('down')}${ui('Download history')}</button><button class="small" data-action="refresh-experiments">${icon('refresh')}${ui('Refresh')}</button>`:'';
  const views={
    explorer:()=>`<details class="checkpoint-details" data-disclosure="checkpoint-details"><summary>${ui('Checkpoint details')}</summary>${modelSummary()}</details>`+explorer(),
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
    const label=(theme==='light'?ui('Use dark theme'):ui('Use light theme'));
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
  $(selector).querySelectorAll('details[data-disclosure]').forEach(node=>{if(Object.hasOwn(state.disclosures,node.dataset.disclosure))node.open=state.disclosures[node.dataset.disclosure];});
  pane.bind();
  restoreFocus(focused);
}
function render() {
  if(!state.server||!$('#app'))return;
  const focused=focusSnapshot();
  state.disclosures ||= {};
  document.querySelectorAll('details[data-disclosure]').forEach(node=>{state.disclosures[node.dataset.disclosure]=node.open;});
  const m=state.server.model;
  const nav=destinations();
  const destination=nav.find(item=>item.id===state.tab);
  const page=state.tab==='analysis' ? [ui('Weight experiments'),ui('Measure the effects of a selected weight or tensor.')]
    : [state.tab==='explorer'?ui('Experts and weights'):destination?.label,destination?.hint];
  localizeShell();
  document.title=(destination?.label || page[0] || ui('Start'))+' · Neural Weight Lab';
  const tensorVisible=['explorer','analysis','edit'].includes(state.tab);
  $('#app').innerHTML=`<div class="shell ${state.menu?'menu-open':''}">
    ${navigation(nav,tensorVisible)}
    <div class="workspace">${header(m)}
      <main id="main" tabindex="-1">
        ${state.lastError?`<div class="callout warning workspace-error" role="alert"><div><strong>${ui('Action interrupted')}</strong>
          <p>${esc(displayError(state.lastError))}</p>${state.staleContext?`<button data-action="reload-workspace">${ui('Reload current workspace')}</button>`:''}</div>
          <button class="small ghost" data-action="dismiss-error" aria-label="${esc(ui('Dismiss error'))}">${icon('cross')}</button></div>`:''}
        ${pageContent(page)}
        ${m&& !['library','convert'].includes(state.tab)?`<div class="evidence-footer">${icon('shield')}<span>${ui('Measurements cover the tested inputs and model revision only.')}</span></div>`:''}
      </main>
    </div></div>${assistant.view()}`;
  $('#nwl-language').value=intl.preference;
  if(state.menu)$('.workspace').inert=true;
  document.querySelectorAll('details[data-disclosure]').forEach(node=>{if(Object.hasOwn(state.disclosures,node.dataset.disclosure))node.open=state.disclosures[node.dataset.disclosure];});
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
  routes.sync();
  restoreFocus(focused);
}
function modelOptions(){return `<option value="">${ui('Select a checkpoint')}</option>${state.models.filter(m=>m.kind!=='gguf').map(m=>`<option value="${esc(m.path)}" ${m.path===state.modelPath?'selected':''}>${esc(m.path===m.name||!m.name?m.path:m.name+" · "+m.path)}</option>`).join('')}`;}

function componentLabel(component){return ({down:tw("Output weights"),up:tw("Input expansion"),gate:tw("Input gate")})[component?.id]||component?.label||tw("Weight component");}
function componentDescription(component){return ({down:tw("Combines the expert’s intermediate values into its output."),up:tw("Projects incoming values into the expert’s intermediate dimension."),gate:tw("The internal gate projection used in this expert’s feed-forward computation.")})[component?.id]||'';}
function weightLayerLabel(layer){return layer?.index!=null?tw("Layer {n}",{n:layer.index}):layer?.label||tw("Layer");}
function weightExpertLabel(expert){
  if(expert?.kind==='shared'||expert?.id==='shared')return tw("Shared expert");
  return expert?.index!=null?tw("Expert {n}",{n:expert.index}):expert?.label||tw("Expert");
}
function currentTargetLabel(){const context=expertContext();return context?`${weightLayerLabel(context.layer)} → ${weightExpertLabel(context.expert)} → ${componentLabel(context.component)}`:state.tensor||tw("Choose a weight tensor");}
function tensorPicker(){
  const choices=tensorChoices().items;
  return `<div class="weight-tensor-picker">${tensorSearchControl('weights')}<label>${esc(tw("Weight tensor"))}
    <select data-tensor-picker aria-label="${esc(tw("Choose a weight tensor"))}" ${choices.length?'':'disabled'}>
      ${choices.length?choices.map(t=>`<option value="${esc(t.name)}" ${t.name===state.tensor?'selected':''}>${esc(t.name)} · ${esc(t.shape?.join(' × ')||tw("scalar"))}${t.editable===false?` · ${esc(tw("read-only"))}`:''}</option>`).join(''):`<option value="">${esc(tw("No matching weight tensors"))}</option>`}
    </select></label>${tensorChoiceSummary()}</div>`;
}
function weightExpertMessage(catalog,error){
  const message=String(catalog?.message||error||'');
  if(!message)return tw("Expert metadata is unavailable. Choose a checkpoint tensor to inspect its values.");
  const disagreement=/^Config and expert tensors disagree \((\d+) missing, (\d+) unexpected\)\. Open a complete native checkpoint\.$/.exec(message);
  if(disagreement)return tw("Config and expert tensors disagree ({missing} missing, {extra} unexpected). Open a complete native checkpoint.",
    {missing:disagreement[1],extra:disagreement[2]});
  const missingInteger=/^Expert layout requires a valid integer ([a-zA-Z_]+) in config\.json\.$/.exec(message);
  if(missingInteger)return tw("Expert layout requires a valid integer {key} in config.json.",{key:missingInteger[1]});
  const diagnostic="Expert metadata is unavailable: ";
  if(message.startsWith(diagnostic))return tw("Expert metadata is unavailable: {detail}",{detail:message.slice(diagnostic.length)});
  return tw(message);
}
function expertBrowser(){
  const catalog=state.expertCatalog,context=expertContext(),layers=catalog?.layers||[];
  const supported=catalog?.status==='supported'&&layers.length;
  const dense=catalog?.status==='no_experts';
  const tensor=state.tensors.find(t=>t.name===state.tensor);
  const badge=supported?"MoE experts":dense?"Dense model":"Checkpoint tensors";
  return `<section class="panel weight-browser" id="expert-browser" aria-labelledby="weight-browser-heading">
    <div class="panel-head"><h2 id="weight-browser-heading">${esc(tw("1. Choose weights"))}</h2><span class="badge neutral">${esc(tw(badge))}</span></div>
    <div class="panel-body">
      ${supported?`<div class="expert-selectors">
        <label>${esc(tw("Layer"))}<select id="expert-layer" data-expert-level="layer" aria-label="${esc(tw("Layer"))}">
          <option value="" ${context?'':'selected'} disabled>${esc(tw("Choose a layer"))}</option>
          ${layers.map(layer=>`<option value="${layer.index}" ${context?.layer.index===layer.index?'selected':''}>${esc(weightLayerLabel(layer))}</option>`).join('')}
        </select></label>
        <label>${esc(tw("Expert"))}<select id="expert-choice" data-expert-level="expert" aria-label="${esc(tw("Expert"))}" ${context?'':'disabled'}>
          ${context?context.layer.experts.map(expert=>`<option value="${esc(expert.id)}" ${expert.id===context.expert.id?'selected':''}>${esc(weightExpertLabel(expert))}</option>`).join(''):`<option>${esc(tw("Choose a layer first"))}</option>`}
        </select></label>
        <label>${esc(tw("Component"))}<select id="expert-component" data-expert-level="component" aria-label="${esc(tw("Component"))}" ${context?'':'disabled'}>
          ${context?context.expert.components.map(component=>`<option value="${esc(component.id)}" ${component.id===context.component.id?'selected':''}>${esc(componentLabel(component))}${component.editable===false?` · ${esc(tw("read-only"))}`:''}</option>`).join(''):`<option>${esc(tw("Choose an expert first"))}</option>`}
        </select></label>
      </div>
      <p class="component-description">${esc(context?componentDescription(context.component):tw("Choose a layer to browse its experts, or keep the tensor selected below."))}</p>`
      :`<div class="weight-source-selection">${tensorPicker()}
        ${dense?'':`<p class="component-description">${esc(weightExpertMessage(catalog,state.expertError))}</p>`}
        ${state.expertError?`<button class="small" data-action="refresh-experts">${esc(tw("Retry expert discovery"))}</button>`:''}</div>`}
      <div class="weight-source-options">
        ${supported?`<details class="weight-details" data-disclosure="browse-all-tensors"><summary>${esc(tw("Browse all checkpoint tensors"))}</summary>${tensorPicker()}</details>`:''}
        ${tensor?`<details class="weight-details" data-disclosure="component-metadata"><summary>${esc(tw("Exact checkpoint name, shape and storage"))}</summary>
          <dl class="component-metadata">
            <dt>${esc(tw("Tensor"))}</dt><dd><code>${esc(tensor.name)}</code></dd>
            <dt>${esc(tw("Shape"))}</dt><dd>${esc(tensor.shape?.join(' × ')||tw("scalar"))}</dd>
            <dt>${esc(tw("Storage"))}</dt><dd>${esc(tensor.dtype)} · ${esc(tw("{n} values",{n:count(tensor.count??tensor.shape?.reduce((a,c)=>a*c,1))}))}</dd>
            ${context?`<dt>${esc(tw("Projection"))}</dt><dd>${esc(componentLabel(context.component))} · ${esc(context.component.id)}</dd>`:''}
          </dl>
          ${supported?`<p class="hint">${esc(tw("Expert numbers are checkpoint identities. Their names and weight sizes do not identify an ability."))}</p>`:''}
        </details>`:''}
      </div>
    </div>
  </section>`;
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
  if(!String(text).trim()||!Number.isFinite(Number(text)))throw new Error(tw("Enter a finite number for the requested change."));
  if(!state.view||!state.selection)throw new Error(tw("Read and select a weight before previewing a change."));
  const request={session_id:state.server.session_id,revision:state.server.model.revision,tensor:state.tensor,scope:draft.scope,operation:draft.scope==='cell'?'set':'scale',value:draft.scope==='cell'?Number(text):1+Number(text)/100};
  return draft.scope==='cell'?{...request,indices:state.selection.indices.slice()}:{...request,row:state.row,col:state.col,rows:state.view.values.length,cols:state.view.values[0]?.length||0};
}
function manualDescription(){
  const draft=manualEditDraft();
  if(draft.scope==='cell')return tw("Set only W[{indices}] to the requested value. The server will show its stored value before you apply it.",{indices:state.selection?.indices.join(', ')});
  const percentage=Number(draft.percent);
  return String(draft.percent).trim()&&Number.isFinite(percentage)?tw("Multiply each displayed value by {factor}. This changes this window of weights; it does not measure expert behavior.",{factor:Number((1+percentage/100).toPrecision(12))}):tw("Enter the percentage change to preview.");
}
function activeWeightPreview(){
  const record=state.manualPreview;
  return record&&record.signature===manualSignature()?record:null;
}
function manualPreviewView(){
  const record=activeWeightPreview();
  if(!record)return '';
  const p=record.result,samples=p.samples||[],shown=samples.slice(0,3);
  return `<section class="weight-preview" aria-label="${esc(tw("Weight change preview"))}"><div class="preview-heading"><h3 id="weight-preview-heading" tabindex="-1">${esc(tw("Review the stored change"))}</h3><span class="badge">${esc(p.dtype)}</span></div><p class="preview-not-saved">${esc(tw("Preview only. No edits applied."))}</p><p><strong>${esc(tw("{n} of {total} values will change.",{n:count(p.changed),total:count(p.count)}))}</strong> ${esc(tw("{n} requested values round to the storage format.",{n:count(p.rounding_count)}))}</p><p class="preview-scope">${esc(currentTargetLabel())}<br>${esc(p.scope==='cell'?tw("Weight [{indices}]",{indices:p.request.indices.join(', ')}):tw("Rows {row}–{rowEnd} · Columns {col}–{colEnd}",{row:p.bounds.row,rowEnd:p.bounds.row+p.bounds.rows-1,col:p.bounds.col,colEnd:p.bounds.col+p.bounds.cols-1}))} · ${esc(tw("revision {n}",{n:p.revision}))}</p>

  <p class="hint preview-sample-label">${esc(tw(shown.length===1?"Showing {n} sample value":"Showing {n} sample values",{n:count(shown.length)}))}</p><div class="table-wrap"><table class="preview-table"><thead><tr><th>${esc(tw("Weight"))}</th><th>${esc(tw("Current"))}</th><th>${esc(tw("Stored after"))}</th></tr></thead><tbody>${shown.map(sample=>`<tr><td class="mono">[${esc(sample.indices.join(', '))}]</td><td><code>${esc(sample.before)}</code></td><td><code>${esc(sample.after)}</code></td></tr>`).join('')}</tbody></table></div>
  <div class="preview-actions"><button class="${p.changed>0?'primary':''}" data-action="weight-apply" ${p.changed>0?'':'disabled'}>${esc(p.changed>0?tw(p.scope==='cell'?"Apply to {n} selected value":"Apply to {n} displayed values",{n:count(p.count)}):tw("No stored values would change"))}</button><button class="ghost" data-action="clear-weight-preview">${esc(tw("Cancel preview"))}</button></div>
  <details class="weight-details" data-disclosure="preview-requested-values"><summary>${esc(tw("All {n} exact sample values and rounding",{n:count(samples.length)}))}</summary><p class="hint">${samples.length<p.count?esc(tw("These samples come from the {n} values in the stated scope.",{n:count(p.count)}))+' ':''}${esc(tw("The server calculates stored values using the checkpoint’s storage format."))}</p><div class="table-wrap"><table class="preview-details-table"><thead><tr><th>${esc(tw("Weight"))}</th><th>${esc(tw("Current"))}</th><th>${esc(tw("Requested"))}</th><th>${esc(tw("Stored after"))}</th></tr></thead><tbody>${samples.map(sample=>`<tr><td>[${esc(sample.indices.join(', '))}]</td><td><code>${esc(sample.before)}</code></td><td><code>${esc(sample.requested)}</code></td><td><code>${esc(sample.after)}</code></td></tr>`).join('')}</tbody></table></div></details></section>`;
}
function updateManualPreview(){
  const preview=$('#manual-preview');
  if(preview)preview.innerHTML=manualPreviewView();
  $('[data-weight-preview-submit]')?.classList.toggle('primary',!activeWeightPreview()?.result.changed);
  const description=$('#manual-change-description');
  if(description)description.textContent=manualDescription();
}
function manualPanel(){
  const draft=manualEditDraft(),values=state.view.values;
  const cols=values[0]?.length||0,visible=values.length*cols;
  const tensor=state.tensors.find(t=>t.name===state.tensor),total=tensor?.count??state.view.shape?.reduce((a,c)=>a*c,1)??visible;
  const applied=state.manualApplied?.session===state.server.session_id&&state.manualApplied?.revision===state.server.model.revision?state.manualApplied:null;
  const readyToApply=activeWeightPreview()?.result.changed>0;
  const cell=draft.scope==='cell',readonly=!editable();
  const range=cell?tw("Weight [{indices}]",{indices:state.selection.indices.join(', ')}):tw("Rows {row}–{rowEnd} · Columns {col}–{colEnd}",{row:state.row,rowEnd:state.row+values.length-1,col:state.col,colEnd:state.col+cols-1});
  const amount=cell?tw("1 selected value of {total} in this component",{total:count(total)}):tw("{n} displayed values of {total} in this component",{n:count(visible),total:count(total)});
  return `<section class="panel manual-controls" id="weight-edit-panel" aria-label="${esc(tw("Adjust weights"))}">
    <div class="panel-head"><h2 id="adjust-weights" tabindex="-1">${esc(tw("3. Preview a weight change"))}</h2></div>
    <div class="panel-body">
      ${readonly?`<p class="callout warning">${esc(tw("This storage type is read-only. Select an editable component to change its values."))}</p>`:''}
      <form data-form="weight-preview" class="form-stack">
        <fieldset class="manual-scope"><legend>${esc(tw("What should change?"))}</legend><div>
          <button type="button" data-action="manual-scope" data-scope="window" class="${cell?'':'active'}" aria-pressed="${!cell}">${esc(tw("Displayed window ({n})",{n:count(visible)}))}</button>
          <button type="button" data-action="manual-scope" data-scope="cell" class="${cell?'active':''}" aria-pressed="${cell}">${esc(tw("One selected weight"))}</button>
        </div></fieldset>
        <div class="manual-target"><strong>${esc(currentTargetLabel())}</strong><span>${esc(range)}</span><span>${esc(amount)}</span></div>
        ${cell?`<div class="value-pair">
          <div><div class="label">${esc(tw("Original"))}</div><div class="value mono">${esc(state.selection.original??tw("Non-finite"))}</div></div>
          <div><div class="label">${esc(tw("Current"))}</div><div class="value mono">${esc(state.selection.value??tw("Non-finite"))}</div></div>
        </div><label>${esc(tw("Requested weight value"))}<input type="number" step="any" name="cellValue" data-manual-field="cellValue" value="${esc(draft.cellValue)}" aria-describedby="manual-change-description" required ${readonly?'disabled':''}></label>`
        :`<label>${esc(tw("Change by (%)"))}<input type="number" step="any" name="percent" data-manual-field="percent" value="${esc(draft.percent)}" aria-describedby="manual-change-description" required ${readonly?'disabled':''}></label>
        <div class="percent-presets" role="group" aria-label="${esc(tw("Percentage presets"))}">
          ${[-10,-5,-1,1,5,10].map(percent=>`<button type="button" data-action="manual-percent" data-percent="${percent}" aria-pressed="${draft.percent===String(percent)}" class="${draft.percent===String(percent)?'active':''}" ${readonly?'disabled':''}>${percent>0?'+':''}${percent}%</button>`).join('')}
        </div>`}
        <p class="hint" id="manual-change-description">${esc(manualDescription())}</p>
        <button type="submit" data-weight-preview-submit class="${readyToApply?'':'primary'}" ${readonly?'disabled':''}>${icon('sliders')}${esc(tw("Preview change"))}</button>
      </form>
      <div id="manual-preview" aria-live="polite">${manualPreviewView()}</div>
      ${applied?`<div class="manual-applied" role="status"><strong>${esc(tw("Applied {n} stored value changes.",{n:count(applied.changes)}))}</strong>
        <p>${esc(applied.target)} · ${esc(tw("revision {n}",{n:applied.revision}))}</p>
        <div class="inline-actions">
          <button data-action="undo" data-session-id="${esc(applied.session)}" data-revision="${applied.revision}">${icon('undo')}${esc(tw("Undo this change"))}</button>
          <button data-action="tab" data-tab="compare">${esc(tw("Compare effects"))}${icon('arrow')}</button>
        </div>
      </div>`:''}
      <p class="compare-scope-note">${esc(tw("Compare effects measures all current edits in this model, including changes made earlier in this session."))}</p>
    </div>
  </section>`;
}
function matrixDimensions(){
  return state.view.matrix_shape || [state.view.values.length, state.view.values[0].length];
}
function focusWeightCell(){
  const cell = $('.cell.selected');
  cell?.focus({preventScroll:true});
  cell?.scrollIntoView?.({block:'nearest',inline:'nearest'});
}
async function navigateToWeight(row, col, direct=false){
  const scalar = direct || manualEditDraft().scope==='cell';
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
  selectCell(row - state.row, col - state.col, false);
  if(scalar && manualEditDraft().scope!=='cell'){
    manualEditDraft().scope='cell';
    clearManualPreview();
  }
  render();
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
  else action(tw("Reading the requested weight…"),() => navigateToWeight(row,col));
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
    <div class="weight-coordinate-fields"><label for="weight-coordinate">${esc(tw("Weight indices"))}</label><input
      id="weight-coordinate" name="coordinate" type="text" placeholder="${example}" value="${esc(draft.value)}"
      maxlength="512" autocapitalize="off" autocomplete="off" spellcheck="false"
      aria-invalid="${Boolean(draft.error)}" aria-describedby="weight-coordinate-help weight-coordinate-error">
    <button type="submit">${esc(tw("Go to weight"))}</button></div>
    <p class="caption" id="weight-coordinate-help">${esc(tw(shape.length===1?"Enter {n} zero-based index.":"Enter {n} zero-based indices separated by commas.",{n:count(shape.length)}))}</p>
    <p class="caption" id="weight-coordinate-error" role="alert" ${draft.error?'':'hidden'}>${esc(weightCoordinateErrorText(draft.error))}</p>
  </form>`;
}
function weightCoordinateError(key,params){
  return Object.assign(new Error(tw(key,params)),{translationKey:key,translationParams:params});
}
function weightCoordinateErrorText(error){
  return error?.translationKey?tw(error.translationKey,error.translationParams):error?.message||error||'';
}
function parseWeightCoordinate(text,shape){
  const cleaned = text.replace(/^(?:w\s*)?\[([^\]]*)\]$/i,'$1');
  const entries = cleaned.split(',').map(value => value.trim());
  if(entries.length !== shape.length || entries.some(entry => !/^\d+$/.test(entry)))
    throw weightCoordinateError(shape.length===1?"Enter {n} zero-based integer index.":"Enter {n} zero-based integer indices separated by commas.",{n:shape.length});
  const indices = entries.map(Number);
  for(let axis=0;axis<indices.length;axis++){
    if(!Number.isSafeInteger(indices[axis]) || indices[axis] >= shape[axis])
      throw weightCoordinateError("Index {axis} must be between 0 and {max}.",{axis:axis+1,max:count(shape[axis]-1)});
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
    draft.error = error;
    const feedback = $('#weight-coordinate-error');
    feedback.hidden = false;
    feedback.textContent = weightCoordinateErrorText(draft.error);
    input.setAttribute('aria-invalid','true');
    input.focus();
    return;
  }
  draft.error = '';
  action(tw("Reading the requested weight…"),() => navigateToWeight(position.row,position.col,true));
});
function selectedWeightSummary(selection, view){
  const row=selection.row-view.row,col=selection.col-view.col;
  const original=view.original_values?.[row]?view.original_values[row][col]:selection.value;
  const modified=original!==selection.value;
  return `<section class="selected-weight-summary" aria-labelledby="selected-weight-heading">
    <div class="selected-weight-heading">
      <div><h3 id="selected-weight-heading">${esc(tw("Selected weight"))}</h3><code>W[${esc(selection.indices.join(', '))}]</code></div>
      ${modified?`<span class="badge neutral">${esc(tw("Edited"))}</span>`:''}
    </div>
    <dl class="selected-weight-values">
      <div><dt>${esc(tw("Current"))}</dt><dd><code>${esc(selection.value??tw("Non-finite"))}</code></dd></div>
      ${modified?`<div><dt>${esc(tw("Original"))}</dt><dd><code>${esc(original??tw("Non-finite"))}</code></dd></div>`:''}
    </dl>
    <div class="selected-weight-actions">
      <button type="button" class="small selected-weight-edit" data-edit-selected-weight aria-controls="weight-edit-panel" ${editable()?'':'disabled'}>${icon('sliders')}${esc(tw("Edit this weight"))}</button>
      <button type="button" class="small" data-action="studio-coordinate">${icon('flask')}${esc(tw("Try in studio"))}</button>
      <button type="button" class="small ghost" data-action="atlas-coordinate">${icon('layers')}${esc(tw("View in atlas"))}</button>
      <button type="button" class="small ghost" data-action="inspect-impact">${icon('search')}${esc(tw("Measure influence"))}</button>
    </div>
  </section>`;
}
document.addEventListener('click',event=>{
  if(!event.target.closest?.('[data-edit-selected-weight]')||state.busy||!editable())return;
  event.stopImmediatePropagation();
  const draft=manualEditDraft();
  if(draft.scope!=='cell'){draft.scope='cell';clearManualPreview();render();}
  const field=$('[data-manual-field="cellValue"]');
  field?.focus({preventScroll:true});
  field?.scrollIntoView?.({block:'center',inline:'nearest'});
});
function explorer(){
  if(state.manualApplied?.refreshWarning){
    const applied=state.manualApplied;
    return `<section class="panel manual-applied" role="status" data-session-id="${esc(applied.session)}" data-revision="${applied.revision}"><div class="panel-head"><h2>${esc(tw("Change applied"))}</h2></div><div class="panel-body"><p><strong>${esc(tw("{n} stored value changes",{n:count(applied.changes)}))}</strong> · ${esc(tw("revision {n}",{n:applied.revision}))}</p><p>${esc(applied.target)}</p><p class="callout warning">${esc(applied.refreshWarning)}</p><div class="inline-actions">${applied.reopenRequired?'':`<button class="primary" data-action="refresh-manual-applied">${esc(tw("Refresh current weights"))}</button>`}<button data-action="tab" data-tab="start">${esc(tw("Choose a checkpoint"))}</button></div></div></section>`;
  }
  if(!state.view)return expertBrowser()+`<div class="panel"><div class="history-empty">${esc(tw("Choose a component above to read its weights."))}</div></div>`;
  const v=state.view,selected=state.selection,values=v.values||[],ncols=values[0]?.length||0;
  if(!values.length||!ncols)return expertBrowser()+`<section class="panel empty-weight-view"><div class="history-empty"><h2>${esc(tw("This tensor has no weight values."))}</h2><p>${esc(tw("Choose another component above to inspect or change its weights."))}</p></div></section>`;
  const windowDraft=editorDraft('window'),transformDraft=editorDraft('transform');
  const dims=matrixDimensions(),stats=v.stats||{};
  const max=Math.max(Math.abs(stats.min ?? 0),Math.abs(stats.max ?? 0));
  const headers = Array.from({length:ncols},(_,col) =>
    `<span class="matrix-label ${state.col+col===selected.col?'current-axis':''}" role="columnheader" aria-colindex="${state.col+col+2}">${state.col+col}</span>`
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
      const exactValue = value ?? tw("Non-finite");
      return `<div class="matrix-gridcell" role="gridcell" aria-colindex="${col+2}" aria-selected="${current}">
        <button class="cell ${current?'selected':''} ${changed?'changed':''}" data-sign="${sign}"
          style="--weight-intensity:${intensity}%" tabindex="${current?0:-1}"
          data-action="cell" data-row="${visibleRow}" data-col="${visibleCol}"
          title="W[${index}] = ${esc(exactValue)}${changed?` (${esc(tw("modified"))})`:''}"
          aria-label="${esc(tw("Weight {index}: {value}",{index:index||tw("scalar"),value:exactValue}))}" aria-pressed="${current}">${state.numeric?esc(number(value,3)):''}</button>
      </div>`;
    });
    return `<div class="matrix-row" role="row" aria-rowindex="${row+2}"><span class="matrix-label row ${row===selected.row?'current-axis':''}" role="rowheader" aria-colindex="1">${row}</span>${cells.join('')}</div>`;
  });
  const lastRow = state.row + values.length - 1;
  const lastCol = state.col + ncols - 1;
  const rowHeaderWidth = Math.max(3,String(lastRow).length+1);
  return `${expertBrowser()}<div class="explorer-grid manual-workspace"><section class="panel manual-matrix">
  <div class="panel-head"><div><h2>${esc(tw("2. Inspect weights"))}</h2>
  <div class="tensor-title">${esc(expertContext()?componentLabel(expertContext().component):v.name)}</div>
  <div class="tensor-meta"><span class="badge">${esc(v.shape?.length?v.shape.join(' × '):tw("scalar"))}</span><span class="badge">${esc(v.dtype)}</span></div></div>
  <div class="inspect-options"><button class="small jump-to-adjust" data-action="jump-to-adjust">${esc(tw("Edit settings"))} ${icon('sliders')}</button>
  <div class="toggle-group" role="group" aria-label="${esc(tw("Weight display mode"))}">
    <button class="${state.numeric?'':'active'}" data-action="display" data-mode="heatmap" aria-label="${esc(tw("Show heatmap"))}" aria-pressed="${!state.numeric}">${esc(tw("Heatmap"))}</button>
    <button class="${state.numeric?'active':''}" data-action="display" data-mode="numeric" aria-label="${esc(tw("Show numeric matrix"))}" aria-pressed="${state.numeric}">${esc(tw("Numbers"))}</button>
  </div></div></div>
  ${selectedWeightSummary(selected,v)}
  <div class="weight-matrix-tools">${weightCoordinateForm(v.shape)}</div>
  <div class="matrix-wrapper"><div class="matrix ${state.numeric?'numeric':''}"
    style="grid-template-columns:${rowHeaderWidth}ch repeat(${ncols}, minmax(${state.numeric?'13ch':'var(--gap-8)'}, 1fr))"
    role="grid" aria-label="${esc(tw("Actual weight matrix"))}" aria-rowcount="${dims[0]+1}" aria-colcount="${dims[1]+1}"
    aria-describedby="weight-keyboard-hint">
    <div class="matrix-row" role="row" aria-rowindex="1"><span class="matrix-label" role="columnheader" aria-colindex="1" aria-label="${esc(tw("Row index"))}"></span>${headers.join('')}</div>
    ${matrixRows.join('')}
  </div></div>
  <div class="matrix-caption">
    <details class="weight-details weight-keyboard-help" data-disclosure="weight-keyboard">
      <summary>${esc(tw("Keyboard navigation"))}</summary>
      <p id="weight-keyboard-hint">${esc(tw("Arrow keys move between weights. Home and End go to the row edges. Page Up and Page Down move by a window."))}${v.shape.length>2?' '+esc(tw("Matrix rows combine the leading tensor dimensions.")):''}</p>
    </details>
    ${!state.numeric&&max>0?`<span class="legend" role="img" aria-label="${esc(tw("Weight color scale"))}"><span>−${number(max,2)}</span><span class="legend-scale" aria-hidden="true"></span><span>+${number(max,2)}</span></span>`:''}
  </div>
  <div class="page-controls matrix-nav"><span class="mono">${esc(tw("Rows {from}–{to} of {total}",{from:count(state.row),to:count(lastRow),total:count(dims[0])}))}<br>${esc(tw("Columns {from}–{to} of {total}",{from:count(state.col),to:count(lastCol),total:count(dims[1])}))}</span>
  <div class="page-control-group" role="group" aria-label="${esc(tw("Page through the matrix"))}">
  <button class="small ghost" data-action="page" data-axis="row" data-step="-1" ${state.row===0?'disabled':''}>${esc(tw("Previous rows"))}</button>
  <button class="small ghost" data-action="page" data-axis="row" data-step="1" ${lastRow+1>=dims[0]?'disabled':''}>${esc(tw("Next rows"))}</button>
  <button class="small ghost" data-action="page" data-axis="col" data-step="-1" ${state.col===0?'disabled':''}>${esc(tw("Previous columns"))}</button>
  <button class="small ghost" data-action="page" data-axis="col" data-step="1" ${lastCol+1>=dims[1]?'disabled':''}>${esc(tw("Next columns"))}</button>
  </div></div>
  <details class="weight-details matrix-address" data-disclosure="matrix-address"><summary>${esc(tw("Set window start"))}</summary><form class="matrix-toolbar" data-form="window"><div class="matrix-coordinates"><label>${esc(tw("Row"))} <input type="number" name="row" data-editor-field="row" value="${esc(windowDraft.row)}" min="0" max="${Math.max(0,dims[0]-1)}" aria-label="${esc(tw("Starting row"))}" required></label><label>${esc(tw("Column"))} <input type="number" name="col" data-editor-field="col" value="${esc(windowDraft.col)}" min="0" max="${Math.max(0,dims[1]-1)}" aria-label="${esc(tw("Starting column"))}" required></label><button type="submit">${esc(tw("Show window"))}</button></div><span class="caption mono">${esc(tw("{rows} × {cols} window",{rows:values.length,cols:ncols}))}</span></form></details>
  <details class="weight-details matrix-statistics" data-disclosure="matrix-statistics"><summary>${esc(tw("Window statistics and color scale"))}</summary><div class="stats-grid">${[['MIN',stats.min],['MAX',stats.max],['MEAN',stats.mean],['STD',stats.std]].map(([label,val])=>`<div><div class="stat-label">${esc(tw(label))}</div><div class="stat-number">${number(val,5)}</div></div>`).join('')}</div><p class="caption">${esc(tw("Statistics scope: {scope} · Colors show relative magnitude within the current window.",{scope:tw(stats.scope||"Current window")}))}</p></details>
  </section>${manualPanel()}</div><details class="advanced-weight-tools" data-disclosure="advanced-weight-tools"><summary>${esc(tw("Advanced direct edits and weight analysis"))}</summary><p class="caption">${esc(tw("These controls apply immediately. Use Preview change above to review storage-rounded values first."))}</p><div class="right-stack">${editorPanel()}<section class="panel"><div class="panel-head"><h3>${icon('sliders')}${esc(tw("Edit the visible window"))}</h3></div><div class="panel-body"><form class="form-stack" data-form="transform"><label>${esc(tw("Operation"))}<select name="operation" data-editor-field="operation"><option value="scale" ${transformDraft.operation==='scale'?'selected':''}>${esc(tw("Scale · multiply values"))}</option><option value="add" ${transformDraft.operation==='add'?'selected':''}>${esc(tw("Add · offset values"))}</option><option value="zero" ${transformDraft.operation==='zero'?'selected':''}>${esc(tw("Zero · set values to 0"))}</option></select></label><label>${esc(tw("Operation value"))}<input name="value" data-editor-field="value" type="number" value="${esc(transformDraft.value)}" step="any" required></label><button type="submit" ${editable()?'':'disabled'}>${esc(tw("Apply to {n} displayed values",{n:values.length*ncols}))}</button></form><p class="hint">${esc(tw("Only the current window is changed. The edit is recorded as one undoable operation."))}</p></div></section><div class="callout">${icon('info')}<p>${esc(tw("Weight magnitude and color do not establish meaning or importance. Use {action} to measure effects on selected inputs.",{action:"{action}"})).replace("{action}",`<strong>${esc(tw("Analyze this weight"))}</strong>`)}</p></div></div></details>`;
}
function editable(){return state.tensors.find(t=>t.name===state.tensor)?.editable!==false;}
function editorPanel(){const s=state.selection;if(!s)return'';const draft=editorDraft('edit');return `<section class="panel"><div class="panel-head"><h3>${icon('target')}${esc(tw("Selected weight"))}</h3><span class="badge ${s.value!==s.original?'accent':''}">${esc(tw(s.value!==s.original?"MODIFIED":"ORIGINAL"))}</span></div><div class="panel-body"><div class="selection-index"><span class="muted">${esc(tw("PARAMETER INDEX"))}</span>W[${s.indices.join(', ')}]</div><div class="value-pair"><div><div class="label">${esc(tw("Original"))}</div><div class="value muted" title="${esc(s.original)}">${number(s.original,6)}</div></div><div><div class="label">${esc(tw("Current"))}</div><div class="value" title="${esc(s.value)}">${number(s.value,6)}</div></div></div><form class="form-stack" data-form="edit"><label>${esc(tw("New weight value"))}<input name="value" data-editor-field="value" type="number" step="any" value="${esc(draft.value)}" required ${editable()?'':'disabled'} aria-label="${esc(tw("New weight value"))}"></label><button class="primary form-action" type="submit" ${editable()?'':'disabled'}>${icon('check')}${esc(tw("Apply edit"))}</button></form><button class="ghost form-action" data-action="analyze-selection">${icon('flask')}${esc(tw("Analyze this weight"))}</button><p class="hint">${esc(tw(editable()?"The applied value is rounded to the storage dtype.":"This dtype is read-only."))} ${esc(tw("Source files are unchanged."))}</p></div></section>`;}
function analysisView(){
  const runtime=state.server.runtime||{},available=runtime.available!==false;
  const kinds=analysisKinds;
  return `<div class="weight-analysis"><div class="weight-analysis-toolbar">
  <button type="button" class="small" data-action="tab" data-tab="explorer">${esc(tw("Back to weights"))}</button>
  <div class="run-context"><span class="badge ${available?'accent':'warn'}">${esc(tw(available?"RUNTIME READY":"RUNTIME UNAVAILABLE"))}</span><span>${esc(runtime.backend||tw("Unknown"))}</span><span class="dot-separator">·</span><span>r${state.server.model.revision??0}</span><span class="dot-separator">·</span><span>${esc(runtime.model_type||'')}</span></div></div>${!available?`<div class="callout warning mb">${icon('info')}<p>${esc(runtime.reason||tw("The execution backend is unavailable for this checkpoint. Check its dependencies and model configuration, or use the offline demo."))}</p></div>`:''}
  <div class="analysis-tabs" role="group" aria-label="${esc(tw("Analysis method"))}">${kinds.map(([id,label])=>`<button class="${state.analysis===id?'active':''}" data-action="analysis-tab" data-kind="${id}" aria-pressed="${state.analysis===id}">${esc(tw(label))}</button>`).join('')}</div>
  <div class="analysis-layout"><section class="panel"><div class="panel-head"><h2>${icon('flask')}${esc(tw("Experiment settings"))}</h2><span class="badge">${esc(window.NWLI18n?.locale==="en"?state.analysis.toUpperCase():tw(kinds.find(([id])=>id===state.analysis)?.[1]||state.analysis.toUpperCase()))}</span></div><div class="panel-body">${analysisForm(available)}</div></section><section class="panel analysis-result"><div class="panel-head"><h2>${icon('graph')}${esc(tw("Measured results"))}</h2>${state.results[state.analysis]?`<span class="badge ${resultStale(state.analysis)?'warn':'accent'}">${esc(tw(resultStale(state.analysis)?"PREVIOUS REVISION":"MEASURED"))} · r${state.resultMeta[state.analysis]?.revision??'?'}</span>`:`<span class="badge">${esc(tw("NOT RUN"))}</span>`}</div><div class="panel-body">${state.results[state.analysis]?resultView(state.analysis,state.results[state.analysis]):`<div class="result-placeholder">${icon('graph')}<h3>${esc(tw("No experiment results yet."))}</h3><p>${esc(tw("Review the settings and run an experiment."))}<br>${esc(tw("This panel displays actual server measurements only."))}</p></div>`}</div></section></div></div>`;
}
function selectedContext(){return `<div class="section-label">${esc(tw("SELECTED TENSOR"))}</div><div class="tensor-title mb">${esc(state.tensor||tw("Select a tensor"))}</div>${state.selection?`<div class="selection-index"><span class="muted">${esc(tw("PARAMETER INDEX"))}</span>W[${state.selection.indices.join(', ')}] <span class="muted" style="display:inline">= ${number(state.selection.value,6)}</span></div>`:''}`;}
function examplesField(key='examples',label='Evaluation data · JSON'){return `<label>${esc(tw(label))}<textarea name="${key}" data-field="${key}" rows="8" spellcheck="false" required>${esc(state.fields[key])}</textarea></label><p class="hint">${esc(tw("An array of prompt, target, and optional group fields. Measures mean target-token log probability."))}</p>`;}
function analysisForm(available){
  const kind=state.analysis,f=state.fields;let content='',tip='';
  if(kind==='sensitivity') {content=selectedContext()+`<label>${esc(tw("Input prompt"))}<textarea rows="2" name="prompt" data-field="prompt" required>${esc(f.prompt)}</textarea></label><label>${esc(tw("Target text to score"))}<input name="target" data-field="target" value="${esc(f.target)}" required></label><label>${esc(tw("Temporary change Δw"))}<input name="delta" type="number" step="any" data-field="delta" value="${esc(f.delta)}" required></label>`;tip=tw("Compare the first-order prediction ∂score/∂w × Δw with the measured score after editing. Temporary values are restored automatically.");}
  if(kind==='evaluate'){content=examplesField();tip=tw("The score is mean log probability of the specified target. It is not overall language or coding accuracy.");}
  if(kind==='rank'){content=selectedContext()+examplesField()+`<label>${esc(tw("Candidate count"))}<input name="topk" type="number" min="1" max="100" value="${esc(f.topk)}" data-field="topk"></label>`;tip=tw("Find coordinates with large gradients for the selected objective. A large gradient does not establish a unique meaning.");}
  if(kind==='ablate'){content=selectedContext()+examplesField()+`<div class="form-row"><label>${esc(tw("Ablation rows"))}<input name="ablateRows" type="number" min="1" max="64" value="${esc(f.ablateRows)}" data-field="ablateRows"></label><label>${esc(tw("Ablation columns"))}<input name="ablateCols" type="number" min="1" max="64" value="${esc(f.ablateCols)}" data-field="ablateCols"></label></div>`;tip=tw("Temporarily zero the specified region starting at the selected cell and compare scores. Edit history and source files are preserved.");}
  if(kind==='decompose'){content=selectedContext()+`<label>${esc(tw("Singular values to display"))}<input name="rank" type="number" min="1" max="32" value="${esc(f.rank)}" data-field="rank"></label>`;tip=tw("This is numerical singular value decomposition (SVD). Components are not established functional units, and this is not SAE/VPD semantic analysis.");}
  if(kind==='optimize'){content=selectedContext()+examplesField('examples','Target examples · JSON')+examplesField('preserve','Preservation examples · JSON')+`<label>${esc(tw("Edit step size"))}<input type="number" name="step" step="any" min="0.00000001" value="${esc(f.step)}" data-field="step"></label>`;tip=tw("Propose and measure an edit direction orthogonal to preservation-data gradients. This does not guarantee global capability preservation, and proposals are not applied automatically.");}
  if(kind==='activations'){content=`<label>${esc(tw("Input prompt"))}<textarea name="prompt" data-field="prompt" rows="6" required>${esc(f.prompt)}</textarea></label>`;tip=tw("Actual module activation statistics recorded for the selected input. Activation magnitude does not establish conceptual meaning or causal importance.");}
  if(kind==='predict'){content=`<label>${esc(tw("Input prompt"))}<textarea name="prompt" data-field="prompt" rows="6" required>${esc(f.prompt)}</textarea></label><label>${esc(tw("Maximum generated tokens"))}<input name="maxTokens" data-field="maxTokens" type="number" min="1" max="128" value="${esc(f.maxTokens)}"></label>`;tip=tw("Generate using the model with its current edits. Demo responses verify functionality and do not demonstrate general language ability.");}
  const canRun=(available||kind==='decompose')&&((kind==='evaluate'||kind==='predict'||kind==='activations')||state.tensor);
  return `<form class="form-stack" data-form="analysis">${content}<button class="primary form-action" type="submit" ${canRun?'':'disabled'}>${icon('play')}${esc(tw(kind==='optimize'?"Propose and measure edit":"Run experiment"))}</button></form><div class="info-note">${esc(tip)}</div>`;
}
function rawDetails(result){return `<details class="json-details"><summary>${esc(tw("View raw measurements"))}</summary><pre>${esc(JSON.stringify(result,null,2))}</pre></details>`;}
function resultStale(kind){const m=state.resultMeta[kind];return m && (m.revision!==state.server.model.revision||m.session!==state.server.session_id);}
function resultView(kind,r){
  let html='';
  if(kind==='sensitivity'){
    const pred=Number(r.predicted_change??0),actual=Number(r.actual_change??0),scale=Math.max(Math.abs(pred),Math.abs(actual),1e-12);
    html=`<div class="score-grid"><div class="score-card"><div class="label">${esc(tw("Gradient · ∂score / ∂w"))}</div><div class="value">${number(r.gradient)}</div></div><div class="score-card accent"><div class="label">${esc(tw("Observed score change"))}</div><div class="value">${signed(r.actual_change)}</div></div><div class="score-card"><div class="label">${esc(tw("Baseline score"))}</div><div class="value">${number(r.baseline_score,4)}</div></div><div class="score-card"><div class="label">${esc(tw("Score after edit"))}</div><div class="value">${number(r.edited_score,4)}</div></div></div><div class="comparison-chart">${[['First-order prediction',pred,false],['Observed change',actual,true]].map(([label,value,real])=>`<div class="bar-row"><span>${esc(tw(label))}</span><div class="bar-track"><div class="bar ${real?'real':''}" style="width:${Math.abs(value)/scale*48}%;left:${value>=0?50:50-Math.abs(value)/scale*48}%"></div></div><span class="bar-value">${signed(value)}</span></div>`).join('')}</div><div class="result-meta">${esc(tw("Absolute prediction error"))} <code>${number(r.absolute_error,7)}</code><br>${esc(tw("Requested Δw"))} <code>${number(r.delta,7)}</code> · ${esc(tw("Effective Δw"))} <code>${number(r.effective_delta??r.delta,7)}</code><br>${esc(tw("Score: {score} · Model r{n}",{score:r.score_name||tw("target token log probability"),n:r.revision??state.server.model.revision}))}</div><div class="callout neutral mt">${icon('info')}<p>${esc(tw("This is a local experiment for this input and change size. Other inputs and larger changes require separate validation."))}</p></div>`;
  }else if(kind==='evaluate'){
    html=`<div class="score-card accent"><div class="label">${esc(r.score_name||tw("Mean target log probability"))}</div><div class="value">${number(r.mean_score,5)}</div></div>`;
    const groups=Array.isArray(r.groups)?r.groups:Object.entries(r.groups||{}).map(([name,value])=>({group:name,...(typeof value==='object'?value:{mean_score:value})}));
    if(groups.length)html+=`<div class="table-wrap mt"><table><thead><tr><th>${esc(tw("GROUP"))}</th><th class="numeric">${esc(tw("SCORE"))}</th><th class="numeric">${esc(tw("EXAMPLES"))}</th></tr></thead><tbody>${groups.map(g=>`<tr><td>${esc(g.group||g.name)}</td><td class="numeric">${number(g.mean_score??g.score)}</td><td class="numeric">${count(g.count??g.examples??0)}</td></tr>`).join('')}</tbody></table></div>`;
    if(Array.isArray(r.examples))html+=`<div class="table-wrap mt"><table><thead><tr><th>${esc(tw("INPUT / TARGET"))}</th><th class="numeric">${esc(tw("SCORE"))}</th></tr></thead><tbody>${r.examples.map(e=>`<tr><td>${esc(e.prompt)}<br><span class="muted mono">→ ${esc(e.target)}</span></td><td class="numeric">${number(e.score??e.mean_score??e.log_prob)}</td></tr>`).join('')}</tbody></table></div>`;
    html+=`<p class="result-meta">${esc(tw("Compare revisions with the same data, tokenizer, and score definition. A higher mean score does not imply improvement on every example."))}</p>`;
  }else if(kind==='rank'){
    const candidates=r.candidates||[];
    html=`<p class="caption">${esc(tw("Objective-specific sensitivity ranking within the selected tensor. Select a candidate to test an actual intervention."))}</p><div class="table-wrap"><table><thead><tr><th>#</th><th>${esc(tw("INDEX"))}</th><th class="numeric">${esc(tw("GRADIENT"))}</th><th></th></tr></thead><tbody>${candidates.map((c,i)=>`<tr><td class="mono muted">${i+1}</td><td class="mono">[${esc(c.indices?.join(', '))}]</td><td class="numeric ${Number(c.gradient)>=0?'positive':'negative'}">${signed(c.gradient)}</td><td><button class="small" data-action="candidate" data-indices="${esc(JSON.stringify(c.indices))}">${esc(tw("Select"))}</button></td></tr>`).join('')}</tbody></table></div>`;
  }else if(kind==='ablate'){
    const score=v=>typeof v==='number'?v:v?.mean_score??v?.score;
    html=`<div class="score-grid"><div class="score-card"><div class="label">${esc(tw("Score before ablation"))}</div><div class="value">${number(score(r.baseline))}</div></div><div class="score-card"><div class="label">${esc(tw("Score after ablation"))}</div><div class="value">${number(score(r.modified))}</div></div></div><div class="score-card accent mt"><div class="label">${esc(tw("Observed change · modified − baseline"))}</div><div class="value">${signed(typeof r.difference==='number'?r.difference:score(r.modified)-score(r.baseline))}</div></div><p class="result-meta">${esc(tw("Measured effects of zero ablation. Reversing an ablation direction is not guaranteed to improve a capability."))}</p>`;
  }else if(kind==='decompose'){
    const values=r.singular_values||r.singularValues||[],total=r.explained_variance_ratio||r.energy_ratios||r.components?.map(c=>c.energy_fraction)||[];
    html=`<div class="callout warning">${icon('info')}<p>${esc(tw("Numerical decomposition results. The singular vectors have no verified function or semantic meaning."))}</p></div>${values.length?`<div class="table-wrap mt"><table><thead><tr><th>${esc(tw("COMPONENT"))}</th><th class="numeric">${esc(tw("SINGULAR VALUE"))}</th><th class="numeric">${esc(tw("ENERGY"))}</th></tr></thead><tbody>${values.map((v,i)=>`<tr><td class="mono">${i+1}</td><td class="numeric">${number(v)}</td><td class="numeric">${Number.isFinite(total[i])?(total[i]*100).toFixed(2)+'%':'—'}</td></tr>`).join('')}</tbody></table></div>`:''}`;
  }else if(kind==='optimize'){
    html=`<div class="callout neutral">${icon('info')}<p>${esc(tw("This proposal has not been applied to the checkpoint. Preservation scores are measurements on this evaluation data only."))}</p></div>`;
    const before=r.target_before??r.before?.target??r.baseline_target,after=r.target_after??r.after?.target??r.modified_target;
    if(before!==undefined)html+=`<div class="score-grid mt"><div class="score-card"><div class="label">${esc(tw("Target score · before"))}</div><div class="value">${number(typeof before==='number'?before:before?.mean_score)}</div></div><div class="score-card accent"><div class="label">${esc(tw("Target score · after"))}</div><div class="value">${number(typeof after==='number'?after:after?.mean_score)}</div></div></div>`;
    html+=`<div class="score-grid mt"><div class="score-card"><div class="label">${esc(tw("Preservation score change"))}</div><div class="value">${signed(r.preserve_change)}</div></div><div class="score-card"><div class="label">${esc(tw("Proposed weight count"))}</div><div class="value">${count(r.proposed_parameters??r.changes?.length)}</div></div></div><p class="result-meta">${esc(tw("Local projection and measurement of the edit direction. Applying {n} changes records one operation.",{n:count(r.changes?.length)}))}</p>${r.experiment_id?`<button class="primary form-action" data-action="apply-proposal" ${r.applied||resultStale('optimize')?'disabled':''}>${icon('check')}${esc(tw(r.applied?"Proposal applied":resultStale('optimize')?"Model changed · rerun experiment":"Apply measured edit proposal"))}</button>`:''}`;
  }else if(kind==='activations'){
    html=`<p class="caption">${esc(tw("Module outputs observed for the current input. See the raw result for the sampling scope."))}</p><div class="table-wrap"><table><thead><tr><th>${esc(tw("MODULE / SHAPE"))}</th><th class="numeric">${esc(tw("MEAN"))}</th><th class="numeric">${esc(tw("STD"))}</th><th class="numeric">${esc(tw("MIN / MAX"))}</th></tr></thead><tbody>${(r.activations||[]).map(a=>`<tr><td class="mono">${esc(a.module)}<br><span class="faint">${esc(a.shape?.join(' × '))}</span></td><td class="numeric">${number(a.mean,4)}</td><td class="numeric">${number(a.std,4)}</td><td class="numeric">${number(a.min,3)}<br>${number(a.max,3)}</td></tr>`).join('')}</tbody></table></div>`;
  }else if(kind==='predict'){
    html=`<div class="section-label">${esc(tw("MODEL OUTPUT"))}</div><div class="text-result">${esc(r.text??r.generated_text??'')}</div><p class="result-meta">${esc(r.backend||state.server.runtime?.backend||'')} · ${esc(tw("Current model r{n}",{n:r.revision??state.server.model.revision}))}</p>`;
  }
  return html+rawDetails(r);
}
function editHistoryLabel(entry) {
  const label = entry.label || entry.operation;
  if (!label) return th('Weight edit');
  const reviewed = /^(Set|Scale|Add|Zero) (.+) (cell|window) \(reviewed preview\)$/.exec(label);
  if (reviewed) {
    const [, operation, tensor, scope] = reviewed;
    const keys = {
      'Set cell': 'Set {tensor} cell (reviewed preview)',
      'Scale cell': 'Scale {tensor} cell (reviewed preview)',
      'Add cell': 'Add {tensor} cell (reviewed preview)',
      'Zero cell': 'Zero {tensor} cell (reviewed preview)',
      'Scale window': 'Scale {tensor} window (reviewed preview)',
      'Add window': 'Add {tensor} window (reviewed preview)',
      'Zero window': 'Zero {tensor} window (reviewed preview)'
    };
    const key = keys[operation + ' ' + scope];
    if (key) return th(key, {tensor});
  }
  const windowEdit = /^(Scale|Add|Zero) (.+) window (\[\d+, \d+\])$/.exec(label);
  if (windowEdit) {
    const [, operation, tensor, indices] = windowEdit;
    const key = {
      Scale: 'Scale {tensor} window {indices}', Add: 'Add {tensor} window {indices}', Zero: 'Zero {tensor} window {indices}'
    }[operation];
    return th(key, {tensor, indices});
  }
  const exact = /^Set (.+\[\d*(?:, \d+)*\])$/.exec(label);
  if (exact) return th('Set {coordinate}', {coordinate:exact[1]});
  return th(label);
}
function historyView(){
  const {model}=state.server;
  const pending=state.pendingPatch;
  const unsaved=hasUnexportedChanges();
  const rows=state.history.map((entry,index)=>{
    const active=entry.active!==false;
    const changed=typeof entry.changes==='number'?entry.changes:entry.changes?.length??entry.count??1;
    return `<li class="history-row ${active?'':'inactive'}">
      <span class="history-marker" aria-hidden="true">${index+1}</span><div>
        <div class="history-label">${esc(editHistoryLabel(entry))}</div>
        <div class="history-desc">${th(changed===1?'{n} value':'{n} values',{n:count(changed)})}${entry.created_at?' · '+esc(window.NWLI18n?.locale==='en'?time(entry.created_at):formatJournalDate(entry.created_at)):''}</div>
      </div><span class="badge ${active?'accent':''}">${th(active?'Applied':'Undone')}</span></li>`;
  }).reverse().join('');
  return `<div class="history-workspace">
  <section class="history-current panel" aria-label="${esc(th('Current model'))}">
    <div>
      <div class="caption">${th('Current model')}</div>
      <strong>${esc(model.name)}</strong>
    </div>
    <div class="history-context">
      <span class="badge neutral">${th('Revision {n}',{n:model.revision})}</span>
      <span class="badge ${unsaved?'warn':'neutral'}">${esc(saveStatus())}</span>
    </div>
  </section>
  <div class="history-layout">
    <div class="right-stack save-options">
      <section class="panel">
        <div class="panel-head"><h2>${icon('down')}${th('Save a checkpoint')}</h2></div>
        <div class="panel-body history-card-content">
          <p class="caption">${th('Save a full copy of the current revision. Reserve about {size} for its weights, plus space for model files.',{size:bytes(model.bytes)})}</p>
          <form class="form-stack" data-form="export">
            <label>${th('Export name')}<input name="exportName" data-field="exportName" value="${esc(state.fields.exportName)}" maxlength="96" required
              pattern="[A-Za-z0-9][A-Za-z0-9_.\\-]*" aria-describedby="export-guide"></label>
            <p class="caption" id="export-guide">${th('Start with a letter or number. You can also use underscores, hyphens and single dots.')}</p>
            <button type="submit" class="primary">${icon('down')}${th('Export checkpoint')}</button>
          </form>
          ${state.exportPath?`<div class="export-path" role="status">
            <strong>${icon('check')}${th('Saved revision {n}',{n:state.savedRevision})}</strong>
            <code>${esc(state.exportPath)}</code>
            ${state.savedRevision!==model.revision?`<p>${th('Export again to include newer edits.')}</p>`:''}</div>`:''}
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h2>${icon('code')}${th('Edit patch')}</h2><span class="badge">JSON</span></div>
        <div class="panel-body history-card-content">
          <p class="caption">${th('Save or restore edited values. A patch requires the original checkpoint.')}</p>
          <div class="export-actions">
            <button data-action="download-patch">${icon('down')}${th('Download patch')}</button>
            <button data-action="import-patch">${icon('up')}${th('Choose patch')}</button>
            <input class="file-input" type="file" id="patch-file" accept="application/json,.json" aria-label="${esc(th('Edit patch JSON file'))}">
          </div>
          ${pending?`<section class="patch-review" aria-labelledby="patch-review-heading">
            <h3 id="patch-review-heading">${th('Review import')}</h3>
            <p><strong>${esc(pending.name)}</strong> · ${th(pending.patch.edits.length===1?'{n} entry':'{n} entries',{n:count(pending.patch.edits.length)})}</p>
            <p class="caption">${esc(th('Apply to {model} at revision {n}.',{model:model.name,n:model.revision}))} ${th('The server will check the source and reject conflicts before applying any edits.')}</p>
            <div class="export-actions"><button class="primary" data-action="apply-patch">${th('Check and apply')}</button>
            <button data-action="cancel-patch">${th('Cancel')}</button></div></section>`:''}
        </div>
      </section>
    </div>
    <section class="panel">
      <div class="panel-head"><h2>${icon('clock')}${th('Edit history')}</h2><div class="inline-actions">${historyButtons()}</div></div>
      ${rows?`<ol class="history-list">${rows}</ol>`:`<div class="history-empty"><p>${th('No edits in this session.')}</p>
        <button data-action="tab" data-tab="explorer">${th('Inspect weights')}</button></div>`}
    </section>
  </div>
  </div>`;
}
function suggestExportName(){
  return `edited-checkpoint-r${state.server.model?.revision??0}`;
}
function goToModelPicker(){
  const input=$('#model-select')?.closest('[hidden]') ? $('[data-disclosure="open-by-path"] summary') : $('#model-select');
  input?.focus({preventScroll:true});
  input?.closest('.model-switcher')?.scrollIntoView?.({block:'start'});
}
function followRoute(){
  $('#main')?.focus({preventScroll:true});
  if(window.scrollY)window.scrollTo(0,0);
}
function handleNavigationKeys(event){
  if(!state.menu||event.key!=='Tab'||document.querySelector('dialog[open]'))return;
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
  atlas_exact:'atlas exact', atlas_exact_search:'atlas exact search', atlas_dose:'atlas dose', atlas_roles:'atlas roles',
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
let journalDateLocale;
let journalDateFormat;
const journalPageSize = 40;
const journalPreviewLimit = 80000;
let journalShown = journalPageSize;
let journalEntries = [];
const loadingJournalRecords = new WeakSet();

function experimentTitle(kind) {
  return Object.hasOwn(experimentKindLabels,kind)?th(experimentKindLabels[kind]):
    kind?String(kind).replaceAll('_',' '):th('Experiment');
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

function formatJournalDate(value) {
  const date = Date.parse(value);
  if (!Number.isFinite(date)) return th('Date unavailable');
  const locale = intl.locale;
  if (journalDateLocale !== locale) {
    journalDateFormat = new Intl.DateTimeFormat(locale, {dateStyle:'medium', timeStyle:'short'});
    journalDateLocale = locale;
  }
  return journalDateFormat.format(date);
}

function experimentCard({record,index,title,revision}) {
  const {id,kind,created_at:created,checkpoint,session_id:session,app_version:version,weight_snapshot_sha256:snapshot} = record;
  const currentSession = Boolean(session && session === state.server?.session_id);
  const currentRevision = currentSession && revision === state.server?.model?.revision;
  const scope = !currentSession ? 'Another session' : !Number.isInteger(revision) ? 'Current session' :
    currentRevision ? 'Current revision' : 'Earlier revision';
  const stamped = formatJournalDate(created);
  const metricLabels = [['mean_score','Mean score'],['actual_change','Observed change'],['absolute_error','Prediction error']];
  const metrics = metricLabels.filter(([key]) => typeof record.result?.[key] === 'number');
  const key = String(id || `${kind}-${index}`);
  const cardKey = `experiment-${key}`;
  const rawKey = `experiment-json-${key}`;
  const provenanceKey = `experiment-provenance-${key}`;
  return `<details class="experiment-card" data-disclosure="${esc(cardKey)}" ${state.disclosures?.[cardKey]?'open':''}>
    <summary><div class="experiment-heading">
      <div class="experiment-title">${esc(title)}</div>
      <div class="experiment-time">
        <span>${esc(checkpoint || th('Checkpoint unavailable'))}</span>
        <time datetime="${esc(created)}" title="${esc(created)}">${esc(stamped)}</time>
      </div>
    </div><div class="experiment-context">
      ${session?`<span class="badge ${currentRevision?'accent':'neutral'}">${th(scope)}</span>`:''}
      <span class="badge neutral" aria-label="${esc(revision === '—'?th('Revision unavailable'):th('Revision {n}',{n:revision}))}">${revision === '—'?'—':`r${esc(revision)}`}</span>
    </div></summary>
    <div class="experiment-body">
      ${metrics.length?`<div class="result-metrics">${metrics.map(([name,label]) => `<div class="inline-metric">${th(label)}<strong>${number(record.result[name])}</strong></div>`).join('')}</div>`:''}
      <div class="experiment-actions">
        <a class="button small" data-journal-download href="/api/experiments/${esc(id)}?download=true" download>${icon('down')}${th('Download full record')}</a>
        ${/^[a-f0-9]{64}$/.test(snapshot||'')?`<button type="button" class="small" data-action="download-snapshot" data-snapshot="${esc(snapshot)}">${icon('down')}${th('Download weight patch')}</button>`:''}
      </div>
      <details class="experiment-record json-details" data-disclosure="${esc(rawKey)}" data-journal-record="${esc(id)}" ${state.disclosures?.[rawKey]?'open':''}>
        <summary>${th('View record JSON')}</summary><div data-journal-json></div>
      </details>
      <details class="experiment-provenance" data-disclosure="${esc(provenanceKey)}" ${state.disclosures?.[provenanceKey]?'open':''}>
        <summary>${th('Model and record details')}</summary>
        <dl class="experiment-meta">
          <div><dt>${th('Checkpoint')}</dt><dd>${esc(checkpoint||th('Unavailable'))}</dd></div>
          <div><dt>${th('Revision')}</dt><dd>${esc(revision)}</dd></div>
          <div><dt>${th('Session')}</dt><dd><code>${esc(session||th('Unavailable'))}</code></dd></div>
          <div><dt>${th('Record ID')}</dt><dd><code>${esc(id||th('Unavailable'))}</code></dd></div>
          ${version?`<div><dt>${th('App version')}</dt><dd>${esc(version)}</dd></div>`:''}
          ${snapshot?`<div><dt>${th('Weight snapshot SHA-256')}</dt><dd><code>${esc(snapshot)}</code></dd></div>`:''}
        </dl>
      </details>
    </div>
  </details>`;
}

function journalStatus(matches) {
  return matches.length
    ? th('Showing {shown} of {total} matching records',{shown:count(Math.min(journalShown,matches.length)),total:count(matches.length)})
    : th('No matching records');
}

function journalHasFilters() {
  return Boolean(journalFilters.query || journalFilters.scope !== 'all' || journalFilters.kind);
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
  $('#journal-clear').hidden = !journalHasFilters();
  $('#journal-empty').hidden = matches.length > 0;
  $('#journal-more').hidden = journalShown >= matches.length;
}

function experimentsView() {
  if (!state.experiments.length) return `<section class="panel journal-empty-state">
    <h2>${th('No recorded experiments yet.')}</h2>
    <p class="caption">${th('Run an experiment to save its inputs, model revision and results here.')}</p>
    <button class="primary" data-action="tab" data-tab="${state.server.model?'compare':'start'}">${th(state.server.model?'Compare effects':'Open a model')} ${icon('arrow')}</button>
  </section>`;
  journalEntries = state.experiments.slice()
    .sort((a,b) => String(b.created_at).localeCompare(String(a.created_at)))
    .map((record,index) => {
      const title = experimentTitle(record.kind);
      const revision = record.model_revision ?? record.result?.revision ?? '—';
      const relation = record.session_id && record.session_id === state.server?.session_id ? 'Current session' : 'Another session';
      const searchText = [title,experimentKindLabels[record.kind],record.kind,record.checkpoint,record.id,record.session_id,
        record.created_at,record.app_version,record.weight_snapshot_sha256,`r${revision}`,`revision ${revision}`,
        th('Revision {n}',{n:revision}),relation,th(relation)].join(' ').toLocaleLowerCase();
      return {record,index,title,revision,searchText};
    });
  const kinds = [...new Set(journalEntries.map(({record}) => record.kind).filter(kind => typeof kind === 'string'))]
    .sort((a,b) => experimentTitle(a).localeCompare(experimentTitle(b),intl.locale));
  if (!kinds.includes(journalFilters.kind)) journalFilters.kind = '';
  const matches = matchingExperiments();
  return `<div class="journal-workspace">
  <section class="panel journal-filters" aria-label="${esc(th('Filter saved results'))}">
    <label>${th('Search records')}<input id="journal-search" type="search" value="${esc(journalFilters.query)}" placeholder="${esc(th('Model, experiment, ID or revision'))}" autocomplete="off" aria-controls="journal-list"></label>
    <label>${th('Session')}<select id="journal-scope"><option value="all">${th('All sessions')}</option><option value="current" ${journalFilters.scope==='current'?'selected':''}>${th('Current session')}</option><option value="other" ${journalFilters.scope==='other'?'selected':''}>${th('Other sessions')}</option></select></label>
    <label>${th('Experiment type')}<select id="journal-kind"><option value="">${th('All types')}</option>${kinds.map(kind => `<option value="${esc(kind)}" ${kind===journalFilters.kind?'selected':''}>${esc(experimentTitle(kind))}</option>`).join('')}</select></label>
    <div class="journal-filter-status">
      <p class="journal-status" id="journal-status" role="status">${journalStatus(matches)}</p>
      <button type="button" class="small ghost" id="journal-clear" ${journalHasFilters()?'':'hidden'}>${th('Clear filters')}</button>
    </div>
  </section>
  <section id="journal-list" aria-label="${esc(th('Saved experiment records'))}">${matches.slice(0,journalShown).map(experimentCard).join('')}</section>
  <section class="panel journal-empty-state journal-empty" id="journal-empty" ${matches.length?'hidden':''}><h2>${th('No matching records')}</h2><p class="caption">${th('Change the search or clear the filters.')}</p></section>
  <button type="button" id="journal-more" ${matches.length<=journalShown?'hidden':''}>${th('Show more records')}</button>
  </div>`;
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
    if (details) {
      details.querySelector('summary')?.focus();
      void showJournalRecord(details);
    }
  }
});

async function showJournalRecord(details) {
  const content = details.querySelector('[data-journal-json]');
  const id = details.dataset.journalRecord;
  if (!/^[a-f0-9]{32}$/.test(id) || loadingJournalRecords.has(details)) return;
  loadingJournalRecords.add(details);
  content.innerHTML = `<p class="caption" role="status">${th('Loading record…')}</p>`;
  try {
    const record = await api(`/experiments/${id}`);
    if (!details.isConnected || !details.open) return;
    const json = JSON.stringify(record,null,2);
    content.replaceChildren();
    if (json.length > journalPreviewLimit) {
      const note = document.createElement('p');
      note.className = 'caption';
      note.textContent = th('This preview shows the beginning of a large report. Download the full record for all data.');
      content.append(note);
    }
    const pre = document.createElement('pre');
    pre.className = 'json-block';
    pre.tabIndex = 0;
    pre.setAttribute('aria-label',th('View record JSON'));
    pre.textContent = json.slice(0,journalPreviewLimit);
    content.append(pre);
  } catch (error) {
    if (!details.isConnected || !details.open) return;
    content.innerHTML = `<p class="caption" role="alert">${th('Could not load this record.')} ${esc(error.message)}</p>
      <button class="small" type="button" data-journal-retry>${th('Try again')}</button>`;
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
function localizeTensorChoiceNote() {
  const message=state.tensorChoiceNoteSource;
  if(!message){state.tensorChoiceNote='';return;}
  if(message.kind==='kept'){
    const target=currentTargetLabel();
    const {eligibility,limit}=message;
    if(eligibility.eligible){
      state.tensorChoiceNote=th('Keeping {target}.',{target});
      return;
    }
    const reason=eligibility.reason.startsWith(`${count(eligibility.count)} values exceeds the `)
      ?th('{size} values exceeds the {limit}-value gradient limit. It remains browsable; directional probes have separate limits.',{size:count(eligibility.count),limit:count(limit)})
      :th(eligibility.reason);
    state.tensorChoiceNote=th('Keeping {target}. {reason} Choose another tensor explicitly if you want a different target.',{target,reason});
    return;
  }
  state.tensorChoiceNote=th("Selected {tensor} because it fits the {n}-value gradient limit. This is a resource choice, not a claim about the tensor's meaning or usefulness.",message);
}
async function prepareEditTensor(){
  const limit=compatibilityReport()?.resources?.limits?.gradient_tensor_elements;
  if(state.expertCatalog?.status==='supported'&&state.expertCatalog.session_id===state.server?.session_id) {
    const eligibility=window.NWLWorkflow.gradientEligibility(state.tensors.find(t=>t.name===state.tensor),limit);
    state.tensorChoiceNoteSource={kind:'kept',eligibility,limit};
    localizeTensorChoiceNote();
    return;
  }
  const choice=window.NWLWorkflow.chooseGradientTensor(state.tensors,state.tensor,limit);
  state.tensorChoiceNoteSource=null;
  if(choice&&choice.name!==state.tensor){
    await loadView(true,{tensor:choice.name});
    state.tensorChoiceNoteSource={kind:'selected',tensor:choice.name,n:count(limit)};
  }
  localizeTensorChoiceNote();
}
async function setTab(tab,hash){
  if(tab==='atlas' && hash)atlas.setRoute(hash);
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
function parseExamples(key){
  let parsed;
  try{parsed=JSON.parse(state.fields[key]);}
  catch{throw new Error(th('Evaluation data is not valid JSON.'));}
  if(!Array.isArray(parsed)||!parsed.length)throw new Error(th('Provide at least one evaluation example.'));
  for(const e of parsed){
    if(!e||typeof e.prompt!=='string'||typeof e.target!=='string'||!e.target.length)
      throw new Error(th('Every example requires a string prompt and a nonempty string target.'));
  }
  return parsed;
}
async function runAnalysis(){
  const kind=state.analysis,f=state.fields;let payload;
  if(kind==='sensitivity'){if(!state.selection)throw new Error(th('Select a weight first.'));payload={prompt:f.prompt,target:f.target,tensor:state.tensor,indices:state.selection.indices,delta:Number(f.delta)};}
  else if(kind==='evaluate')payload={examples:parseExamples('examples')};
  else if(kind==='rank')payload={examples:parseExamples('examples'),tensor:state.tensor,top_k:Number(f.topk)};
  else if(kind==='ablate')payload={examples:parseExamples('examples'),tensor:state.tensor,row:state.selection?.row??0,col:state.selection?.col??0,rows:Number(f.ablateRows),cols:Number(f.ablateCols)};
  else if(kind==='decompose')payload={tensor:state.tensor,rank:Number(f.rank)};
  else if(kind==='optimize')payload={target_examples:parseExamples('examples'),preserve_examples:parseExamples('preserve'),tensor:state.tensor,step_size:Number(f.step),max_parameters:4096};
  else if(kind==='activations')payload={prompt:f.prompt};
  else if(kind==='predict')payload={prompt:f.prompt,max_new_tokens:Number(f.maxTokens)};
  state.results[kind]=await api('/'+kind,payload);state.resultMeta[kind]={revision:state.server.model.revision,session:state.server.session_id};render();toast(th('Measurement complete. Review the results and experiment history.'));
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
  if(event.target.closest('.skip-link')){event.preventDefault();$('#main')?.focus();return;}
  const button=event.target.closest('[data-action]');if(!button){if(state.menu&&(event.target.classList?.contains('shell')||event.target.closest('.workspace'))){state.menu=false;render();}return;}event.preventDefault();const act=button.dataset.action;
  if(act==='quick-find'){finder.open();return;}
  if(act.startsWith('research-')){research.handleAction(button);return;}
  if(act==='studio-coordinate' && state.selection){
    action(th('Opening weight studio…'),()=>openStudio({tensor:state.tensor,indices:state.selection.indices}));return;
  }
  if(act==='atlas-coordinate'){action(th('Looking up weight…'),async()=>{await atlas.pick();await setTab('atlas');});return;}
  if(act==='inspect-impact'){action(th('Opening influence map…'),async()=>{influence.pick();await setTab('influence');});return;}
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
  action(th(act==='demo'?'Preparing the offline demo…':act==='tensor'?'Reading the weight window…':'Processing…'),async()=>{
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
      toast(th('Verified patch. {n} values changed.',{n:count(result.changes)}));
    }
    else if(act==='analyze-selection'){state.analysis='sensitivity';await setTab('analysis');}
    else if(act==='tensor'){await loadView(true,{tensor:button.dataset.name});state.results={};state.resultMeta={};if(!['analysis','edit'].includes(state.tab))state.tab='explorer';state.menu=false;render();}
    else if(act==='refresh-experts'){await loadExperts();render();}
    else if(act==='weight-apply'){
      const preview=state.manualPreview;
      if(!preview||preview.signature!==manualSignature()||preview.result.session_id!==state.server.session_id||preview.result.revision!==state.server.model.revision)throw new Error(th('The target or settings changed. Preview the weight change again.'));
      let result;
      try{result=await api('/weight-apply',{...preview.result.request,preview_id:preview.result.preview_id});}
      catch(error){await recoverManualState();throw error;}
      const applied={session:preview.result.session_id,revision:result.revision,changes:result.changes,target:preview.target};
      if(result.state_refresh_required)showManualRefreshWarning(applied,th(result.warning||'The change succeeded, but model state could not be refreshed. Reopen the checkpoint before another change.'),true);
      else await refreshManualApplied(applied);
    }
    else if(act==='refresh-manual-applied'&&state.manualApplied)await refreshManualApplied(state.manualApplied);
    else if(act==='apply-proposal'){
      const result=state.results.optimize;
      if(!result?.experiment_id)throw new Error(th('Run an edit proposal first.'));
      const outcome=await api('/proposals/apply',{experiment_id:result.experiment_id});
      result.applied=true;
      state.server.model=outcome.model;
      toast(th(outcome.journal_warning
        ?'The edit was applied, but experiment journal persistence could not be confirmed. Export the patch to keep a copy.'
        :'Applied the measured edit proposal. You can undo this operation.'),Boolean(outcome.journal_warning));
      try{await refreshAfterEdit();}
      catch(error){render();throw new Error(th('The edit was applied, but the display could not be refreshed. Reconnect. {detail}',{detail:error.message}));}
    }
    else if(act==='undo'||act==='redo'){
      const context={session_id:button.dataset.sessionId??state.server.session_id,revision:Number(button.dataset.revision??state.server.model.revision)};
      try{await api('/'+act,context);}catch(error){await recoverManualState();throw error;}
      await refreshAfterEdit();toast(th(act==='undo'?'Undid the latest edit.':'Reapplied the edit.'));
    }
    else if(act==='page'){const axis=button.dataset.axis;await loadView(false,{[axis]:Math.max(0,state[axis]+Number(button.dataset.step)*(axis==='row'?state.rows:state.cols))});render();}
    else if(act==='refresh-models'){await loadModels();render();toast(th('{n} checkpoints found.',{n:state.models.length}));}
    else if(act==='refresh-compatibility'){state.compatibility=await api('/compatibility');render();}
    else if(act==='check-model'||act==='check-model-path'){const manual=act==='check-model-path',path=manual?state.fields.relativePath:state.modelPath;if(!path)throw new Error(th('Select a checkpoint or enter its relative path first.'));if(manual){state.pathPreview=null;state.pathError='';}else{state.modelPreview=null;state.modelCheckError='';}try{const result=(await api('/models/check',{path})).compatibility;if((manual?state.fields.relativePath:state.modelPath)===path){if(manual)state.pathPreview=result;else state.modelPreview=result;}}catch(error){if((manual?state.fields.relativePath:state.modelPath)===path){if(manual)state.pathError=error.message;else state.modelCheckError=error.message;}}render();}
    else if(act==='open-selected'){const path=$('#model-select')?.value;if(!path)throw new Error(th('Select a checkpoint to open.'));await openModel(path);}
    else if(act==='download-snapshot'){const id=button.dataset.snapshot;if(!/^[a-f0-9]{64}$/.test(id))throw new Error(th('Invalid snapshot identifier.'));await download('/snapshots/'+id,`weight-state-${id.slice(0,12)}.json`);}
    else if(act==='download-patch')await download('/patch?'+new URLSearchParams(workspaceContext()),`neural-weight-lab-r${state.server.model.revision}.patch.json`);
    else if(act==='download-experiments')await download('/experiments/export','neural-weight-lab-experiments.json');
    else if(act==='refresh-experiments'){state.experiments=(await api('/experiments?view=summary')).experiments||[];render();}
    else if(act==='candidate'){
      const indices=JSON.parse(button.dataset.indices);const shape=state.view.shape;let row=0;for(let i=0;i<indices.length-1;i++)row=row*shape[i]+indices[i];const col=indices.at(-1)??0;
      await loadView(false,{row:Math.floor(row/state.rows)*state.rows,col:Math.floor(col/state.cols)*state.cols});selectCell(row-state.row,col-state.col,false);state.analysis='sensitivity';render();toast(th('W[{indices}] selected.',{indices:indices.join(', ')}));
    }
  });
});
document.addEventListener('submit',event=>{
  const researchForm=event.target.closest('[data-research-form]');if(researchForm){event.preventDefault();research.submit(researchForm.dataset.researchForm);return;}
  const form=event.target.closest('[data-form]');if(!form)return;event.preventDefault();const data=new FormData(form),kind=form.dataset.form;
  action(th(kind==='analysis'?'Running the model and measuring effects…':kind==='export'?'Saving edits to a new checkpoint…':'Processing…'),async()=>{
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
    if(kind==='edit'){if(!state.selection)throw new Error(th('Select a weight.'));const value=Number(data.get('value'));if(!Number.isFinite(value))throw new Error(th('Enter a finite number.'));await api('/edit',{tensor:state.tensor,indices:state.selection.indices,value,...workspaceContext()});await refreshAfterEdit();toast(th('Updated the selected weight. Source files are preserved.'));}
    if(kind==='transform'){await api('/transform',{tensor:state.tensor,operation:data.get('operation'),value:Number(data.get('value')),row:state.row,col:state.col,rows:state.view.values.length,cols:state.view.values[0]?.length||0,...workspaceContext()});await refreshAfterEdit();toast(th('Applied the operation to the current window.'));}
    if(kind==='analysis')await runAnalysis();
    if(kind==='export'){
      const name=String(data.get('exportName')??state.fields.exportName);
      if(!/^[a-z0-9][a-z0-9_.-]{0,95}$/i.test(name)||name.includes('..'))
        throw new Error(th('Choose an export name of up to 96 characters without consecutive dots.'));
      const expected=workspaceContext();
      const result=await api('/export',{name,...expected});
      state.exportPath=result.path||result.destination||JSON.stringify(result);
      state.savedRevision=expected.revision;state.savedSession=expected.session_id;
      render();toast(th('Saved the new checkpoint.'));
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
    action(th('Reading the selected expert component…'),async()=>{
      clearManualPreview();
      const catalog=level==='layer'?await api('/experts?'+new URLSearchParams({layer:value})):null;
      if(catalog&&(catalog.session_id!==state.server.session_id||catalog.status!=='supported'))throw new Error(catalog.message||th('The model session changed. Reopen the checkpoint before selecting experts.'));
      const layer=level==='layer'?catalog.layers.find(item=>String(item.index)===value):context?.layer;
      const expert=level==='expert'?layer?.experts.find(item=>item.id===value):layer?.experts.find(item=>item.id===context?.expert.id)||layer?.experts[0];
      const component=level==='component'?expert?.components.find(item=>item.id===value):preferredComponent(expert,context?.component.id||'down');
      if(!component)throw new Error(th('Choose an available expert component.'));
      await loadView(true,{tensor:component.tensor});
      if(catalog)acceptExpertCatalog(catalog);
      state.results={};state.resultMeta={};render();
    });return;
  }
  if(event.target.hasAttribute('data-tensor-picker')){const tensor=event.target.value;event.target.value=state.tensor||'';action(th('Reading the selected component…'),async()=>{clearManualPreview();await loadView(true,{tensor});state.results={};state.resultMeta={};render();});return;}
  if(event.target.hasAttribute('data-edit-tensor')){const name=event.target.value;event.target.value=state.tensor||'';action(th('Reading the selected tensor…'),async()=>{await loadView(true,{tensor:name});render();});return;}
  if(event.target.id==='model-select'){state.modelPath=event.target.value;state.modelPreview=null;state.modelCheckError='';render();$('#model-select')?.focus();return;}
  if(event.target.id!=='patch-file')return;const file=event.target.files?.[0];if(!file)return;
  const expected=workspaceContext();
  event.target.value='';
  action(th('Reading the patch…'),async()=>{
    state.pendingPatch=null;
    if(file.size>10*1024*1024)throw new Error(th('Choose a patch file of 10 MiB or less.'));
    let patch;
    try{patch=JSON.parse(await file.text());}catch{throw new Error(th('Invalid patch JSON file.'));}
    if(!Array.isArray(patch?.edits))throw new Error(th('Choose a weight patch with an edits array.'));
    if(new Blob([JSON.stringify({patch,...expected})]).size>8*1024*1024)
      throw new Error(th('The patch exceeds the 8 MiB server request limit. Use a smaller patch.'));
    state.pendingPatch={patch,expected,name:file.name};render();
    $('[data-action="apply-patch"]')?.focus();
  });
});
document.addEventListener('keydown',event=>{if(document.querySelector('dialog[open]'))return;if(event.key==='Escape'&&state.menu){state.menu=false;render();$('.menu-toggle')?.focus();return;}handleWeightKeys(event);});
window.matchMedia?.('(max-width: 700px)')?.addEventListener?.('change',event=>{
  if(state.menu&&!event.matches){state.menu=false;render();}
});
let bootTimer=null, bootPending=false;
async function boot(){
  if(bootPending)return;
  bootPending=true;clearTimeout(bootTimer);
  try{
    await loadState();await loadModels();
    const initialTab=routes.initial();
    if(state.server.exact_running){
      state.tab='atlas';
      atlas.resumeExact();
      render();
      bootTimer=setTimeout(boot,3000);
      return;
    }
    if(state.server.model){state.fields.exportName=suggestExportName();research.configureModel();await loadTensors();await loadExperts();state.tensor=initialTensor();await loadView(true);}
    if (['start','library','convert','studio'].includes(initialTab)) {
      state.tab=initialTab;
      render();
    } else await setTab(initialTab,window.location.hash);
    if(state.tab==='studio' && intl.example) await studio.startExample();
  }catch(error){
    if(error.status===409){
      try{
        state.server=await api('/session');
        const response=await api('/jobs');
        const active=response.jobs.filter(job=>['queued','running'].includes(job.status));
        $('#app').innerHTML=`<div class="error-screen"><div class="page-kicker">${ui('RESEARCH IN PROGRESS')}</div><h1>${ui('An experiment is running on the model.')}</h1><p>${ui('The workspace will open automatically when the job finishes. You can also cancel the running job.')}</p>${active.map(job=>`<p>${esc(job.kind)} · ${job.status==='running'?ui('Running'):ui('Queued')} <button data-boot-cancel="${esc(job.id)}" ${job.cancel_requested?'disabled':''}>${job.cancel_requested?ui('Cancellation requested'):ui('Cancel job')}</button></p>`).join('')}<button class="primary" id="retry-boot">${ui('Check again')}</button></div>`;
        $('#retry-boot').onclick=boot;
        document.querySelectorAll('[data-boot-cancel]').forEach(button=>{button.onclick=async()=>{
          button.disabled=true;
          try{await api('/jobs/'+button.dataset.bootCancel+'/cancel',{});toast(ui('Cancellation requested. It takes effect after the current computation reaches a safe stopping point.'));}
          catch(cancelError){toast(cancelError.message,true);button.disabled=false;}
          await boot();
        };});
        bootTimer=setTimeout(boot,1000);
        return;
      }catch(sessionError){error=sessionError;}
    }
    $('#app').innerHTML=`<div class="error-screen"><div class="page-kicker">${ui('CONNECTION REQUIRED')}</div><h1>${ui('Could not connect to the local server.')}</h1><p>${esc(displayError(error.message))}</p><p>${ui('Check that the Neural Weight Lab server is running, then reconnect.')}</p><button class="primary" id="retry-boot">${ui('Reconnect')}</button></div>`;
    $('#retry-boot').onclick=boot;
  }finally{bootPending=false;}
}
boot();
