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
const time = value => { try { return new Date(value).toLocaleString('ko-KR', {month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}); } catch { return String(value); } };
const defaults = [{prompt:'hello',target:' world',group:'sample'},{prompt:'good',target:' morning',group:'sample'}];
const state = {
  server:null, models:[], tensors:[], tensor:null, view:null, selection:null,
  tab:'explorer', analysis:'sensitivity', query:'', numeric:false, row:0,col:0,rows:16,cols:16,
  history:[],experiments:[],results:{},resultMeta:{},busy:false,menu:false,exportPath:'',
  fields:{prompt:'hello',target:' world',delta:'0.01',examples:JSON.stringify(defaults,null,2),preserve:JSON.stringify([{prompt:'good',target:' morning',group:'preserve'}],null,2),step:'0.01',rank:'6',topk:'12',exportName:'edited-checkpoint',maxTokens:'32',ablateRows:'1',ablateCols:'1'}
};
const research = window.NWLResearch({api,state,esc,number,toast,render,refreshAfterEdit,runAction:action});
function toast(message, error = false) {
  const node = document.createElement('div'); node.className = 'toast' + (error ? ' error' : '');
  node.textContent = message;
  const close = document.createElement('button'); close.className='close-toast';close.setAttribute('aria-label','알림 닫기');close.textContent='×';close.onclick=()=>node.remove();node.append(close);
  $('#toast-region').append(node);setTimeout(()=>node.remove(), error?15000:7500);
}
async function api(path, data) {
  const options = {headers:{'Accept':'application/json'}};
  if (data !== undefined) {options.method='POST';options.headers['Content-Type']='application/json';options.headers['X-NWL-Token']=state.server?.token || '';options.body=JSON.stringify(data);}
  const response = await fetch('/api'+path, options);
  let result;try {result=await response.json();} catch {throw new Error(`서버가 읽을 수 없는 응답을 반환했습니다 (${response.status}).`);}
  if (!response.ok) {
    const detail = typeof result.detail === 'string' ? result.detail : result.detail ? JSON.stringify(result.detail) : result.error || `요청 실패 (${response.status})`;
    const error=new Error(detail);error.status=response.status;throw error;
  }
  return result;
}
async function action(label, fn) {
  if (state.busy) return;
  state.busy=true;$('#busy-text').textContent=label;$('#busy-overlay').hidden=false;document.body.setAttribute('aria-busy','true');
  try {await fn();}catch(error){toast(error.message,true);}finally{state.busy=false;$('#busy-overlay').hidden=true;document.body.removeAttribute('aria-busy');}
}
async function loadState() {state.server=await api('/state');}
async function loadModels() {const result=await api('/models');state.models=result.models||[];}
async function loadTensors() {const result=await api('/tensors');state.tensors=result.tensors||[];}
async function loadView(reset=false) {
  if (!state.tensor) return;
  if(reset){state.row=0;state.col=0;state.selection=null;}
  state.view=await api('/tensor?'+new URLSearchParams({name:state.tensor,row:state.row,col:state.col,rows:state.rows,cols:state.cols}));
  state.row=state.view.row??state.row;state.col=state.view.col??state.col;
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
  state.selection={row,col,indices:indicesFor(row,col),value:state.view.values[r][c],original:state.view.original_values?.[r]?.[c]??state.view.values[r][c]};
  if(paint)render();
}
async function openModel(path,demo=false) {
  state.server=await api(demo?'/demo':'/open',demo?{}:{path});
  research.reset();
  state.results={};state.resultMeta={};state.exportPath='';state.history=[];state.experiments=[];state.selection=null;state.view=null;
  await loadTensors();await loadModels();state.tensor=state.tensors.find(t=>t.editable!==false && t.shape?.length===2)?.name || state.tensors[0]?.name || null;
  await loadView(true);state.tab='explorer';state.menu=false;render();toast(demo?'실제 실행 가능한 데모 체크포인트를 열었습니다.':'체크포인트를 열었습니다. 원본 파일은 읽기 전용으로 유지됩니다.');
}
async function refreshAfterEdit() {await loadState();await loadView();const h=await api('/history');state.history=h.history||[];render();}
function modelSummary(){const m=state.server.model;return `<div class="model-summary">
  <div class="metric"><div class="metric-label">STORED SCALARS ${icon('cpu')}</div><div class="metric-value">${compact(m.parameters)}</div><div class="metric-desc">${count(m.parameters)}개 원소 · 가중치·버퍼 포함</div></div>
  <div class="metric"><div class="metric-label">TENSORS ${icon('layers')}</div><div class="metric-value">${count(typeof m.tensors==='number'?m.tensors:state.tensors.length)}</div><div class="metric-desc">${esc(m.format||'SafeTensors')} · ${bytes(m.bytes)}</div></div>
  <div class="metric"><div class="metric-label">CURRENT REVISION ${icon('clock')}</div><div class="metric-value">r${m.revision??0}</div><div class="metric-desc">원본 + 가역적인 변경 내역</div></div>
  <div class="metric"><div class="metric-label">MODIFIED VALUES ${icon('sliders')}</div><div class="metric-value">${count(typeof m.edits==='number'?m.edits:0)}<small>weights</small></div><div class="metric-desc">새 체크포인트로 내보내기</div></div>
</div>`;}
function tensorList(){
  const matching=state.tensors.filter(t=>t.name.toLowerCase().includes(state.query.toLowerCase()));
  return matching.length?matching.map(t=>`<button class="tensor-item ${state.tensor===t.name?'selected':''}" data-action="tensor" data-name="${esc(t.name)}" title="${esc(t.name)}" aria-pressed="${state.tensor===t.name}"><span class="name">${esc(t.name)}</span><span class="shape">${esc(t.shape?.length?t.shape.join(' × '):'scalar')} <span class="dot-separator">·</span> ${esc(t.dtype)}</span></button>`).join(''):`<div class="side-placeholder">${state.server?.model?'검색 결과가 없습니다.':'체크포인트를 열면<br>모델의 텐서가 여기에 표시됩니다.'}</div>`;
}
function render() {
  if(!state.server)return;
  const m=state.server.model;
  const names={explorer:'가중치 탐색',analysis:'개입 실험',experiments:'실험 기록',history:'버전 · 내보내기',research:'연구 프로토콜'};
  $('#app').innerHTML=`<div class="shell ${state.menu?'menu-open':''}">
    <aside class="sidebar" aria-label="워크스페이스 탐색">
      <a class="brand" href="#" data-action="home"><span class="brand-mark">${brand}</span><span class="brand-name">Neural Weight Lab<small>LOCAL RESEARCH WORKSPACE</small></span></a><button class="ghost icon-button sidebar-close" data-action="menu" aria-label="탐색 메뉴 닫기">${icon('cross')}</button>
      <nav class="side-nav" aria-label="주 메뉴">${[['explorer','grid','가중치 탐색','01'],['analysis','flask','개입 실험','02'],['research','target','연구 프로토콜','03'],['experiments','graph','실험 기록','04'],['history','clock','버전 · 내보내기','05']].map(([id,i,label,n])=>`<button class="nav-button ${state.tab===id?'active':''}" data-action="tab" data-tab="${id}" aria-current="${state.tab===id?'page':'false'}">${icon(i)}${label}<span class="nav-number">${n}</span></button>`).join('')}</nav>
      <div class="side-section-head"><span>MODEL TENSORS</span><span class="tensor-count">${count(state.tensors.length)}</span></div>
      <div class="search-wrap">${icon('search')}<input id="tensor-search" type="search" placeholder="텐서 이름으로 찾기" value="${esc(state.query)}" aria-label="텐서 검색" autocomplete="off"></div>
      <div class="tensor-list" id="tensor-list">${tensorList()}</div>
      <div class="sidebar-footer"><span class="live-dot"></span>로컬에서 실행 중<span class="version">v${esc(state.server.version||'0.1.0')}</span></div>
    </aside>
    <div class="workspace"><header class="topbar"><button class="ghost icon-button menu-toggle" data-action="menu" aria-label="탐색 메뉴 열기" aria-expanded="${state.menu}">${icon('menu')}</button><div class="breadcrumb">${icon('folder')}<span class="section-name">Workspace</span><span class="separator">/</span><span class="current">${esc(m?.name||'체크포인트 선택')}</span></div><div class="topbar-right"><span class="local-pill"><span class="live-dot"></span> LOCAL ONLY</span><button class="small" data-action="demo">${icon('play')}데모 열기</button>${m?`<button class="small ghost" data-action="tab" data-tab="history">${icon('down')}내보내기</button>`:''}</div></header>
    <main id="main" tabindex="-1">${!m?emptyView():`<div class="page-head"><div><div class="page-kicker">${state.tab==='research'?'TEST YOUR HYPOTHESES':state.tab==='analysis'?'MEASURE, THEN UNDERSTAND':state.tab==='experiments'?'REPRODUCIBLE EVIDENCE':state.tab==='history'?'EVERY CHANGE, ACCOUNTED FOR':'EXPLORE THE WEIGHTS'}</div><h1>${names[state.tab]}</h1><p>${state.tab==='explorer'?'숫자를 관찰하고, 변경하고, 그 영향을 확인하세요.':state.tab==='research'?'독립 평가와 실제 개입으로 해석·편집 가설을 검증합니다.':state.tab==='analysis'?'선택한 가중치에 개입하고 실제 출력 변화와 예측을 비교합니다.':state.tab==='experiments'?'모델 버전과 함께 저장된 실제 실행 결과입니다.':'원본은 보존됩니다. 변경 사항을 검토하고 별도 파일로 저장하세요.'}</p></div><div class="head-actions">${state.tab==='explorer'?`<button class="small" data-action="undo" title="최근 편집 실행 취소">${icon('undo')}실행 취소</button><button class="small" data-action="redo" title="편집 다시 실행">${icon('redo')}다시 실행</button><button class="primary small" data-action="tab" data-tab="analysis">${icon('flask')}실험하기</button>`:state.tab==='experiments'?`<button class="small" data-action="download-experiments">${icon('down')}기록 다운로드</button><button class="small" data-action="refresh-experiments">${icon('refresh')}새로고침</button>`:`<span class="badge neutral">${esc(state.server.runtime?.backend||'checkpoint')} · r${m.revision??0}</span>`}</div></div>${state.tab==='explorer'?modelSummary()+explorer():state.tab==='analysis'?analysisView():state.tab==='research'?research.view():state.tab==='experiments'?experimentsView():historyView()}`}
      <div class="evidence-footer">${icon('shield')}<span>관측한 입력과 모델 버전에 대한 결과입니다. 의미 해석과 모든 입력에 대한 성능 보존을 보장하지 않습니다.</span></div>
    </main></div></div>`;
}
function modelOptions(){return `<option value="">체크포인트를 선택하세요</option>${state.models.map(m=>`<option value="${esc(m.path)}">${esc(m.name||m.path)}</option>`).join('')}`;}
function emptyView(){
  const dots=Array.from({length:49},(_,i)=>{const x=22+(i%7)*43,y=28+Math.floor(i/7)*39;return `<circle cx="${x}" cy="${y}" r="${[0,10,17,24,31,38,48].includes(i)?5:2}" fill="${[0,10,17,24,31,38,48].includes(i)?'#c4e98c':'#496149'}"/>`;}).join('');
  return `<div class="empty-workspace"><div class="empty-copy"><div class="page-kicker">YOUR MODEL. UNDER THE MICROSCOPE.</div><h1>가중치의 변화가<br><span>근거로 남는 실험실.</span></h1><p>모델의 실제 숫자부터 시작하세요.<br>가중치를 살펴보고, 작은 변화를 적용하고,<br>예측과 실제 출력의 차이를 직접 측정합니다.</p><div class="empty-actions"><button class="primary" data-action="demo">${icon('play')}데모로 시작하기</button><button class="ghost" data-action="focus-model">체크포인트 열기 ${icon('arrow')}</button></div><div class="empty-foot">OFFLINE DEMO · REAL INFERENCE · NO API KEY</div></div><div class="welcome-art" aria-hidden="true"><svg viewBox="0 0 305 305"><path d="M22 28 151 67 151 106 151 145 151 184 151 223 280 262" stroke="#c4e98c" stroke-width="1.3" opacity=".7" fill="none"/><path d="M22 106 108 145 194 106 237 184M65 223 151 184 237 223" fill="none" stroke="#719e73" opacity=".35"/><path d="M22 67h258M22 106h258M22 145h258M22 184h258M22 223h258M65 28v234M108 28v234M151 28v234M194 28v234M237 28v234" stroke="#27402c" stroke-width=".5"/>${dots}<circle cx="151" cy="145" r="14" fill="none" stroke="#c4e98c" stroke-width=".8" opacity=".6"/></svg><div class="art-caption">OBSERVE → INTERVENE → MEASURE</div></div></div>
  <form class="model-picker" data-form="open"><label>로컬 체크포인트<select id="model-select" name="path" required>${modelOptions()}</select><span class="small-label">${esc(state.server.models_dir||'설정된 모델 디렉터리')} 안의 SafeTensors 모델</span></label><button type="button" class="ghost" data-action="refresh-models" title="모델 목록 새로고침">${icon('refresh')}</button><button class="primary" type="submit">${icon('folder')}열기</button></form>
  <div class="welcome-grid"><div class="welcome-card">${icon('grid')}<h3>부분 로딩으로 탐색</h3><p>메모리 매핑과 작은 윈도우로 실제 가중치를 읽습니다. 셀 단위 수정과 원본 비교를 지원합니다.</p></div><div class="welcome-card">${icon('flask')}<h3>예측을 실제 실험으로 검증</h3><p>Gradient 예측과 실제 개입 결과를 함께 확인합니다. 측정 점수와 검증 범위를 구분합니다.</p></div><div class="welcome-card">${icon('clock')}<h3>되돌릴 수 있는 모든 변경</h3><p>Undo · Redo와 변경 패치로 실험을 관리합니다. 원본은 보존하고 새 체크포인트로 내보냅니다.</p></div></div>`;
}
function explorer(){
  if(!state.view)return `<div class="panel"><div class="history-empty">왼쪽에서 텐서를 선택하세요.</div></div>`;
  const v=state.view,selected=state.selection,values=v.values||[],ncols=values[0]?.length||0;
  const dims=v.matrix_shape||[values.length,ncols],stats=v.stats||{};
  let max=Math.max(...values.flat().filter(Number.isFinite).map(Math.abs),.000001);
  const cells=[];cells.push('<span class="matrix-label"></span>');
  for(let c=0;c<ncols;c++)cells.push(`<span class="matrix-label">${c+state.col}</span>`);
  values.forEach((row,r)=>{cells.push(`<span class="matrix-label row">${r+state.row}</span>`);row.forEach((value,c)=>{
    const intensity=Number.isFinite(value)?Math.min(1,Math.abs(value)/max):0;const base=value>=0?[31,52,48]:[55,36,32],to=value>=0?[88,168,147]:[178,107,91];const color=base.map((b,i)=>Math.round(b+(to[i]-b)*intensity));
    const current=selected?.row===r+state.row&&selected?.col===c+state.col;const original=v.original_values?.[r]?.[c]??value,changed=original!==value;
    cells.push(`<button class="cell ${current?'selected':''} ${changed?'changed':''}" style="--cell-color:rgb(${color.join(',')})" data-action="cell" data-row="${r}" data-col="${c}" title="[${indicesFor(r+state.row,c+state.col).join(', ')}] = ${esc(value)}${changed?' (수정됨)':''}" aria-label="가중치 ${indicesFor(r+state.row,c+state.col).join(', ')}: ${esc(value)}" aria-pressed="${current}">${state.numeric?esc(number(value,3)):''}</button>`);
  });});
  return `<div class="explorer-grid"><section class="panel"><div class="panel-head"><div><div class="tensor-title">${esc(v.name)}</div><div class="tensor-meta"><span class="badge">${esc(v.shape?.length?v.shape.join(' × '):'scalar')}</span><span class="badge">${esc(state.tensors.find(t=>t.name===state.tensor)?.dtype||'')}</span><span class="badge neutral">LIVE VALUES</span></div></div><div class="toggle-group" aria-label="가중치 표시 방식"><button class="${state.numeric?'':'active'}" data-action="display" data-mode="heatmap" aria-label="히트맵 보기" aria-pressed="${!state.numeric}">${icon('grid')}</button><button class="${state.numeric?'active':''}" data-action="display" data-mode="numeric" aria-label="숫자 행렬 보기" aria-pressed="${state.numeric}">123</button></div></div>
  <form class="matrix-toolbar" data-form="window"><div class="matrix-coordinates"><label>ROW <input type="number" name="row" value="${state.row}" min="0" max="${Math.max(0,dims[0]-1)}" aria-label="시작 행"></label><label>COL <input type="number" name="col" value="${state.col}" min="0" max="${Math.max(0,dims[1]-1)}" aria-label="시작 열"></label><button type="submit">이동</button></div><span class="caption mono">${values.length} × ${ncols} window</span></form>
  <div class="matrix-wrapper"><div class="matrix ${state.numeric?'numeric':''}" style="grid-template-columns:25px repeat(${Math.max(1,ncols)}, minmax(0, 1fr))" role="group" aria-label="실제 가중치 행렬">${cells.join('')}</div></div>
  <div class="matrix-caption"><span>셀을 선택해 정확한 값을 확인하세요.</span><span class="legend"><span>−${number(max,2)}</span><span class="legend-scale"></span><span>+${number(max,2)}</span></span></div>
  <div class="page-controls"><span class="mono">${state.row}–${state.row+values.length-1} / ${count(dims[0])} rows</span><div class="page-control-group"><button class="small ghost" data-action="page" data-axis="row" data-step="-1" ${state.row===0?'disabled':''}>↑ 이전 행</button><button class="small ghost" data-action="page" data-axis="row" data-step="1" ${state.row+values.length>=dims[0]?'disabled':''}>↓ 다음 행</button><button class="small ghost" data-action="page" data-axis="col" data-step="-1" ${state.col===0?'disabled':''}>←</button><button class="small ghost" data-action="page" data-axis="col" data-step="1" ${state.col+ncols>=dims[1]?'disabled':''}>→</button></div></div>
  <div class="stats-grid">${[['MIN',stats.min],['MAX',stats.max],['MEAN',stats.mean],['STD',stats.std]].map(([label,val])=>`<div><div class="stat-label">${label}</div><div class="stat-number">${number(val,5)}</div></div>`).join('')}</div><div class="caption" style="padding:0 20px 12px;background:#12191c">통계 범위: ${esc(stats.scope||'현재 표시 영역')} · 색상은 현재 윈도우 내 상대 크기입니다.</div>
  </section><div class="right-stack">${editorPanel()}<section class="panel"><div class="panel-head"><h3>${icon('sliders')}표시 영역 일괄 편집</h3></div><div class="panel-body"><form class="form-stack" data-form="transform"><label>연산<select name="operation"><option value="scale">Scale · 배율 곱하기</option><option value="add">Add · 값 더하기</option><option value="zero">Zero · 0으로 만들기</option></select></label><label>연산 값<input name="value" type="number" value="1.1" step="any" required></label><button type="submit" ${editable()?'':'disabled'}>표시된 ${values.length*ncols}개에 적용</button></form><p class="hint">현재 윈도우만 변경합니다. 하나의 작업으로 기록되며 실행 취소할 수 있습니다.</p></div></section><div class="callout">${icon('info')}<p>가중치의 크기나 색상이 의미나 중요도를 나타내지는 않습니다. <strong>개입 실험</strong>으로 선택한 입력에 미치는 영향을 확인하세요.</p></div></div></div>`;
}
function editable(){return state.tensors.find(t=>t.name===state.tensor)?.editable!==false;}
function editorPanel(){const s=state.selection;if(!s)return'';return `<section class="panel"><div class="panel-head"><h3>${icon('target')}선택한 가중치</h3><span class="badge ${s.value!==s.original?'accent':''}">${s.value!==s.original?'MODIFIED':'ORIGINAL'}</span></div><div class="panel-body"><div class="selection-index"><span class="muted">PARAMETER INDEX</span>W[${s.indices.join(', ')}]</div><div class="value-pair"><div><div class="label">원본</div><div class="value muted" title="${esc(s.original)}">${number(s.original,6)}</div></div><div><div class="label">현재</div><div class="value" title="${esc(s.value)}">${number(s.value,6)}</div></div></div><form class="form-stack" data-form="edit"><label>새 가중치 값<input name="value" type="number" step="any" value="${esc(s.value)}" required ${editable()?'':'disabled'} aria-label="새 가중치 값"></label><button class="primary form-action" type="submit" ${editable()?'':'disabled'}>${icon('check')}변경 적용</button></form><button class="ghost form-action" data-action="analyze-selection">${icon('flask')}이 가중치 분석하기</button><p class="hint">${editable()?'저장 dtype으로 반올림된 실제 값이 반영됩니다.':'이 dtype은 읽기 전용입니다.'} 원본 파일은 변경되지 않습니다.</p></div></section>`;}
function analysisView(){
  const runtime=state.server.runtime||{},available=runtime.available!==false;
  const kinds=[['sensitivity','민감도'],['evaluate','평가'],['rank','후보 탐색'],['ablate','영역 제거'],['decompose','SVD'],['optimize','제약 편집'],['predict','생성'],['activations','활성화']];
  return `<div class="run-context"><span class="badge ${available?'accent':'warn'}">${available?'RUNTIME READY':'RUNTIME UNAVAILABLE'}</span><span>${esc(runtime.backend||'알 수 없음')}</span><span class="dot-separator">·</span><span>r${state.server.model.revision??0}</span><span class="dot-separator">·</span><span>${esc(runtime.model_type||'')}</span></div>${!available?`<div class="callout warning mb">${icon('info')}<p>${esc(runtime.reason||'이 체크포인트의 실행 백엔드가 준비되지 않았습니다. 의존성과 모델 설정을 확인하거나 오프라인 데모를 사용하세요.')}</p></div>`:''}
  <div class="analysis-tabs" role="tablist" aria-label="분석 방법">${kinds.map(([id,label])=>`<button class="${state.analysis===id?'active':''}" data-action="analysis-tab" data-kind="${id}" role="tab" aria-selected="${state.analysis===id}">${label}</button>`).join('')}</div>
  <div class="analysis-layout"><section class="panel"><div class="panel-head"><h2>${icon('flask')}실험 설정</h2><span class="badge">${esc(state.analysis.toUpperCase())}</span></div><div class="panel-body">${analysisForm(available)}</div></section><section class="panel analysis-result"><div class="panel-head"><h2>${icon('graph')}측정 결과</h2>${state.results[state.analysis]?`<span class="badge ${resultStale(state.analysis)?'warn':'accent'}">${resultStale(state.analysis)?'PREVIOUS REVISION':'MEASURED'} · r${state.resultMeta[state.analysis]?.revision??'?'}</span>`:`<span class="badge">NOT RUN</span>`}</div><div class="panel-body">${state.results[state.analysis]?resultView(state.analysis,state.results[state.analysis]):`<div class="result-placeholder">${icon('graph')}<h3>실험 결과를 기다리고 있습니다.</h3><p>설정을 확인하고 실행하세요.<br>이 영역은 실제 서버 측정값만 표시합니다.</p></div>`}</div></section></div>`;
}
function selectedContext(){return `<div class="section-label">SELECTED TENSOR</div><div class="tensor-title mb">${esc(state.tensor||'텐서를 선택하세요')}</div>${state.selection?`<div class="selection-index"><span class="muted">PARAMETER INDEX</span>W[${state.selection.indices.join(', ')}] <span class="muted" style="display:inline">= ${number(state.selection.value,6)}</span></div>`:''}`;}
function examplesField(key='examples',label='평가 데이터 · JSON'){return `<label>${label}<textarea name="${key}" data-field="${key}" rows="8" spellcheck="false" required>${esc(state.fields[key])}</textarea></label><p class="hint">prompt, target, group(선택)으로 구성된 배열입니다. target의 토큰별 평균 로그 확률을 측정합니다.</p>`;}
function analysisForm(available){
  const kind=state.analysis,f=state.fields;let content='',tip='';
  if(kind==='sensitivity') {content=selectedContext()+`<label>입력 프롬프트<textarea rows="2" name="prompt" data-field="prompt" required>${esc(f.prompt)}</textarea></label><label>측정할 정답 문자열<input name="target" data-field="target" value="${esc(f.target)}" required></label><label>임시 변경량 Δw<input name="delta" type="number" step="any" data-field="delta" value="${esc(f.delta)}" required></label>`;tip='∂score/∂w × Δw의 1차 예측을 실제 변경 후 점수와 비교합니다. 실험 중 변경한 값은 자동 복원됩니다.';}
  if(kind==='evaluate'){content=examplesField();tip='이 점수는 지정한 target의 평균 로그 확률입니다. 언어·코딩 능력의 종합 정확도가 아닙니다.';}
  if(kind==='rank'){content=selectedContext()+examplesField()+`<label>후보 수<input name="topk" type="number" min="1" max="100" value="${esc(f.topk)}" data-field="topk"></label>`;tip='선택한 텐서에서 지정된 목적의 Gradient가 큰 후보를 찾습니다. 큰 Gradient가 고유한 의미를 증명하지는 않습니다.';}
  if(kind==='ablate'){content=selectedContext()+examplesField()+`<div class="form-row"><label>제거 영역 행 수<input name="ablateRows" type="number" min="1" max="64" value="${esc(f.ablateRows)}" data-field="ablateRows"></label><label>제거 영역 열 수<input name="ablateCols" type="number" min="1" max="64" value="${esc(f.ablateCols)}" data-field="ablateCols"></label></div>`;tip='선택한 셀부터 지정된 영역을 일시적으로 0으로 만들고 점수를 비교합니다. 편집 이력과 원본은 유지됩니다.';}
  if(kind==='decompose'){content=selectedContext()+`<label>표시할 특이값 수<input name="rank" type="number" min="1" max="32" value="${esc(f.rank)}" data-field="rank"></label>`;tip='수치적 특이값 분해(SVD)입니다. 성분이 의미 있는 기능 단위라는 보장은 없으며, SAE/VPD 기반 의미 분석이 아닙니다.';}
  if(kind==='optimize'){content=selectedContext()+examplesField('examples','개선할 입력 · JSON')+examplesField('preserve','보존할 입력 · JSON')+`<label>편집 스텝 크기<input type="number" name="step" step="any" min="0.00000001" value="${esc(f.step)}" data-field="step"></label>`;tip='보존 데이터의 Gradient에 직교하는 편집 방향을 제안하고 실측합니다. 전역적인 능력 보존을 보장하지 않으며, 제안은 자동으로 적용되지 않습니다.';}
  if(kind==='activations'){content=`<label>입력 프롬프트<textarea name="prompt" data-field="prompt" rows="6" required>${esc(f.prompt)}</textarea></label>`;tip='선택한 입력을 처리할 때 기록한 실제 모듈 활성화 통계입니다. 활성화 크기는 개념의 의미나 인과적 중요도와 동일하지 않습니다.';}
  if(kind==='predict'){content=`<label>입력 프롬프트<textarea name="prompt" data-field="prompt" rows="6" required>${esc(f.prompt)}</textarea></label><label>최대 생성 토큰<input name="maxTokens" data-field="maxTokens" type="number" min="1" max="128" value="${esc(f.maxTokens)}"></label>`;tip='현재 변경 사항을 적용한 모델로 생성합니다. 데모 모델의 응답은 기능 확인을 위한 것이며 범용 언어 능력을 의미하지 않습니다.';}
  const canRun=(available||kind==='decompose')&&((kind==='evaluate'||kind==='predict'||kind==='activations')||state.tensor);
  return `<form class="form-stack" data-form="analysis">${content}<button class="primary form-action" type="submit" ${canRun?'':'disabled'}>${icon('play')}${kind==='optimize'?'편집 제안 및 실측':'실험 실행'}</button></form><div class="info-note">${esc(tip)}</div>`;
}
function rawDetails(result){return `<details class="json-details"><summary>원본 측정 데이터 보기</summary><pre>${esc(JSON.stringify(result,null,2))}</pre></details>`;}
function resultStale(kind){const m=state.resultMeta[kind];return m && (m.revision!==state.server.model.revision||m.session!==state.server.session_id);}
function resultView(kind,r){
  let html='';
  if(kind==='sensitivity'){
    const pred=Number(r.predicted_change??0),actual=Number(r.actual_change??0),scale=Math.max(Math.abs(pred),Math.abs(actual),1e-12);
    html=`<div class="score-grid"><div class="score-card"><div class="label">Gradient · ∂score / ∂w</div><div class="value">${number(r.gradient)}</div></div><div class="score-card accent"><div class="label">실제 점수 변화</div><div class="value">${signed(r.actual_change)}</div></div><div class="score-card"><div class="label">기준 점수</div><div class="value">${number(r.baseline_score,4)}</div></div><div class="score-card"><div class="label">편집 후 점수</div><div class="value">${number(r.edited_score,4)}</div></div></div><div class="comparison-chart">${[['1차 예측',pred,false],['실제 변화',actual,true]].map(([label,value,real])=>`<div class="bar-row"><span>${label}</span><div class="bar-track"><div class="bar ${real?'real':''}" style="width:${Math.abs(value)/scale*48}%;left:${value>=0?50:50-Math.abs(value)/scale*48}%"></div></div><span class="bar-value">${signed(value)}</span></div>`).join('')}</div><div class="result-meta">예측 절대 오차 <code>${number(r.absolute_error,7)}</code><br>요청 Δw <code>${number(r.delta,7)}</code> · 실제 반영 Δw <code>${number(r.effective_delta??r.delta,7)}</code><br>점수: ${esc(r.score_name||'target token log probability')} · 모델 r${r.revision??state.server.model.revision}</div><div class="callout neutral mt">${icon('info')}<p>이 입력과 변경량에 대한 국소 실험입니다. 다른 입력이나 더 큰 변경량의 결과는 별도로 검증해야 합니다.</p></div>`;
  }else if(kind==='evaluate'){
    html=`<div class="score-card accent"><div class="label">${esc(r.score_name||'Mean target log probability')}</div><div class="value">${number(r.mean_score,5)}</div></div>`;
    const groups=Array.isArray(r.groups)?r.groups:Object.entries(r.groups||{}).map(([name,value])=>({group:name,...(typeof value==='object'?value:{mean_score:value})}));
    if(groups.length)html+=`<div class="table-wrap mt"><table><thead><tr><th>GROUP</th><th class="numeric">SCORE</th><th class="numeric">EXAMPLES</th></tr></thead><tbody>${groups.map(g=>`<tr><td>${esc(g.group||g.name)}</td><td class="numeric">${number(g.mean_score??g.score)}</td><td class="numeric">${count(g.count??g.examples??0)}</td></tr>`).join('')}</tbody></table></div>`;
    if(Array.isArray(r.examples))html+=`<div class="table-wrap mt"><table><thead><tr><th>INPUT / TARGET</th><th class="numeric">SCORE</th></tr></thead><tbody>${r.examples.map(e=>`<tr><td>${esc(e.prompt)}<br><span class="muted mono">→ ${esc(e.target)}</span></td><td class="numeric">${number(e.score??e.mean_score??e.log_prob)}</td></tr>`).join('')}</tbody></table></div>`;
    html+='<p class="result-meta">동일한 데이터·토크나이저·점수 정의로 버전 간 비교하세요. 평균 점수의 상승이 모든 예제의 개선을 의미하지 않습니다.</p>';
  }else if(kind==='rank'){
    const candidates=r.candidates||[];
    html=`<p class="caption">선택 텐서의 목적별 민감도 순위입니다. 후보를 선택해 실제 개입을 검증하세요.</p><div class="table-wrap"><table><thead><tr><th>#</th><th>INDEX</th><th class="numeric">GRADIENT</th><th></th></tr></thead><tbody>${candidates.map((c,i)=>`<tr><td class="mono muted">${i+1}</td><td class="mono">[${esc(c.indices?.join(', '))}]</td><td class="numeric ${Number(c.gradient)>=0?'positive':'negative'}">${signed(c.gradient)}</td><td><button class="small" data-action="candidate" data-indices="${esc(JSON.stringify(c.indices))}">선택</button></td></tr>`).join('')}</tbody></table></div>`;
  }else if(kind==='ablate'){
    const score=v=>typeof v==='number'?v:v?.mean_score??v?.score;
    html=`<div class="score-grid"><div class="score-card"><div class="label">제거 전 점수</div><div class="value">${number(score(r.baseline))}</div></div><div class="score-card"><div class="label">제거 후 점수</div><div class="value">${number(score(r.modified))}</div></div></div><div class="score-card accent mt"><div class="label">실제 변화 · modified − baseline</div><div class="value">${signed(typeof r.difference==='number'?r.difference:score(r.modified)-score(r.baseline))}</div></div><p class="result-meta">0으로 제거하는 개입의 영향입니다. 제거의 반대 방향이 능력 향상으로 이어진다는 보장은 없습니다.</p>`;
  }else if(kind==='decompose'){
    const values=r.singular_values||r.singularValues||[],total=r.explained_variance_ratio||r.energy_ratios||r.components?.map(c=>c.energy_fraction)||[];
    html=`<div class="callout warning">${icon('info')}<p>수치적 분해 결과입니다. 특이벡터에 기능이나 의미가 검증된 것은 아닙니다.</p></div>${values.length?`<div class="table-wrap mt"><table><thead><tr><th>COMPONENT</th><th class="numeric">SINGULAR VALUE</th><th class="numeric">ENERGY</th></tr></thead><tbody>${values.map((v,i)=>`<tr><td class="mono">${i+1}</td><td class="numeric">${number(v)}</td><td class="numeric">${Number.isFinite(total[i])?(total[i]*100).toFixed(2)+'%':'—'}</td></tr>`).join('')}</tbody></table></div>`:''}`;
  }else if(kind==='optimize'){
    html=`<div class="callout neutral">${icon('info')}<p>제안은 아직 체크포인트에 적용되지 않았습니다. 보존 점수는 이 평가 데이터에 한정된 실측입니다.</p></div>`;
    const before=r.target_before??r.before?.target??r.baseline_target,after=r.target_after??r.after?.target??r.modified_target;
    if(before!==undefined)html+=`<div class="score-grid mt"><div class="score-card"><div class="label">목표 점수 · 전</div><div class="value">${number(typeof before==='number'?before:before?.mean_score)}</div></div><div class="score-card accent"><div class="label">목표 점수 · 후</div><div class="value">${number(typeof after==='number'?after:after?.mean_score)}</div></div></div>`;
    html+=`<div class="score-grid mt"><div class="score-card"><div class="label">보존 데이터 변화</div><div class="value">${signed(r.preserve_change)}</div></div><div class="score-card"><div class="label">제안한 가중치 수</div><div class="value">${count(r.proposed_parameters??r.changes?.length)}</div></div></div><p class="result-meta">편집 방향의 국소 투영 및 실측 결과입니다. ${count(r.changes?.length)}개의 변경을 적용하면 하나의 작업으로 기록됩니다.</p>${r.experiment_id?`<button class="primary form-action" data-action="apply-proposal" ${r.applied||resultStale('optimize')?'disabled':''}>${icon('check')}${r.applied?'제안 적용됨':resultStale('optimize')?'모델 변경됨 · 다시 실험하세요':'실측한 편집 제안 적용'}</button>`:''}`;
  }else if(kind==='activations'){
    html=`<p class="caption">현재 입력에서 실제로 관찰한 모듈 출력입니다. 샘플링 범위는 원본 결과에서 확인하세요.</p><div class="table-wrap"><table><thead><tr><th>MODULE / SHAPE</th><th class="numeric">MEAN</th><th class="numeric">STD</th><th class="numeric">MIN / MAX</th></tr></thead><tbody>${(r.activations||[]).map(a=>`<tr><td class="mono">${esc(a.module)}<br><span class="faint">${esc(a.shape?.join(' × '))}</span></td><td class="numeric">${number(a.mean,4)}</td><td class="numeric">${number(a.std,4)}</td><td class="numeric">${number(a.min,3)}<br>${number(a.max,3)}</td></tr>`).join('')}</tbody></table></div>`;
  }else if(kind==='predict'){
    html=`<div class="section-label">MODEL OUTPUT</div><div class="text-result">${esc(r.text??r.generated_text??'')}</div><p class="result-meta">${esc(r.backend||state.server.runtime?.backend||'')} · 현재 모델 r${r.revision??state.server.model.revision}</p>`;
  }
  return html+rawDetails(r);
}
function historyView(){
  return `<div class="model-open-strip"><select id="model-select" aria-label="다른 체크포인트 선택">${modelOptions()}</select><button class="small" data-action="open-selected">${icon('folder')}열기</button><button class="small ghost" data-action="refresh-models" title="목록 새로고침">${icon('refresh')}</button></div><div class="history-layout"><section class="panel"><div class="panel-head"><h2>${icon('clock')}변경 이력</h2><div class="inline-actions"><button class="small ghost" data-action="undo" title="실행 취소">${icon('undo')}</button><button class="small ghost" data-action="redo" title="다시 실행">${icon('redo')}</button></div></div>${state.history.length?state.history.map((h,i)=>`<div class="history-row ${h.active===false?'inactive':''}"><div class="history-marker">${i+1}</div><div><div class="history-label">${esc(h.label||h.operation||'가중치 변경')}</div><div class="history-desc">${count(typeof h.changes==='number'?h.changes:Array.isArray(h.changes)?h.changes.length:h.count||1)} values${h.created_at?' · '+esc(time(h.created_at)):''}</div></div><span class="badge ${h.active===false?'':'accent'}">${h.active===false?'UNDONE':'APPLIED'}</span></div>`).join(''):`<div class="history-empty">아직 수정한 가중치가 없습니다.<br><br>가중치 탐색에서 셀을 선택해 편집하세요.</div>`}</section><div class="right-stack" style="grid-template-columns:1fr"><section class="panel"><div class="panel-head"><h2>${icon('down')}새 체크포인트 저장</h2></div><div class="panel-body"><p class="caption">원본 파일에 변경 내역을 반영한 새 체크포인트를 서버의 exports 디렉터리에 저장합니다.</p><form class="form-stack" data-form="export"><label>내보낼 이름<input name="exportName" data-field="exportName" value="${esc(state.fields.exportName)}" required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" title="영문, 숫자, 밑줄, 마침표, 하이픈을 사용하세요."></label><button type="submit" class="primary">${icon('down')}체크포인트 내보내기</button></form>${state.exportPath?`<div class="export-path">저장 완료<br>${esc(state.exportPath)}</div>`:''}<p class="file-note">기존 파일은 덮어쓰지 않습니다. 큰 모델은 원본 크기만큼의 여유 저장 공간과 복사 시간이 필요합니다.</p></div></section><section class="panel"><div class="panel-head"><h2>${icon('code')}변경 패치</h2><span class="badge">JSON</span></div><div class="panel-body"><p class="caption">가중치 파일 대신 원본 fingerprint와 변경된 값만 저장합니다. 동일한 원본에 검증 후 다시 적용할 수 있습니다.</p><div class="export-actions"><button data-action="download-patch">${icon('down')}패치 다운로드</button><button data-action="import-patch">${icon('up')}패치 불러오기</button><input class="file-input" type="file" id="patch-file" accept="application/json,.json" aria-label="변경 패치 JSON 파일"></div></div></section></div></div>`;
}
function experimentsView(){
  if(!state.experiments.length)return `<section class="panel"><div class="result-placeholder">${icon('flask')}<h3>아직 기록된 실험이 없습니다.</h3><p>개입 실험을 실행하면 모델 버전과 결과가 여기에 저장됩니다.</p><button class="primary mt" data-action="tab" data-tab="analysis">실험 시작하기 ${icon('arrow')}</button></div></section>`;
  return state.experiments.slice().sort((a,b)=>String(b.created_at).localeCompare(String(a.created_at))).map(e=>{const r=e.result||{},metrics=[['mean_score','평균 점수'],['actual_change','실제 변화'],['absolute_error','예측 오차']].filter(([key])=>r[key]!==undefined);return `<details class="experiment-card"><summary><span class="history-marker">${icon('flask')}</span><div><div class="experiment-title">${esc(({sensitivity:'가중치 민감도',evaluate:'데이터 평가',rank:'민감도 후보 탐색',ablate:'영역 제거 실험',decompose:'특이값 분해',predict:'텍스트 생성',optimize:'제약 편집 제안',activations:'모듈 활성화 관찰'})[e.kind]||e.kind)}</div><div class="experiment-time">${esc(time(e.created_at))} · ${esc(String(e.id||'').slice(0,12))}</div></div><span class="badge neutral">r${e.model_revision??r.revision??'?'}</span></summary>${metrics.length?`<div class="result-metrics">${metrics.map(([key,label])=>`<div class="inline-metric">${label}<strong>${number(r[key])}</strong></div>`).join('')}</div>`:''}<div style="padding:0 20px 15px"><p class="caption mono">${esc(e.checkpoint||'')} · session ${esc(String(e.session_id||'').slice(0,8))}</p>${e.weight_snapshot_sha256?`<button class="small" data-action="download-snapshot" data-snapshot="${esc(e.weight_snapshot_sha256)}">${icon('down')}실험 당시 가중치 패치</button><p class="hint mono">SHA-256 ${esc(e.weight_snapshot_sha256)}</p>`:''}</div><pre class="json-block">${esc(JSON.stringify(e,null,2))}</pre></details>`;}).join('');
}
async function setTab(tab){
  if(!state.server.model){state.tab=tab;state.menu=false;render();return;}
  state.tab=tab;state.menu=false;
  if(tab==='history'){state.history=(await api('/history')).history||[];await loadModels();}
  if(tab==='experiments')state.experiments=(await api('/experiments')).experiments||[];
  if(tab==='research')await research.load();
  render();
}
function parseExamples(key){let parsed;try{parsed=JSON.parse(state.fields[key]);}catch{throw new Error('평가 데이터가 올바른 JSON이 아닙니다.');}if(!Array.isArray(parsed)||!parsed.length)throw new Error('평가 데이터에 예제를 1개 이상 입력하세요.');for(const e of parsed){if(typeof e.prompt!=='string'||typeof e.target!=='string'||!e.target.length)throw new Error('모든 예제에 문자열 prompt와 비어 있지 않은 target이 필요합니다.');}return parsed;}
async function runAnalysis(){
  const kind=state.analysis,f=state.fields;let payload;
  if(kind==='sensitivity'){if(!state.selection)throw new Error('먼저 가중치를 선택하세요.');payload={prompt:f.prompt,target:f.target,tensor:state.tensor,indices:state.selection.indices,delta:Number(f.delta)};}
  else if(kind==='evaluate')payload={examples:parseExamples('examples')};
  else if(kind==='rank')payload={examples:parseExamples('examples'),tensor:state.tensor,top_k:Number(f.topk)};
  else if(kind==='ablate')payload={examples:parseExamples('examples'),tensor:state.tensor,row:state.selection?.row??0,col:state.selection?.col??0,rows:Number(f.ablateRows),cols:Number(f.ablateCols)};
  else if(kind==='decompose')payload={tensor:state.tensor,rank:Number(f.rank)};
  else if(kind==='optimize')payload={target_examples:parseExamples('examples'),preserve_examples:parseExamples('preserve'),tensor:state.tensor,step_size:Number(f.step),max_parameters:4096};
  else if(kind==='activations')payload={prompt:f.prompt};
  else if(kind==='predict')payload={prompt:f.prompt,max_new_tokens:Number(f.maxTokens)};
  state.results[kind]=await api('/'+kind,payload);state.resultMeta[kind]={revision:state.server.model.revision,session:state.server.session_id};render();toast('실제 측정이 완료되었습니다. 결과와 실험 기록을 확인하세요.');
}
async function download(path,filename){const result=await api(path);const blob=new Blob([JSON.stringify(result,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
document.addEventListener('input',event=>{
  research.input(event);
  const el=event.target;if(el.id==='tensor-search'){state.query=el.value;$('#tensor-list').innerHTML=tensorList();}
  if(el.dataset.field)state.fields[el.dataset.field]=el.value;
});
document.addEventListener('click',event=>{
  const button=event.target.closest('[data-action]');if(!button){if(state.menu&&(event.target.classList?.contains('shell')||event.target.closest('.workspace'))){state.menu=false;render();}return;}event.preventDefault();const act=button.dataset.action;
  if(act.startsWith('research-')){research.handleAction(button);return;}
  if(act==='menu'){state.menu=!state.menu;render();return;}
  if(act==='home'){state.tab='explorer';state.menu=false;render();return;}
  if(act==='focus-model'){$('#model-select')?.focus();return;}
  if(act==='cell'){selectCell(Number(button.dataset.row),Number(button.dataset.col));return;}
  if(act==='display'){state.numeric=button.dataset.mode==='numeric';render();return;}
  if(act==='analysis-tab'){state.analysis=button.dataset.kind;render();return;}
  if(act==='import-patch'){$('#patch-file')?.click();return;}
  action(act==='demo'?'오프라인 데모 모델 준비 중…':act==='tensor'?'가중치 윈도우 읽는 중…':'처리 중…',async()=>{
    if(act==='demo')await openModel('',true);
    else if(act==='tab')await setTab(button.dataset.tab);
    else if(act==='analyze-selection'){state.analysis='sensitivity';await setTab('analysis');}
    else if(act==='tensor'){state.tensor=button.dataset.name;state.results={};state.resultMeta={};await loadView(true);if(state.tab!=='analysis')state.tab='explorer';state.menu=false;render();}
    else if(act==='apply-proposal'){const result=state.results.optimize;if(!result?.experiment_id)throw new Error('먼저 편집 제안을 실행하세요.');const outcome=await api('/proposals/apply',{experiment_id:result.experiment_id});result.applied=true;state.server.model=outcome.model;toast(outcome.journal_warning?'편집은 적용됐지만 실험 기록 저장을 확인하지 못했습니다. 패치를 내보내 보관하세요.':'실측한 편집 제안을 적용했습니다. 실행 취소할 수 있습니다.',Boolean(outcome.journal_warning));try{await refreshAfterEdit();}catch(error){render();throw new Error('편집은 적용됐지만 화면을 갱신하지 못했습니다. 다시 연결하세요. '+error.message);}}
    else if(act==='undo'||act==='redo'){await api('/'+act,{});await refreshAfterEdit();toast(act==='undo'?'최근 편집을 실행 취소했습니다.':'편집을 다시 적용했습니다.');}
    else if(act==='page'){const axis=button.dataset.axis;state[axis]=Math.max(0,state[axis]+Number(button.dataset.step)*(axis==='row'?state.rows:state.cols));await loadView();render();}
    else if(act==='refresh-models'){await loadModels();render();toast(`${state.models.length}개의 체크포인트를 찾았습니다.`);}
    else if(act==='open-selected'){const path=$('#model-select')?.value;if(!path)throw new Error('열 체크포인트를 선택하세요.');await openModel(path);}
    else if(act==='download-snapshot'){const id=button.dataset.snapshot;if(!/^[a-f0-9]{64}$/.test(id))throw new Error('올바른 스냅샷 식별자가 아닙니다.');await download('/snapshots/'+id,`weight-state-${id.slice(0,12)}.json`);}
    else if(act==='download-patch')await download('/patch',`neural-weight-lab-r${state.server.model.revision}.patch.json`);
    else if(act==='download-experiments')await download('/experiments/export','neural-weight-lab-experiments.json');
    else if(act==='refresh-experiments'){state.experiments=(await api('/experiments')).experiments||[];render();}
    else if(act==='candidate'){
      const indices=JSON.parse(button.dataset.indices);const shape=state.view.shape;let row=0;for(let i=0;i<indices.length-1;i++)row=row*shape[i]+indices[i];const col=indices.at(-1)??0;
      state.row=Math.floor(row/state.rows)*state.rows;state.col=Math.floor(col/state.cols)*state.cols;await loadView();selectCell(row-state.row,col-state.col,false);state.analysis='sensitivity';render();toast(`W[${indices.join(', ')}]를 선택했습니다.`);
    }
  });
});
document.addEventListener('submit',event=>{
  const researchForm=event.target.closest('[data-research-form]');if(researchForm){event.preventDefault();research.submit(researchForm.dataset.researchForm);return;}
  const form=event.target.closest('[data-form]');if(!form)return;event.preventDefault();const data=new FormData(form),kind=form.dataset.form;
  action(kind==='analysis'?'모델을 실행하고 실제 영향을 측정하는 중…':kind==='export'?'변경 사항을 새 체크포인트로 저장하는 중…':'처리 중…',async()=>{
    if(kind==='open')await openModel(String(data.get('path')));
    if(kind==='window'){state.row=Number(data.get('row'));state.col=Number(data.get('col'));await loadView();render();}
    if(kind==='edit'){if(!state.selection)throw new Error('가중치를 선택하세요.');const value=Number(data.get('value'));if(!Number.isFinite(value))throw new Error('유한한 숫자를 입력하세요.');await api('/edit',{tensor:state.tensor,indices:state.selection.indices,value,revision:state.server.model.revision});await refreshAfterEdit();toast('선택한 가중치를 변경했습니다. 원본 파일은 보존됩니다.');}
    if(kind==='transform'){await api('/transform',{tensor:state.tensor,operation:data.get('operation'),value:Number(data.get('value')),row:state.row,col:state.col,rows:state.view.values.length,cols:state.view.values[0]?.length||0,revision:state.server.model.revision});await refreshAfterEdit();toast('현재 표시 영역에 연산을 적용했습니다.');}
    if(kind==='analysis')await runAnalysis();
    if(kind==='export'){const result=await api('/export',{name:state.fields.exportName});state.exportPath=result.path||result.destination||JSON.stringify(result);render();toast('새 체크포인트 저장을 완료했습니다.');}
  });
});
document.addEventListener('change',event=>{
  research.change(event);
  if(event.target.id!=='patch-file')return;const file=event.target.files?.[0];if(!file)return;
  action('원본을 검증하고 패치를 적용하는 중…',async()=>{
    if(file.size>10*1024*1024)throw new Error('UI 패치 업로드는 10 MiB 이하 파일을 지원합니다.');let patch;try{patch=JSON.parse(await file.text());}catch{throw new Error('유효한 패치 JSON 파일이 아닙니다.');}
    await api('/patch',{patch});await refreshAfterEdit();toast('원본 검증 후 패치를 적용했습니다.');
  });
});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&state.menu){state.menu=false;render();}});
let bootTimer=null, bootPending=false;
async function boot(){
  if(bootPending)return;
  bootPending=true;clearTimeout(bootTimer);
  try{
    await loadState();await loadModels();
    if(state.server.model){await loadTensors();state.tensor=state.tensors.find(t=>t.shape?.length===2&&t.editable!==false)?.name||state.tensors[0]?.name;await loadView(true);}
    render();
  }catch(error){
    if(error.status===409){
      try{
        state.server=await api('/session');
        const response=await api('/jobs');
        const active=response.jobs.filter(job=>['queued','running'].includes(job.status));
        $('#app').innerHTML=`<div class="error-screen"><div class="page-kicker">RESEARCH IN PROGRESS</div><h1>모델에서 실험을 진행하고 있습니다.</h1><p>작업이 끝나면 화면을 자동으로 엽니다. 진행 중인 작업을 취소할 수도 있습니다.</p>${active.map(job=>`<p>${esc(job.kind)} · ${job.status==='running'?'실행 중':'대기 중'} <button data-boot-cancel="${esc(job.id)}" ${job.cancel_requested?'disabled':''}>${job.cancel_requested?'취소 요청됨':'작업 취소'}</button></p>`).join('')}<button class="primary" id="retry-boot">다시 확인</button></div>`;
        $('#retry-boot').onclick=boot;
        document.querySelectorAll('[data-boot-cancel]').forEach(button=>{button.onclick=async()=>{
          button.disabled=true;
          try{await api('/jobs/'+button.dataset.bootCancel+'/cancel',{});toast('취소를 요청했습니다. 진행 중인 계산이 안전하게 끝나면 반영됩니다.');}
          catch(cancelError){toast(cancelError.message,true);button.disabled=false;}
          await boot();
        };});
        bootTimer=setTimeout(boot,1000);
        return;
      }catch(sessionError){error=sessionError;}
    }
    $('#app').innerHTML=`<div class="error-screen"><div class="page-kicker">CONNECTION REQUIRED</div><h1>로컬 서버에 연결하지 못했습니다.</h1><p>${esc(error.message)}</p><p>Neural Weight Lab 서버가 실행 중인지 확인한 뒤 다시 연결하세요.</p><button class="primary" id="retry-boot">다시 연결</button></div>`;
    $('#retry-boot').onclick=boot;
  }finally{bootPending=false;}
}
boot();
