/* Local influence studies use the serialized job queue. All drafts stay in this tab. */
window.NWLInfluence = function ({state,api,esc,count,bytes,time,render,toast,icon,openWeight,openStudio,openTool,followRoute}) {
  const row = (prompt='',target='',group='target',split='discover') => ({prompt,target,group,split});
  const copyExamples=rows=>rows.map(x=>({...x}));
  const presets = {
    demo: [row('1 + 1 = ','2','addition'),row('3 + 3 = ','6','addition'),
      row('2 + 2 = ','4','addition','holdout'),row('1 + 2 = ','3','addition','holdout'),row('hello ','w','greeting','control')],
    facts: [row('The capital of France is',' Paris','capitals'),row('Japan’s capital is',' Tokyo','capitals'),
      row('The capital city of Italy is',' Rome','capitals','holdout'),row('The capital of Spain is',' Madrid','capitals','holdout'),row('2 + 3 =',' 5','addition','control')],
    math: [row('The sum of 17 and 8 is',' 25','addition'),row('14 + 5 =',' 19','addition'),
      row('Add 21 to 12. The result is',' 33','addition','holdout'),row('7 + 24 =',' 31','addition','holdout'),row('The capital of Japan is',' Tokyo','capitals','control')],
    code: [row('def square(x):\n    return',' x * x','Python'),row('def add(x, y):\n    return',' x + y','Python'),
      row('def subtract(a, b):\n    return',' a - b','Python','holdout'),row('def double(x):\n    return',' x * 2','Python','holdout'),row('The opposite of hot is',' cold','language','control')],
    blank: [row()]
  };
  const modes = {find:'Find weights',inspect:'Inspect weights',search:'Search saved'};
  const splits = {discover:'Discovery',holdout:'Holdout',control:'Control'};
  const running = job => ['queued','running'].includes(job?.status);
  const coord = w => w.tensor+'['+w.indices.join(', ')+']';
  const token = value => esc(value === '' ? '(empty)' : String(value ?? '').replaceAll(' ','␣').replaceAll('\n','↵').replaceAll('\t','⇥'));
  const fmt = value => value===0?'0':Math.abs(value)<0.0001?value.toExponential(2):Number(value.toPrecision(4)).toString();
  const signed = n => (n>0?'+':'')+fmt(n);
  const pct = p => (p*100).toLocaleString('en-US',{maximumSignificantDigits:4})+'%';
  const sign = d => d>0?'positive':d<0?'negative':'muted';
  const option = (id,label,selected) => `<option value="${esc(id)}" ${selected===id?'selected':''}>${esc(label)}</option>`;
  const action = (key,label,extra='',style='small') => `<button type="button" class="${style}" data-impact="${key}" ${extra}>${label}</button>`;
  let s={}, timer;
  function reset() {
    clearTimeout(timer);
    const demo = state.server?.runtime?.demo;
    s = {mode:'find',section:'plan',coords:[],scope:'',examples:copyExamples(demo?presets.demo:presets.facts),
      top_k:demo?4:2,pairs:1,percent:10,generation_tokens:demo?4:0,format:'raw',system:'',template:'',thinking:'',
      query:'',selected:0,test:'zero',sort:'discovery',error:'',pending:false,job:null};
  }
  function ensure() {
    if (!s.mode) reset();
  }
  function isCurrent() {
    return s.origin?.session_id===state.server.session_id && s.origin.model_revision===state.server.model.revision;
  }
  function addSelection() {
    const w = {tensor:state.tensor,indices:[...state.selection.indices]};
    if (!s.coords.some(other=>coord(other)===coord(w)) && s.coords.length<16) s.coords.push(w);
  }
  function pick() {
    ensure();
    if (running(s.job)) throw new Error('Wait for the active map to finish before changing the selection.');
    s.coords=[];addSelection();s.mode='inspect';s.section='plan';s.error='';
  }
  function settings() {
    const manual = s.mode==='inspect';
    return {examples:s.examples,scope:manual?'':s.scope.trim(),coordinates:manual?s.coords:[],
      top_k:manual?1:Number(s.top_k),fraction:Number(s.percent)/100,pairs:Number(s.pairs),
      generation_tokens:Number(s.generation_tokens),prompt_format:{mode:s.format,system:s.format==='chat'?s.system:'',
        template_name:s.format==='chat'&&s.template?s.template:null,
        enable_thinking:s.format==='chat'&&s.thinking?s.thinking==='on':null}};
  }
  function cost() {
    const n = s.mode==='inspect'?s.coords.length:Number(s.top_k);
    const interventions = 3*n+Math.min(Number(s.pairs),n*(n-1)/2);
    const passes = (interventions+1)*s.examples.length*Math.max(1,Number(s.generation_tokens));
    const screening = s.mode==='inspect'?'':` + ${s.examples.filter(x=>x.split==='discover').length} discovery passes with gradients`;
    return `<span class="${passes>8192?'negative':''}">Up to ${count(passes)} forward passes${screening}${passes>8192?' · Reduce to 8,192 forwards':''}</span>`;
  }
  function exampleFields() {
    return s.examples.map((x,i)=>{
      const name = (key,label) => `data-row="${i}" data-part="${key}" aria-label="${label} ${i+1}"`;
      return `<div class="impact-example">
        <label>Prompt<textarea rows="1" maxlength="8192" ${name('prompt','Prompt')}>${esc(x.prompt)}</textarea></label>
        <label>Target continuation<textarea required rows="1" maxlength="2048" ${name('target','Target')}>${esc(x.target)}</textarea></label>
        <label>Behavior<input required maxlength="80" value="${esc(x.group)}" ${name('group','Behavior')}></label>
        <label>Use for<select ${name('split','Use for')}>${Object.entries(splits).map(([key,label])=>option(key,label,x.split)).join('')}</select></label>
        ${action('remove',icon('cross'),`data-i="${i}" aria-label="Remove example ${i+1}" ${s.examples.length===1?'disabled':''}`,'impact-remove ghost')}
      </div>`;
    }).join('');
  }
  function plan() {
    const manual = s.mode==='inspect', demo = state.server.runtime?.demo;
    const choices = demo?{demo:'Demo addition',blank:'Blank'}:{facts:'Capitals',math:'Addition',code:'Python',blank:'Blank'};
    const numberField = (key,label,min,max,step=1)=>`<label>${label}<input required type="number" min="${min}" max="${max}" step="${step}" data-plan="${key}" value="${esc(s[key])}"></label>`;
    const costInfo=state.server.runtime?.compatibility?.resources;
    return `<form id="impact-plan" class="panel">
      ${manual?`<div class="impact-section">
        <div class="impact-line"><h2>Selected weights</h2>
          ${action('choose','Choose in Weights')}${state.selection?action('add-coordinate','Add current cell',s.coords.length>=16?'disabled':''):''}</div>
        ${s.coords.map((w,i)=>`<div class="impact-line"><code>${esc(coord(w))}</code>${action('remove-coordinate','Remove',`data-i="${i}" aria-label="Remove coordinate ${i+1}"`,'small ghost')}</div>`).join('')}
        <p class="caption">Select up to 16 cells. Choose another in Weights, then return here and add the current cell.</p>
      </div>`:''}
      <div class="impact-section">
        <div class="impact-line"><h2>${manual?'Where does each weight matter?':'Which weights influence these answers?'}</h2>
          <select aria-label="Replace examples with a preset" id="impact-preset"><option value="">Load examples…</option>${Object.entries(choices).map(([id,title])=>option(id,title)).join('')}</select>
        </div>
        <p class="muted">Enter the answer you want to test, including any leading space. Only discovery rows choose candidates.</p>
        ${exampleFields()}
        <div class="impact-line">${action('add','+ Add example',s.examples.length>=64?'disabled':'')}
          <span class="caption">Use holdout for new prompts about the same behavior and control for unrelated tasks.</span></div>
      </div>
      <div class="impact-section">
        <div class="impact-options">
          ${manual?'':numberField('top_k','Weights to test',1,16)}
          ${numberField('generation_tokens','Generate tokens (0–16)',0,16)}
          <label>Prompt format<select data-plan="format">${option('raw','Raw text',s.format)}${option('chat','Native chat template',s.format)}</select></label>
        </div>
        ${s.format==='chat'?`<label>System message (optional)<textarea rows="2" data-plan="system" maxlength="2048">${esc(s.system)}</textarea></label>
          <div class="impact-options"><label>Named template (optional)<input maxlength="128" data-plan="template" value="${esc(s.template)}"></label>
          <label>Thinking (if supported)<select data-plan="thinking">${option('','Template default',s.thinking)}${option('on','On',s.thinking)}${option('off','Off',s.thinking)}</select></label></div>`:''}
        <details data-disclosure="impact-options"><summary>${manual?'Step and pair settings':'Search scope, step and pair settings'}${!manual&&s.scope?' · Limited search':''}</summary>
          ${manual?'':`<label>Tensor name or layer prefix<input data-plan="scope" maxlength="2048" placeholder="All supported projections" value="${esc(s.scope)}"></label>
            ${action('use-tensor','Use current tensor')} ${action('clear-scope','Search all projections')}`}
          <div class="impact-options">${numberField('percent','Increase and decrease (%)',0.01,100,0.01)}
            ${numberField('pairs','Pairs to zero together',0,8)}</div>
          <p class="caption">Steps use the absolute weight with a 0.001 floor. Pairs follow the candidate order. Set generation to 0 to measure scores and the next token only.</p>
        </details>
        ${!manual&&s.scope?`<p>Scoped to <code>${esc(s.scope)}</code></p>`:''}
        <div class="impact-line"><div><strong id="impact-cost">${cost()}</strong>
          <div class="caption">${costInfo?.estimated_parameter_bytes?`${bytes(costInfo.estimated_parameter_bytes)} of weights · ${esc(costInfo.compute_dtype)} · `:''}Requires additional working memory. Temporary changes are restored.</div>
        </div><button class="primary" type="submit" ${s.pending?'disabled':''}>${icon('graph')}${manual?'Measure selected weights':'Find and test weights'}</button></div>
      </div></form>`;
  }

  function history() {
    const data = s.pending ? null : s.search;
    return `<section class="panel impact-section">
      <h2>Find previous measurements</h2>
      <form id="impact-search" class="impact-line"><label>Behavior, prompt, token or coordinate
        <input data-plan="query" type="search" maxlength="256" placeholder="Try addition or head.weight[5,1]" value="${esc(s.query)}"></label>
        <button type="submit" class="primary" ${s.pending?'disabled':''}>${icon('search')}${s.pending?'Searching…':'Search saved'}</button></form>
      ${data?`<p class="caption">${data.hits.length} of ${count(data.total_matches)} matches across ${data.scanned_records} recent maps. ${data.truncated?'Showing a limited search. Try a more specific query.':''}</p>
        ${data.hits.map((hit,i)=>`<button type="button" class="impact-hit" data-impact="open" data-i="${i}"><strong>${esc(coord(hit))}</strong>
          <span>${esc(hit.summary)}</span><small>${esc(hit.checkpoint)} · r${hit.model_revision} · ${time(hit.created_at)} · ${hit.session_id===state.server.session_id&&hit.model_revision===state.server.model.revision?'Current':'Historical'}</small></button>`).join('')}
        ${data.hits.length?'':'<p>No saved weights match. Clear the search to see recent maps, or run a new study.</p>'}`:'<p>Search the local experiment history. Leave the field empty to show recent measurements.</p>'}
    </section>`;
  }

  function pathway(r) {
    const {coverage:c,modules,layers} = r.discovery;
    if (c.method==='manual') return '<p class="caption">Direct measurement of the selected coordinates. No screening was used.</p>';
    return `<details data-disclosure="impact-path">
      <summary>Screened ${count(c.observed_coordinates)} coordinates in ${c.observed_tensors} projections · See layers and channels</summary>
      <p>${esc(c.ranking)} ${esc(c.module_ranking)} ${c.unobserved_tensors} scoped projections had no trace.
        ${count(c.checkpoint_tensors-c.checkpoint_eligible_tensors)} checkpoint tensors fall outside automatic discovery.
        Shared, unsupported and inactive paths can have effects this search misses.</p>
      ${layers.length?`<h3>Layers by observed mean sensitivity</h3>
        <div class="impact-layers">${layers.map(x=>`<div title="${esc(x.strongest_tensor)}"><span>Layer ${x.layer}</span><meter aria-label="Layer ${x.layer} score" min="0" max="${layers[0].score||1}" value="${x.score}"></meter><span>${fmt(x.score)}</span></div>`).join('')}</div>`:''}
      <h3>Strongest projections</h3>
      <div class="impact-scroll">${modules.map((x,i)=>`<div class="impact-line"><div><code>${esc(x.tensor)}</code>
        <div class="caption">${fmt(x.score)} · Output channel ${x.axis.index}${x.attention_head?' · Head '+x.attention_head.index:''}${x.mlp_neuron?' · MLP neuron '+x.mlp_neuron.index:''}</div></div>
        ${isCurrent()?action('narrow','Search this tensor',`data-i="${i}"`):''}</div>`).join('')}</div>
      </details>`;
  }
  function ranking(r) {
    const rows = r.weights.map((w,i)=>({w,i,score:w.profile.discovery_effect}));
    const maximum = Math.max(...rows.map(x=>x.score))||1;
    if (s.sort==='control') rows.sort((a,b)=>a.w.profile.control_peak_tv-b.w.profile.control_peak_tv||b.score-a.score);
    else if (s.sort==='delta') rows.sort((a,b)=>b.score-a.score);
    return `<div class="impact-ranking"><h2>${rows.length} tested ${rows.length===1?'weight':'weights'}</h2>
      <label>Sort by<select data-plan="sort">
      ${option('discovery',r.settings.coordinates.length?'Selection order':'Screening score',s.sort)}
      ${option('delta','Largest target shift',s.sort)}
      ${r.weights[0].profile.control_count?option('control','Least control impact',s.sort):''}</select></label>
      <p class="caption">Bar length shows the largest group mean absolute change in discovery target score when zeroed.</p>
      <div class="impact-ranks">${rows.map(({w,i,score})=>`<button type="button" data-impact="select" data-i="${i}" aria-pressed="${s.selected===i}">
        <span>${esc(w.tensor)}</span><strong>[${esc(w.indices.join(', '))}]</strong>
        <span class="impact-signal"><meter aria-label="Discovery effect" min="0" max="${maximum}" value="${score}"></meter>${fmt(score)}</span>
        <small>${esc(w.profile.primary_group)}${w.profile.control_count?` · Control TV ${fmt(w.profile.control_peak_tv)}`:''}</small></button>`).join('')}</div>
    </div>`;
  }
  function changeRow(x,i,r,after,max) {
    const before=r.baseline[i], d=after.delta;
    const p = r.prompt_manifest.examples[i];
    const top = o => `<code>${token(o.top)}</code> ${pct(o.top_probability)}`;
    const diff = Math.min(50,Math.abs(d)*50/max);
    return `<details class="impact-case" data-disclosure="impact-row-${i}">
      <summary>
        <span class="impact-prompt"><small>${splits[x.split]} · ${esc(x.group)}</small><code>${esc(x.prompt)}<b>${esc(x.target)}</b></code></span>
        <span class="impact-bar ${sign(d)}"><svg viewBox="0 0 100 10" aria-hidden="true" preserveAspectRatio="none">
          <rect x="${d<0?50-diff:50}" y="2" width="${diff}" height="6" fill="currentColor"></rect>
          <path d="M50 0 V10" stroke="currentColor" vector-effect="non-scaling-stroke"/></svg>${signed(d)}</span>
      </summary>
      <div class="impact-observation"><div class="impact-comparison">${[before,after].map((o,j)=>`<div>
        <h3>${j?'After':'Before'}</h3>${o.completion!=null?`<pre>${esc(o.completion||'(empty)')}</pre>`:''}
        <p>Top token ${top(o)}</p><p>Target first token ${pct(o.target_probability)}</p>
        <p>Mean log probability ${fmt(o.score)}</p></div>`).join('')}</div>
      <p>Next-token distribution change (TV) <strong>${fmt(after.tv)}</strong></p>
      ${after.token_changes.length?`<h3>Largest probability shifts</h3>${after.token_changes.map(t=>`<div class="impact-line"><code>${token(t.text)} <small>#${esc(t.id)}</small></code><span>${pct(t.before)} → ${pct(t.after)}</span>
        <span class="${sign(t.delta)}">${signed(100*t.delta)} pp</span></div>`).join('')}`:'<p>No next-token probability shifts measured.</p>'}
      ${p.rendered_prompt!==x.prompt?`<details><summary>Formatted input</summary><pre>${esc(p.rendered_prompt)}</pre></details>`:''}
      </div>
    </details>`;
  }
  function detail(r) {
    const w=r.weights[s.selected], p=w.profile, connection=w.connection;
    const tests={zero:'Zero',plus:'Increase',minus:'Decrease'};
    const measured=w[s.test], max=Math.max(...measured.observations.map(x=>Math.abs(x.delta)))||1;
    const pairs=r.pairs.filter(pair=>pair.members.includes(s.selected));
    const candidate=r.discovery.candidates[s.selected];
    const module=candidate.module;
    return `<section class="impact-detail">
      <div class="impact-line"><h2 tabindex="-1" id="impact-coordinate">${esc(coord(w))}</h2>
        ${isCurrent()?action('studio','Try in studio'):''}
        ${isCurrent()?action('matrix','Open in Weights '+icon('arrow')):''}</div>
      ${connection?`<p>Direct ${esc(connection.role)} connection to token <code>${connection.token===null?'#'+connection.token_id:token(connection.token)}</code> (#${connection.token_id}).</p>`:''}
      <div class="impact-conclusion"><strong>${esc(p.summary)}</strong>
        <p>${p.top_changes} of ${r.examples.length} top tokens changed when zeroed. ${p.holdout_count&&p.holdout_same_direction!==null?
          `${p.holdout_same_direction} of ${p.holdout_count} same-behavior holdouts matched the mean discovery direction.`:'No directional holdout check for this group.'}
          ${p.control_count?`Peak control TV ${fmt(p.control_peak_tv)} across ${p.control_count} ${p.control_count===1?'input':'inputs'}.`:'No control inputs.'}</p>
      </div>
      <div class="impact-line"><div class="toggle-group" role="group" aria-label="Intervention">
        ${Object.entries(tests).map(([id,label])=>action('test',label,`data-test="${id}" aria-pressed="${id===s.test}"`,id===s.test?'active':'')).join('')}</div>
        <code>${fmt(w.value)} → ${fmt(measured.values[0])}</code></div>
      ${!measured.changed?'<p class="info-note">This value stayed the same after rounding. Try a larger step.</p>':''}
      <p class="caption">Open a prompt for token probabilities and outputs. Bars show the change in target log probability. Left is lower, right is higher.</p>
      ${r.examples.map((x,i)=>changeRow(x,i,r,measured.observations[i],max)).join('')}
      <details data-disclosure="impact-groups"><summary>Effects by behavior</summary>
        ${p.groups.map(g=>`<div class="impact-group"><strong>${esc(g.group)} · ${splits[g.split]} (${g.count})</strong>
        <p>Mean score change · Zero ${signed(g.mean_delta)} · Increase ${signed(g.mean_plus)} · Decrease ${signed(g.mean_minus)}</p>
        <p>Zeroing raised ${g.increases}, lowered ${g.decreases} and left ${g.unchanged} unchanged.</p></div>`).join('')}</details>
      ${pairs.length?`<details data-disclosure="impact-pairs"><summary>Pair interactions (${pairs.length})</summary>
        <p>Joint zeroing score change minus both individual changes. A nonzero residual indicates a departure from additivity on this score.</p>
        ${pairs.map(pair=>{
          const other=pair.members.find(n=>n!==s.selected);
          return `<div class="impact-group">With ${action('select',esc(coord(r.weights[other])),`data-i="${other}"`)}
            ${pair.interaction.map((d,i)=>`<div class="impact-line"><code>${esc(r.examples[i].prompt)}</code><span>Joint ${signed(pair.zero.observations[i].delta)} · Residual ${signed(d)}</span></div>`).join('')}</div>`;
        }).join('')}</details>`:''}
      ${isCurrent()&&module?`<details data-disclosure="impact-tools"><summary>Trace this projection</summary>
        <p>Open <code>${esc(module)}</code> in Advanced tools. Review the prompts and feature settings before running. SAE training needs two discovery and two holdout examples.</p>
        <div class="impact-line">${action('patch','Activation patching')}${action('sae','Sparse autoencoder')}</div>
      </details>`:''}
    </section>`;
  }
  function results() {
    const r=s.result;
    return `<section class="panel impact-section" id="impact-results">
      <div class="impact-line"><div><h2>${esc(s.origin.checkpoint)} · Revision ${r.revision}</h2><p class="caption">${esc(r.runtime_provenance.compute_dtype)} · ${esc(r.runtime_provenance.device)} · ${r.restoration.verified_coordinates} coordinates restored</p></div>
        ${action('download',icon('down')+'Download JSON')}</div>
      ${!isCurrent()?'<p class="callout warning">Historical measurement. The active session or revision differs. Editing and tracing are unavailable.</p>':''}
      ${r.journal_warning?`<p role="alert" class="callout warning">${esc(r.journal_warning)}</p>`:''}
      ${pathway(r)}
      <div class="impact-map">${ranking(r)}${detail(r)}</div>
      <p class="caption">${esc(r.interpretation)} TV ranges from 0 (identical) to 1 (disjoint). Scores use mean target token log probability.</p>
    </section>`;
  }

  function progress() {
    const job=s.job, p=job.progress;
    const name=job.cancel_requested?'Restoring weights…':({screening:'Screening projections',preflight:'Preparing model and inputs',probing:'Testing weight changes',completed:'Saving evidence'})[p?.phase]||'Waiting for the worker';
    return `<div class="impact-line"><div role="status"><strong>${name}</strong> ${p?`${count(p.completed_tasks)} / ${count(p.total_tasks)}`:''}</div>
      ${action('cancel','Cancel',job.cancel_requested?'disabled':'')}</div>
      <progress aria-label="Current phase" ${p?`value="${p.completed_tasks}" max="${p.total_tasks}"`:''}></progress>
      ${s.lost?action('retry','Retry status'):''}
      <p class="caption">You can leave this page while the local job runs. Cancellation waits for active computations and restoration.</p>`;
  }
  function view() {
    ensure();
    const ready=state.server.runtime?.available;
    return `<div class="impact">
      <div class="impact-tabs" role="group" aria-label="Influence tools">
        ${Object.entries({...modes,...(s.result?{result:'Results'}:{})}).map(([key,label])=>action('mode',label,
          `data-mode="${key}" aria-pressed="${(s.section==='result'?'result':s.mode)===key}" ${running(s.job)||s.pending?'disabled':''}`,
          (s.section==='result'?'result':s.mode)===key?'active':'')).join('')}
      </div>
      ${s.error?`<div role="alert" class="callout warning"><p>${esc(s.error)}</p></div>`:''}
      ${running(s.job)?`<section id="impact-running" class="panel impact-section">${progress()}</section>`:
        s.section==='result'?results():s.mode==='search'?history():!ready?`<div class="panel impact-section">
          <h2>Execution is unavailable</h2><p>${esc(state.server.runtime?.reason)}</p>
          <p>For a large unquantized checkpoint, review your memory budget and parameter limit before starting the server. Uniform half-precision weights can use <code>--execution-dtype native</code>.</p>
          <button data-action="tab" data-tab="start">Check requirements</button></div>`:plan()}
    </div>`;
  }
  function show() {
    if (state.tab==='influence') render();
  }
  function fail(error) {
    s.error=error.message||String(error);
    if (error.status===409) s.error+=' Refresh the workspace before trying again.';
    show();
  }
  function reveal(result,origin,index=0) {
    if (result?.schema!=='nwl-influence-map-v1'||!result.weights?.[index]) throw new Error('This record has no compatible weight map.');
    s.origin=origin;s.result=result;s.selected=index;s.sort='discovery';s.test='zero';s.section='result';
    const first=result.weights[index].zero.observations;
    const peak=first.reduce((best,x,i)=>Math.abs(x.delta)>Math.abs(first[best].delta)?i:best,0);
    // Avoid reviving open case rows from an earlier report.
    document.querySelectorAll('.impact-case').forEach(node=>node.removeAttribute('data-disclosure'));
    result.examples.forEach((_,i)=>{state.disclosures['impact-row-'+i]=i===peak;});
    show();
  }
  function accept(job) {
    ensure();
    if (job.session_id!==state.server.session_id) return;
    s.job={...job,result:undefined};s.lost=false;s.error='';
    if (running(job)) {
      clearTimeout(timer);
      timer=setTimeout(()=>poll(job.id),650);
      const panel=document.querySelector('#impact-running');
      if (panel) {
        const focused=panel.contains(document.activeElement);
        panel.innerHTML=progress();
        if(focused)panel.querySelector('button:enabled')?.focus({preventScroll:true});
      } else show();
    } else if (job.status==='succeeded') {
      reveal(job.result,{...job,checkpoint:state.server.model.name||'Current checkpoint'});
      if(state.tab==='influence')followRoute();
      else toast('Influence map ready. Open Influence map to review it.');
    } else {
      s.section='plan';s.error=job.error||'The measurement was interrupted.';show();
    }
  }
  async function poll(id) {
    try{
      const job=await api('/jobs/'+id);
      if (s.job?.id===id&&running(s.job)) accept(job);
    } catch(error) {
      if (s.job?.id!==id||!running(s.job))return;
      if(error.status===404)s.job=null;
      s.lost=true;fail(error);
    }
  }
  async function resume() {
    ensure();
    if (s.job||s.section==='result') return;
    const jobs=await api('/jobs');
    const pending=jobs.jobs.find(j=>j.session_id===state.server.session_id&&j.kind==='influence'&&running(j));
    if (pending) accept(pending);
  }
  async function submit(search=false) {
    if (s.pending||running(s.job)) return;
    const current=s, session=state.server.session_id;
    try {
      s.error='';s.pending=true;
      if (search) {
        s.search=null;show();
        const response=await api('/influence/history?'+new URLSearchParams({query:s.query}));
        if (s===current)s.search=response;
        return;
      }
      if (s.mode==='inspect'&&!s.coords.length) throw new Error('Select at least one cell in Weights first.');
      if (!s.examples.some(x=>x.split==='discover')) throw new Error('Use at least one discovery example.');
      const payload=settings();
      const n=payload.coordinates.length||payload.top_k;
      if ((1+3*n+Math.min(payload.pairs,n*(n-1)/2))*s.examples.length*Math.max(1,payload.generation_tokens)>8192)
        throw new Error('Reduce weights, examples or generated tokens to fit the 8,192 forward-pass limit.');
      const job=await api('/jobs',{kind:'influence',session_id:session,revision:state.server.model.revision,payload});
      if (s===current) accept(job);
    } catch(error) {
      if (s===current) fail(error);
    } finally {
      if (s===current){s.pending=false;show();}
    }
  }
  function input(el,commit=false) {
    if(el.dataset.part) s.examples[Number(el.dataset.row)][el.dataset.part]=el.value;
    else if(el.dataset.plan) s[el.dataset.plan]=el.value;
    else if(commit&&el.id==='impact-preset'&&el.value){
      s.examples=copyExamples(presets[el.value]);s.error='';show();return;
    } else return;
    const line=document.querySelector('#impact-cost');
    if (line)line.innerHTML=cost();
    if(commit&&['format','sort'].includes(el.dataset.plan))show();
  }
  async function click(btn) {
    const key=btn.dataset.impact, i=Number(btn.dataset.i), current=s;
    try {
      s.error='';
      if(key==='mode') {
        const mode=btn.dataset.mode;
        if(mode==='result')s.section='result';
        else {
          s.mode=mode;s.section='plan';
          if(s.mode==='inspect'&&!s.coords.length&&state.selection)addSelection();
          if(mode==='search'&&!s.query){show();return submit(true);}
        }
      }
      if(key==='add'){s.examples.push(row('','',s.examples[0].group));show();document.querySelector(`[data-row="${s.examples.length-1}"][data-part="prompt"]`)?.focus();return;}
      if(key==='remove')s.examples.splice(i,1);
      if(key==='remove-coordinate')s.coords.splice(i,1);
      if(key==='add-coordinate')addSelection();
      if(key==='use-tensor')s.scope=state.tensor;
      if(key==='clear-scope')s.scope='';
      if(key==='choose'){document.querySelector('.side-nav [data-tab="explorer"]').click();return;}
      if(key==='open'){
        const hit=s.search.hits[i];
        const record=await api('/experiments/'+encodeURIComponent(hit.id));
        if(s!==current)return;
        reveal(record.result,record,hit.coordinate_index);
        if(state.tab==='influence')followRoute();
        return;
      }
      if(key==='cancel'){
        const id=s.job.id, job=await api('/jobs/'+id+'/cancel',{});
        if(s.job?.id===id&&running(s.job))accept(job);
        return;
      }
      if(key==='retry')return poll(s.job.id);
      if(key==='select'){
        s.selected=i;show();
        const heading=document.querySelector('#impact-coordinate');
        heading?.focus({preventScroll:true});
        if(heading?.getBoundingClientRect().top>window.innerHeight*0.7)heading.scrollIntoView({block:'start'});
        return;
      }
      if(key==='test')s.test=btn.dataset.test;
      if(key==='download'){
        const url=URL.createObjectURL(new Blob([JSON.stringify(s.result,null,2)],{type:'application/json'}));
        const a=document.createElement('a');a.href=url;a.download='influence-r'+s.result.revision+'.json';a.click();
        setTimeout(()=>URL.revokeObjectURL(url),1000);return;
      }
      if(key==='narrow'&&isCurrent()) {
        s.mode='find';s.scope=s.result.discovery.modules[i].tensor;s.section='plan';
        s.examples=copyExamples(s.result.examples);
        const {prompt_format:f,top_k,pairs,generation_tokens,fraction}=s.result.settings;
        Object.assign(s,{top_k,pairs,generation_tokens,percent:Number((fraction*100).toPrecision(13)),
          format:f.mode,system:f.system,template:f.template_name||'',thinking:f.enable_thinking==null?'':f.enable_thinking?'on':'off'});
        show();followRoute();return;
      }
      if(key==='studio'&&isCurrent())return await openStudio(s.result.weights[s.selected],s.result.examples);
      if(key==='matrix'&&isCurrent())return await openWeight(s.result.weights[s.selected]);
      if(['patch','sae'].includes(key)&&isCurrent())return await openTool(key,s.result,s.selected);
      show();
    }catch(error){if(s===current)fail(error);}
  }
  document.addEventListener('submit',event=>{
    if(!['impact-plan','impact-search'].includes(event.target.id))return;
    event.preventDefault();submit(event.target.id==='impact-search');
  });
  document.addEventListener('click',event=>{
    const btn=event.target.closest('[data-impact]');
    if (btn&&!btn.disabled) {event.preventDefault();click(btn);}
  });
  document.addEventListener('input',event=>{if(event.target.closest('.impact'))input(event.target);});
  document.addEventListener('change',event=>{if(event.target.closest('.impact'))input(event.target,true);});
  function prepare(coords,examples) {
    if (running(s.job)||s.pending) throw new Error('Wait for the current measurement to finish.');
    reset();
    s.mode='inspect';
    s.coords=coords.map(({tensor,indices})=>({tensor,indices:[...indices]}));
    s.examples=examples.map(x=>({...x,split:x.split ?? 'discover'}));
    s.pairs=coords.length===2?1:0;
    s.generation_tokens=0;
  }
  async function evidence(hit) {
    if (running(s.job)||s.pending) throw new Error('Wait for the current measurement to finish.');
    const current=s,record=await api('/experiments/'+encodeURIComponent(hit.id));
    if(s!==current) throw new Error('The workspace changed. Open the saved result again.');
    reset();
    reveal(record.result,record,hit.coordinate_index);
  }
  return {view,reset,pick,accept,resume,prepare,evidence};
};
