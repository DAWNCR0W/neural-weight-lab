/* Local influence studies use the serialized job queue. All drafts stay in this tab. */
window.NWLInfluence = function ({state,api,esc,count,bytes,time,render,toast,icon,openWeight,openStudio,openTool,followRoute}) {
  const t = window.NWLI18n?.translator('influence') ??
    ((key, values={}) => String(key ?? '').replace(/\{(\w+)\}/g,(part,name)=>values[name]??part));
  const tx = (key,values) => esc(t(key,values));
  const rich = (key,parts) => t(key).split(/(\{\w+\})/).map((part,i) => {
    const name = part.slice(1,-1);
    return i%2&&Object.hasOwn(parts,name)?parts[name]:esc(part);
  }).join('');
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
  const token = value => esc(value === '' ? t('(empty)') : String(value ?? '').replaceAll(' ','␣').replaceAll('\n','↵').replaceAll('\t','⇥'));
  const fmt = value => value===0?'0':Math.abs(value)<0.0001?value.toExponential(2):Number(value.toPrecision(4)).toString();
  const signed = n => (n>0?'+':'')+fmt(n);
  const pct = p => {
    const locale=window.NWLI18n?.locale||'en';
    return locale==='en'?(p*100).toLocaleString('en-US',{maximumSignificantDigits:4})+'%'
      :Number(p).toLocaleString(locale,{style:'percent',maximumSignificantDigits:4});
  };
  const sign = d => d>0?'positive':d<0?'negative':'muted';
  const option = (id,label,selected) => `<option value="${esc(id)}" ${selected===id?'selected':''}>${esc(label)}</option>`;
  const action = (key,label,extra='',style='small') => `<button type="button" class="${style}" data-impact="${key}" ${extra}>${label}</button>`;
  const textareaProbe=document.createElement('template');
  textareaProbe.innerHTML='<textarea>\n</textarea>';
  const stripsFirstNewline=textareaProbe.content.querySelector('textarea').value==='';
  const textarea=value=>(stripsFirstNewline&&value.startsWith('\n')?'\n':'')+esc(value);
  let s={}, timer;
  function reset() {
    clearTimeout(timer);
    const demo = state.server?.runtime?.demo;
    s = {mode:'find',section:'plan',coords:[],scope:'',examples:copyExamples(demo?presets.demo:presets.facts),
      top_k:demo?4:2,pairs:1,percent:10,generation_tokens:demo?4:0,format:'raw',system:'',template:'',thinking:'',
      query:'',selected:0,test:'zero',sort:'discovery',splitFilter:'all',error:'',pending:false,job:null};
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
    if (running(s.job)) throw new Error(t('Wait for the active map to finish before changing the selection.'));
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
    const values={passes:count(passes),discovery:count(s.examples.filter(example=>example.split==='discover').length)};
    const message=s.mode==='inspect'?'Up to {passes} forward passes':'Up to {passes} forward passes + {discovery} discovery passes with gradients';
    return `<span class="${passes>8192?'negative':''}">${tx(message,values)}${passes>8192?' · '+tx('Reduce to 8,192 forwards'):''}</span>`;
  }
  function roleTotals() {
    const totals={discover:0,holdout:0,control:0};
    for (const example of s.examples) totals[example.split]++;
    return Object.entries(splits).map(([role,label])=>`<li><span>${tx(label)}</span><strong>${count(totals[role])}</strong></li>`).join('');
  }
  function exampleFields() {
    return s.examples.map((example,i)=>{
      const values={n:i+1};
      const name = (key,label) => `data-row="${i}" data-part="${key}" aria-label="${tx(label,values)}"`;
      return `<div class="impact-example">
        <label class="impact-example-prompt">${tx('Prompt')}<textarea rows="1" maxlength="8192" ${name('prompt','Prompt {n}')}>${textarea(example.prompt)}</textarea></label>
        <label class="impact-example-target">${tx('Target continuation')}<textarea required rows="1" maxlength="2048" ${name('target','Target {n}')}>${textarea(example.target)}</textarea></label>
        <label class="impact-example-group">${tx('Behavior')}<input required maxlength="80" value="${esc(example.group)}" ${name('group','Behavior {n}')}></label>
        <label class="impact-example-role">${tx('Use for')}<select ${name('split','Use for {n}')}>${Object.entries(splits).map(([key,label])=>option(key,t(label),example.split)).join('')}</select></label>
        ${action('remove',icon('cross'),`data-i="${i}" aria-label="${tx('Remove example {n}',values)}" ${s.examples.length===1?'disabled':''}`,'impact-remove ghost')}
      </div>`;
    }).join('');
  }
  function plan() {
    const manual = s.mode==='inspect', demo = state.server.runtime?.demo;
    const choices = demo?{demo:'Demo addition',blank:'Blank'}:{facts:'Capitals',math:'Addition',code:'Python',blank:'Blank'};
    const numberField = (key,label,min,max,step=1)=>`<label>${tx(label)}<input required type="number" min="${min}" max="${max}" step="${step}" data-plan="${key}" value="${esc(s[key])}"></label>`;
    const costInfo=state.server.runtime?.compatibility?.resources;
    return `<form id="impact-plan" class="impact-plan">
      <div class="impact-plan-inputs">
      ${manual?`<section class="panel impact-section impact-selected" aria-labelledby="impact-selected-heading">
        <h2 id="impact-selected-heading">${tx('Selected weights')}</h2>
        ${s.coords.length?`<ul class="impact-coordinates">${s.coords.map((w,i)=>`<li><code>${esc(coord(w))}</code>${action('remove-coordinate',tx('Remove'),`data-i="${i}" aria-label="${tx('Remove coordinate {n}',{n:i+1})}"`,'small ghost')}</li>`).join('')}</ul>`
          :`<p>${tx('Choose a cell in Weights to test how it affects these answers.')}</p>`}
        <div class="impact-actions">${action('choose',tx('Choose in Weights'))}${state.selection?action('add-coordinate',tx('Add current cell'),s.coords.length>=16?'disabled':''):''}</div>
      </section>`:''}
      <section class="panel impact-section impact-example-panel" aria-labelledby="impact-plan-heading">
        <div class="impact-line"><h2 id="impact-plan-heading">${tx(manual?'Where does each weight matter?':'Which weights influence these answers?')}</h2>
          <div class="impact-actions">
          <select aria-label="${tx('Replace examples with a preset')}" id="impact-preset"><option value="">${tx('Load examples…')}</option>${Object.entries(choices).map(([id,title])=>option(id,t(title))).join('')}</select>
          ${action('run-settings',tx('Run settings'),'','ghost small impact-run-shortcut')}
          </div>
        </div>
        <p class="muted">${tx('Enter a prompt and the answer to score. Keep any leading space in the answer.')}</p>
        <div class="impact-example-overview">
          <ul id="impact-example-counts" class="impact-role-totals" aria-label="${tx('Examples by role')}">${roleTotals()}</ul>
          <details class="impact-role-help" data-disclosure="impact-role-help"><summary>${tx('How are examples used?')}</summary>
            <p>${tx(manual?'Discovery examples describe the behavior you are testing.':'Only discovery examples choose weight candidates.')}</p>
            <p>${tx('Use holdout for new prompts about the same behavior and control for unrelated tasks.')}</p>
          </details>
        </div>
        <div class="impact-example-list">${exampleFields()}</div>
        <div class="impact-actions">${action('add',tx('+ Add example'),s.examples.length>=64?'disabled':'')}</div>
      </section>
      </div>
      <section class="panel impact-section impact-run-panel" aria-labelledby="impact-run-heading">
        <h2 id="impact-run-heading" tabindex="-1">${tx('Run settings')}</h2>
        <p>${tx(manual?'Each selected weight is changed and measured separately.':'Gradients suggest candidates. Each candidate is then changed and measured separately.')}</p>
        <div class="impact-options">
          ${manual?'':numberField('top_k','Weights to test',1,16)}
          ${numberField('generation_tokens','Generate tokens (0–16)',0,16)}
          <label>${tx('Prompt format')}<select data-plan="format">${option('raw',t('Raw text'),s.format)}${option('chat',t('Native chat template'),s.format)}</select></label>
        </div>
        ${s.format==='chat'?`<label>${tx('System message (optional)')}<textarea rows="2" data-plan="system" maxlength="2048">${textarea(s.system)}</textarea></label>
          <div class="impact-options"><label>${tx('Named template (optional)')}<input maxlength="128" data-plan="template" value="${esc(s.template)}"></label>
          <label>${tx('Thinking (if supported)')}<select data-plan="thinking">${option('',t('Template default'),s.thinking)}${option('on',t('On'),s.thinking)}${option('off',t('Off'),s.thinking)}</select></label></div>`:''}
        <details data-disclosure="impact-options"><summary>${tx(manual?'Step and pair settings':'Search scope, step and pair settings')}${!manual&&s.scope?' · '+tx('Limited search'):''}</summary>
          ${manual?'':`<label>${tx('Tensor name or layer prefix')}<input data-plan="scope" maxlength="2048" placeholder="${tx('All supported projections')}" value="${esc(s.scope)}"></label>
            <div class="impact-actions">${action('use-tensor',tx('Use current tensor'))} ${action('clear-scope',tx('Search all projections'))}</div>`}
          <div class="impact-options">${numberField('percent','Increase and decrease (%)',0.01,100,0.01)}
            ${numberField('pairs','Pairs to zero together',0,8)}</div>
          <p class="caption">${tx('Steps use the absolute weight with a 0.001 floor. Pairs follow the candidate order. Set generation to 0 to measure scores and the next token only.')}</p>
        </details>
        ${!manual&&s.scope?`<p class="impact-scope">${rich('Scoped to {tensor}',{tensor:`<code>${esc(s.scope)}</code>`})}</p>`:''}
        <div class="impact-run">
          <strong id="impact-cost">${cost()}</strong>
          <button class="primary" type="submit" ${s.pending?'disabled':''}>${icon('graph')}${tx(s.pending?'Starting measurement…':manual?'Measure selected weights':'Find and test weights')}</button>
          <p class="caption">${tx('Weights are restored after measurement.')}</p>
          ${costInfo?.estimated_parameter_bytes?`<p class="caption">${tx('{weightBytes} of weights · {dtype}',{weightBytes:bytes(costInfo.estimated_parameter_bytes),dtype:costInfo.compute_dtype})} · ${tx('Working memory is additional.')}</p>`:''}
        </div>
      </section></form>`;
  }

  function summaryText(summary) {
    const mixed = /^Mixed effects on (.*)\. Zeroing raised some target scores and lowered others\.$/s.exec(summary);
    if (mixed) return tx('Mixed effects on {group}. Zeroing raised some target scores and lowered others.',{group:mixed[1]});
    const directional = /^Zeroing (raised|lowered) target scores for (.*) on (\d+) of (\d+) discovery inputs\.$/s.exec(summary);
    if (directional) {
      const [,direction,group,changed,total]=directional;
      return tx(direction==='raised'?'Zeroing raised target scores for {group} on {changed} of {total} discovery inputs.'
        :'Zeroing lowered target scores for {group} on {changed} of {total} discovery inputs.',{group,changed,total});
    }
    return tx(summary);
  }
  function profileText(profile) {
    const main=profile.groups.find(group=>group.split==='discover'&&group.group===profile.primary_group);
    if (!main||!Number.isInteger(main.increases)||!Number.isInteger(main.decreases)) return summaryText(profile.summary);
    if (!main.mean_abs_delta) return tx('Zeroing had no measured effect on the discovery target scores.');
    if (main.increases&&main.decreases) return tx('Mixed effects on {group}. Zeroing raised some target scores and lowered others.',{group:main.group});
    const key=main.decreases?'Zeroing lowered target scores for {group} on {changed} of {total} discovery inputs.'
      :'Zeroing raised target scores for {group} on {changed} of {total} discovery inputs.';
    return tx(key,{group:main.group,changed:main.increases+main.decreases,total:main.count});
  }
  function history() {
    const data = s.pending ? null : s.search;
    return `<section class="panel impact-section impact-history" aria-labelledby="impact-history-heading">
      <h2 id="impact-history-heading">${tx('Find previous measurements')}</h2>
      <form id="impact-search" class="impact-line" role="search" aria-labelledby="impact-history-heading"><label>${tx('Behavior, prompt, token or coordinate')}
        <input data-plan="query" type="search" maxlength="256" placeholder="${tx('Try addition or head.weight[5,1]')}" value="${esc(s.query)}"></label>
        <button type="submit" class="primary" aria-controls="impact-search-results" ${s.pending?'disabled':''}>${icon('search')}${tx(s.pending?'Searching…':'Search saved')}</button></form>
      <div id="impact-search-results" class="impact-search-results" aria-busy="${s.pending}">
      ${data?`<div class="impact-line impact-search-feedback">
          <p class="caption" role="status">${tx('{visible} of {matches} matches across {maps} recent maps.',{visible:data.hits.length,matches:count(data.total_matches),maps:data.scanned_records})} ${data.truncated?tx('Showing a limited search. Try a more specific query.'):''}</p>
          ${s.searchedQuery?action('clear-search',tx('Show recent measurements')):''}
        </div>
        <div class="impact-search-hits">${data.hits.map((hit,i)=>`<button type="button" class="impact-hit" data-impact="open" data-i="${i}">
          <strong>${esc(coord(hit))}</strong><span>${summaryText(hit.summary)}</span><small>${esc(hit.checkpoint)} · r${hit.model_revision} · ${time(hit.created_at)} · ${tx(hit.session_id===state.server.session_id&&hit.model_revision===state.server.model.revision?'Current':'Historical')}</small>
          <span class="impact-hit-link">${tx('View measurement')} ${icon('arrow')}</span></button>`).join('')}</div>
        ${data.hits.length?'':`<p>${tx(s.searchedQuery?'No saved weights match. Clear the search to see recent maps, or run a new study.':'No measured weights yet. Find or inspect weights to save your first measurement.')}</p>`}`:
        `<p role="status">${tx(s.pending?'Searching…':'Search the local experiment history. Leave the field empty to show recent measurements.')}</p>`}
      </div>
    </section>`;
  }

  function pathway(r) {
    const {coverage:c,modules,layers} = r.discovery;
    if (c.method==='manual') return `<p class="caption">${tx('Direct measurement of the selected coordinates. No screening was used.')}</p>`;
    return `<details data-disclosure="impact-path">
      <summary>${tx('Screened {coordinates} coordinates in {projections} projections · See layers and channels',{coordinates:count(c.observed_coordinates),projections:c.observed_tensors})}</summary>
      <p>${tx(c.ranking)} ${tx(c.module_ranking)} ${tx('{n} scoped projections had no trace.',{n:c.unobserved_tensors})}
        ${tx('{n} checkpoint tensors fall outside automatic discovery.',{n:count(c.checkpoint_tensors-c.checkpoint_eligible_tensors)})}
        ${tx('Shared, unsupported and inactive paths can have effects this search misses.')}</p>
      ${layers.length?`<h3>${tx('Layers by observed mean sensitivity')}</h3>
        <div class="impact-layers">${layers.map(x=>`<div title="${esc(x.strongest_tensor)}"><span>${tx('Layer {n}',{n:x.layer})}</span><meter aria-label="${tx('Layer {n} score',{n:x.layer})}" min="0" max="${layers[0].score||1}" value="${x.score}"></meter><span>${fmt(x.score)}</span></div>`).join('')}</div>`:''}
      <h3>${tx('Strongest projections')}</h3>
      <div class="impact-scroll">${modules.map((x,i)=>`<div class="impact-line"><div><code>${esc(x.tensor)}</code>
        <div class="caption">${fmt(x.score)} · ${tx('Output channel {n}',{n:x.axis.index})}${x.attention_head?' · '+tx('Head {n}',{n:x.attention_head.index}):''}${x.mlp_neuron?' · '+tx('MLP neuron {n}',{n:x.mlp_neuron.index}):''}</div></div>
        ${isCurrent()?action('narrow',tx('Search this tensor'),`data-i="${i}"`):''}</div>`).join('')}</div>
      </details>`;
  }
  function ranking(r) {
    const rows = r.weights.map((w,i)=>({w,i,score:w.profile.discovery_effect}));
    const maximum = Math.max(...rows.map(x=>x.score))||1;
    if (s.sort==='control') rows.sort((a,b)=>a.w.profile.control_peak_tv-b.w.profile.control_peak_tv||b.score-a.score);
    else if (s.sort==='delta') rows.sort((a,b)=>b.score-a.score);
    return `<section class="impact-ranking" aria-labelledby="impact-tested-weights"><h2 id="impact-tested-weights" tabindex="-1">${tx(rows.length===1?'{n} tested weight':'{n} tested weights',{n:rows.length})}</h2>
      <label>${tx('Sort by')}<select data-plan="sort">
      ${option('discovery',t(r.settings.coordinates.length?'Selection order':'Screening score'),s.sort)}
      ${option('delta',t('Largest target shift'),s.sort)}
      ${r.weights[0].profile.control_count?option('control',t('Least control impact'),s.sort):''}</select></label>
      <p class="caption">${tx('Bar length shows the largest group mean absolute change in discovery target score when zeroed.')}</p>
      <div class="impact-ranks">${rows.map(({w,i,score})=>`<button type="button" data-impact="select" data-i="${i}" aria-pressed="${s.selected===i}">
        <span>${esc(w.tensor)}</span><strong>[${esc(w.indices.join(', '))}]</strong>
        <span class="impact-signal"><meter aria-label="${tx('Discovery effect')}" min="0" max="${maximum}" value="${score}"></meter>${fmt(score)}</span>
        <small>${esc(w.profile.primary_group)}${w.profile.control_count?' · '+rich('Control TV {value}',{value:`<span class="impact-numeric">${fmt(w.profile.control_peak_tv)}</span>`}):''}</small></button>`).join('')}</div>
    </section>`;
  }
  function changeRow(x,i,r,after,max) {
    const before=r.baseline[i], d=after.delta;
    const p = r.prompt_manifest.examples[i];
    const top = o => `<code>${token(o.top)}</code> ${pct(o.top_probability)}`;
    const diff = Math.min(50,Math.abs(d)*50/max);
    return `<details class="impact-case" data-disclosure="impact-row-${i}">
      <summary>
        <span class="impact-prompt"><small>${tx(splits[x.split])} · ${esc(x.group)}</small><code>${esc(x.prompt)}<b>${esc(x.target)}</b></code></span>
        <span class="impact-bar ${sign(d)}" role="img" aria-label="${tx('Target score change {value}',{value:signed(d)})}"><svg viewBox="0 0 100 10" aria-hidden="true" preserveAspectRatio="none">
          <rect x="${d<0?50-diff:50}" y="2" width="${diff}" height="6" fill="currentColor"></rect>
          <path d="M50 0 V10" stroke="currentColor" vector-effect="non-scaling-stroke"/></svg>${signed(d)}</span>
      </summary>
      <div class="impact-observation"><div class="impact-comparison">${[before,after].map((o,j)=>`<div>
        <h3>${tx(j?'After':'Before')}</h3>${o.completion!=null?`<pre>${o.completion?esc(o.completion):tx('(empty)')}</pre>`:''}
        <p>${rich('Top token {token}',{token:top(o)})}</p><p>${tx('Target first token {probability}',{probability:pct(o.target_probability)})}</p>
        <p>${tx('Mean log probability {value}',{value:fmt(o.score)})}</p></div>`).join('')}</div>
      <p>${rich('Next-token distribution change (TV) {value}',{value:`<strong>${fmt(after.tv)}</strong>`})}</p>
      ${after.token_changes.length?`<h3>${tx('Largest probability shifts')}</h3>${after.token_changes.map(t=>`<div class="impact-line"><code>${token(t.text)} <small>#${esc(t.id)}</small></code><span>${pct(t.before)} → ${pct(t.after)}</span>
        <span class="${sign(t.delta)}">${tx('{value} pp',{value:signed(100*t.delta)})}</span></div>`).join('')}`:`<p>${tx('No next-token probability shifts measured.')}</p>`}
      ${p.rendered_prompt!==x.prompt?`<details><summary>${tx('Formatted input')}</summary><pre>${esc(p.rendered_prompt)}</pre></details>`:''}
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
    const current=isCurrent();
    const examples=r.examples.map((example,i)=>({example,i})).filter(({example})=>s.splitFilter==='all'||s.splitFilter===example.split);
    const sampleRoles=Object.entries(splits).filter(([role])=>r.examples.some(example=>example.split===role));
    return `<section class="impact-detail" aria-labelledby="impact-coordinate">
      <header class="impact-selected-result"><h2 tabindex="-1" id="impact-coordinate">${esc(coord(w))}</h2>
        <div class="impact-actions">
          ${current?action('studio',tx('Try in studio'),'','primary small'):''}
          ${current?action('matrix',tx('Open in Weights')+' '+icon('arrow')):''}
          ${current&&r.examples.length<64?action('new-prompt',tx('Test a new prompt'),`title="${tx('Reuse these examples and add a holdout prompt.')}"`):''}
          ${action('back-to-weights',tx('Back to tested weights'),'','ghost small impact-back-to-weights')}
        </div></header>
      ${connection?`<p>${rich('Direct {role} connection to token {token} (#{id}).',{
        role:tx(connection.role),token:`<code>${connection.token===null?'#'+esc(connection.token_id):token(connection.token)}</code>`,id:esc(connection.token_id)
      })}</p>`:''}
      <div class="impact-conclusion"><strong>${profileText(p)}</strong>
        <p>${tx('{changed} of {total} top tokens changed when zeroed.',{changed:p.top_changes,total:r.examples.length})} ${p.holdout_count&&p.holdout_same_direction!==null?
          tx('{matched} of {total} same-behavior holdouts matched the mean discovery direction.',{matched:p.holdout_same_direction,total:p.holdout_count}):tx('No directional holdout check for this group.')}
          ${p.control_count?rich(p.control_count===1?'Peak control TV {value} across {n} input.':'Peak control TV {value} across {n} inputs.',{
            value:`<span class="impact-numeric">${fmt(p.control_peak_tv)}</span>`,n:esc(p.control_count)
          }):tx('No control inputs.')}</p>
      </div>
      <div class="impact-line impact-intervention"><div class="toggle-group" role="group" aria-label="${tx('Intervention')}">
        ${Object.entries(tests).map(([id,label])=>action('test',tx(label),`data-test="${id}" aria-pressed="${id===s.test}"`,id===s.test?'active':'')).join('')}</div>
        <code aria-label="${tx('Weight value {before} to {after}',{before:fmt(w.value),after:fmt(measured.values[0])})}">${fmt(w.value)} → ${fmt(measured.values[0])}</code></div>
      ${!measured.changed?`<p class="info-note">${tx('This value stayed the same after rounding. Try a larger step.')}</p>`:''}
      <section class="impact-example-results" aria-labelledby="impact-examples-result-heading">
      <div class="impact-line impact-example-result-controls">
        <h3 id="impact-examples-result-heading">${tx('Measured examples')}</h3>
        ${sampleRoles.length>1?`<label>${tx('Show examples')}<select data-plan="splitFilter">
          ${option('all',t('All examples'),s.splitFilter)}
          ${sampleRoles.map(([role,label])=>option(role,t(label),s.splitFilter)).join('')}</select></label>`:''}
      </div>
      <p class="caption">${tx('Open a prompt for token probabilities and outputs. Bars show the change in target log probability. Left is lower, right is higher.')}</p>
      ${examples.map(({example,i})=>changeRow(example,i,r,measured.observations[i],max)).join('')}
      </section>
      <details data-disclosure="impact-groups"><summary>${tx('Effects by behavior')}</summary>
        ${p.groups.map(g=>`<div class="impact-group"><strong>${esc(g.group)} · ${tx(splits[g.split])} (${g.count})</strong>
        <p>${tx('Mean score change · Zero {zero} · Increase {plus} · Decrease {minus}',{zero:signed(g.mean_delta),plus:signed(g.mean_plus),minus:signed(g.mean_minus)})}</p>
        <p>${tx('Zeroing raised {raised}, lowered {lowered} and left {unchanged} unchanged.',{raised:g.increases,lowered:g.decreases,unchanged:g.unchanged})}</p></div>`).join('')}</details>
      ${pairs.length?`<details data-disclosure="impact-pairs"><summary>${tx('Pair interactions ({n})',{n:pairs.length})}</summary>
        <p>${tx('Joint zeroing score change minus both individual changes. A nonzero residual indicates a departure from additivity on this score.')}</p>
        ${pairs.map(pair=>{
          const other=pair.members.find(n=>n!==s.selected);
          return `<div class="impact-group">${rich('With {weight}',{weight:action('select',esc(coord(r.weights[other])),`data-i="${other}"`)})}
            ${pair.interaction.map((d,i)=>`<div class="impact-line"><code>${esc(r.examples[i].prompt)}</code><span>${tx('Joint {joint} · Residual {residual}',{joint:signed(pair.zero.observations[i].delta),residual:signed(d)})}</span></div>`).join('')}</div>`;
        }).join('')}</details>`:''}
      ${isCurrent()&&module?`<details data-disclosure="impact-tools"><summary>${tx('Trace this projection')}</summary>
        <p>${rich('Open {module} in Advanced tools. Review the prompts and feature settings before running. SAE training needs two discovery and two holdout examples.',{module:`<code>${esc(module)}</code>`})}</p>
        <div class="impact-line">${action('patch',tx('Activation patching'))}${action('sae',tx('Sparse autoencoder'))}</div>
      </details>`:''}
    </section>`;
  }
  function results() {
    const r=s.result;
    return `<section class="panel impact-section" id="impact-results" aria-labelledby="impact-measurements-heading">
      <div class="impact-line impact-result-header"><div><h2 id="impact-measurements-heading">${tx('Measured weight effects')}</h2><p class="caption">${esc(s.origin.checkpoint)||tx('Current checkpoint')} · ${tx('Revision {n}',{n:r.revision})} · ${esc(r.runtime_provenance.compute_dtype)} · ${esc(r.runtime_provenance.device)} · ${tx('{n} coordinates restored',{n:r.restoration.verified_coordinates})}</p></div>
        ${action('download',icon('down')+tx('Download JSON'))}</div>
      ${!isCurrent()?`<p class="callout warning">${tx('Historical measurement. The active session or revision differs. Editing and tracing are unavailable.')}</p>`:''}
      ${r.journal_warning?`<p role="alert" class="callout warning">${tx(r.journal_warning)}</p>`:''}
      <div class="impact-map">${ranking(r)}${detail(r)}</div>
      ${pathway(r)}
      <details data-disclosure="impact-measurement-guide"><summary>${tx('How scores were measured')}</summary>
        <p class="caption">${tx(r.interpretation)} ${tx('TV ranges from 0 (identical) to 1 (disjoint). Scores use mean target token log probability.')}</p></details>
    </section>`;
  }

  function progress() {
    const job=s.job, p=job.progress;
    const name=job.cancel_requested?'Restoring weights…':({screening:'Screening projections',preflight:'Preparing model and inputs',probing:'Testing weight changes',completed:'Saving evidence'})[p?.phase]||'Waiting for the worker';
    return `<div class="impact-line"><div role="status"><strong>${tx(name)}</strong> ${p?`${count(p.completed_tasks)} / ${count(p.total_tasks)}`:''}</div>
      ${action('cancel',tx('Cancel'),job.cancel_requested?'disabled':'')}</div>
      <progress aria-label="${tx('Current phase')}" ${p?`value="${p.completed_tasks}" max="${p.total_tasks}"`:''}></progress>
      ${s.lost?action('retry',tx('Retry status')):''}
      <p class="caption">${tx('You can leave this page while the local job runs. Cancellation waits for active computations and restoration.')}</p>`;
  }
  function view() {
    ensure();
    const ready=state.server.runtime?.available;
    return `<div class="impact">
      <div class="impact-tabs" role="group" aria-label="${tx('Influence tools')}">
        ${Object.entries({...modes,...(s.result?{result:'Results'}:{})}).map(([key,label])=>action('mode',tx(label),
          `data-mode="${key}" aria-pressed="${(s.section==='result'?'result':s.mode)===key}" ${running(s.job)||s.pending?'disabled':''}`,
          (s.section==='result'?'result':s.mode)===key?'active':'')).join('')}
      </div>
      ${s.error?`<div role="alert" class="callout warning" id="impact-error" tabindex="-1"><p>${tx(s.error)}${s.errorRefresh?' '+tx('Refresh the workspace before trying again.'):''}</p></div>`:''}
      ${running(s.job)?`<section id="impact-running" class="panel impact-section">${progress()}</section>`:
        s.section==='result'?results():s.mode==='search'?history():!ready?`<div class="panel impact-section">
          <h2>${tx('Execution is unavailable')}</h2><p>${tx(state.server.runtime?.reason||'')}</p>
          <p>${rich('For a large unquantized checkpoint, review your memory budget and parameter limit before starting the server. Uniform half-precision weights can use {command}.',{command:'<code>--execution-dtype native</code>'})}</p>
          <button data-action="tab" data-tab="start">${tx('Check requirements')}</button></div>`:plan()}
    </div>`;
  }
  function show() {
    if (state.tab==='influence') render();
  }
  function fail(error) {
    s.error=error.message||String(error);
    s.errorRefresh=error.status===409;
    show();
  }
  function reveal(result,origin,index=0) {
    if (result?.schema!=='nwl-influence-map-v1'||!result.weights?.[index]) throw new Error('This record has no compatible weight map.');
    s.origin=origin;s.result=result;s.selected=index;s.sort='discovery';s.test='zero';s.splitFilter='all';s.section='result';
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
        const focused=panel.contains(document.activeElement)?document.activeElement.dataset.impact:null;
        panel.innerHTML=progress();
        if(focused)panel.querySelector(`[data-impact="${focused}"]:enabled`)?.focus({preventScroll:true});
      } else show();
    } else if (job.status==='succeeded') {
      reveal(job.result,{...job,checkpoint:state.server.model.name||''});
      if(state.tab==='influence')followRoute();
      else toast(t('Influence map ready. Open Influence map to review it.'));
    } else {
      s.section='plan';s.error=job.error||'The measurement was interrupted.';s.errorRefresh=false;show();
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
        const query=s.query;
        const response=await api('/influence/history?'+new URLSearchParams({query}));
        if (s===current){s.search=response;s.searchedQuery=query.trim();}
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
      if (s===current) {
        s.pending=false;show();
        if (state.tab==='influence'&&s.error) document.querySelector('#impact-error')?.focus();
      }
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
    if(el.dataset.part==='split') {
      const totals=document.querySelector('#impact-example-counts');
      if(totals)totals.innerHTML=roleTotals();
    }
    if(commit&&['format','sort','splitFilter'].includes(el.dataset.plan)) {
      show();
      document.querySelector(`.impact [data-plan="${el.dataset.plan}"]`)?.focus({preventScroll:true});
    }
  }
  function copyRunSettings() {
    const {prompt_format:f,top_k,pairs,generation_tokens,fraction}=s.result.settings;
    Object.assign(s,{top_k,pairs,generation_tokens,percent:Number((fraction*100).toPrecision(13)),
      format:f.mode,system:f.system,template:f.template_name||'',thinking:f.enable_thinking==null?'':f.enable_thinking?'on':'off'});
  }
  function appendExample(example) {
    s.examples.push(example);
    show();
    document.querySelector(`[data-row="${s.examples.length-1}"][data-part="prompt"]`)?.focus();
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
      if(key==='add'){appendExample(row('','',s.examples[0].group));return;}
      if(key==='remove'){
        s.examples.splice(i,1);show();
        document.querySelector(`[data-row="${Math.min(i,s.examples.length-1)}"][data-part="prompt"]`)?.focus();
        return;
      }
      if(key==='remove-coordinate'){
        s.coords.splice(i,1);show();
        const next=s.coords.length?`[data-impact=remove-coordinate][data-i="${Math.min(i,s.coords.length-1)}"]`:'[data-impact=choose]';
        document.querySelector(next)?.focus();
        return;
      }
      if(key==='add-coordinate')addSelection();
      if(key==='use-tensor')s.scope=state.tensor;
      if(key==='clear-scope')s.scope='';
      if(key==='choose'){document.querySelector('.side-nav [data-tab="explorer"]').click();return;}
      if(key==='run-settings'){document.querySelector('#impact-run-heading')?.focus();return;}
      if(key==='clear-search'){
        s.query='';show();document.querySelector('#impact-search [data-plan=query]')?.focus();
        return submit(true);
      }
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
      if(key==='back-to-weights'){
        document.querySelector('#impact-tested-weights')?.focus();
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
        copyRunSettings();
        show();followRoute();return;
      }
      if(key==='new-prompt'&&isCurrent()&&s.result.examples.length<64) {
        const {tensor,indices,profile}=s.result.weights[s.selected];
        s.mode='inspect';s.section='plan';s.scope='';s.coords=[{tensor,indices:[...indices]}];
        s.examples=copyExamples(s.result.examples);copyRunSettings();s.pairs=0;
        appendExample(row('','',profile.primary_group,'holdout'));
        return;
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
    if (running(s.job)||s.pending) throw new Error(t('Wait for the current measurement to finish.'));
    reset();
    s.mode='inspect';
    s.coords=coords.map(({tensor,indices})=>({tensor,indices:[...indices]}));
    s.examples=examples.map(x=>({...x,split:x.split ?? 'discover'}));
    s.pairs=coords.length===2?1:0;
    s.generation_tokens=0;
  }
  async function evidence(hit) {
    if (running(s.job)||s.pending) throw new Error(t('Wait for the current measurement to finish.'));
    const current=s,record=await api('/experiments/'+encodeURIComponent(hit.id));
    if(s!==current) throw new Error(t('The workspace changed. Open the saved result again.'));
    reset();
    reveal(record.result,record,hit.coordinate_index);
  }
  return {view,reset,pick,accept,resume,prepare,evidence};
};
