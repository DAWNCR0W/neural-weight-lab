/* Trace an input once. Commit only a draft that has been run through the full model. */
window.NWLStudio = function ({api, streamApi, state, esc, icon, render, toast, action, refreshAfterEdit, openWeight, openAssistant, canRun, requirements}) {
  const $ = id => document.getElementById('ws-' + id);
  const t = window.NWLI18n?.translator('studio') ??
    ((key, values = {}) => key.replace(/\{(\w+)\}/g, (match, name) => values[name] ?? match));
  const trials = window.NWLStudioTrials;
  const locale = () => window.NWLI18n?.locale ?? 'en';
  const fmt = n => Number.isFinite(n) ? String(Number(n.toPrecision(5))) : '\u2014';
  const signed = n => (n > 0 ? '+' : '') + fmt(n);
  const pct = p => !Number.isFinite(p) ? '\u2014' : p > 0 && p < 0.0001 ? fmt(p * 100) + '%' :
    p > 0.9999 && p < 1 ? '>99.99%' : Number((p * 100).toFixed(2)) + '%';
  const points = n => t('{n} pp', {n:(n > 0 ? '+' : '') + (Math.abs(n) >= .0001 ? Number((100*n).toFixed(2)) : fmt(n*100))});
  const sign = n => n > 0 ? 'ws-up' : n < 0 ? 'ws-down' : '';
  const token = x => x ? `<bdi class="ws-token" title="${esc(x.token)} \xb7 ${esc(t('Token ID'))} ${x.token_id}">${esc(
    x.token?.replaceAll(' ', '\u2423').replaceAll('\n','\u21b5').replaceAll('\t','\u21e5') || '#' + x.token_id)}</bdi>` : '\u2014';
  const coordinate = w => w.tensor + '[' + w.indices.join(', ') + ']';
  const address = w => ({tensor:w.tensor, indices:[...w.indices]});
  const button = (key, text, attrs = '', cls = '') =>
    `<button type="button" class="${cls}" data-ws="${key}" ${attrs}>${text}</button>`;
  const ctx = () => ({session_id:state.server.session_id,revision:state.server.model.revision});
  const same = stamp => stamp?.session_id === state.server.session_id && stamp?.revision === state.server.model?.revision;
  const traceRef = s => ({session_id:s.trace.session_id,revision:s.trace.revision,trace_id:s.trace.trace_id});
  const traceTarget = s => ({...traceRef(s), target_id:s.trace.options.selected.token_id});
  const isDemo = () => state.server.runtime?.demo;
  const qwenExample = () =>
    /^(Qwen2\.5-1\.5B|qwen-qwen2-5-1-5b--[0-9a-f]{12}--[0-9a-f]{14})$/i.test(state.server.model?.name) &&
    state.tensors.some(w=>w.name==='model.layers.27.mlp.down_proj.weight' && w.shape[0]>752 && w.shape[1]>6305);
  const example = (id, label, prompt, target, comparisons, coord='') => ({
    id,label,prompt,target,comparisons:comparisons.join('\n'),coord
  });
  function presets() {
    if(isDemo()) {
      const arithmetic=example(0,t('Arithmetic'),'1+1=2, 2 + 2 = ','6',['3 + 3 = ','1 + 1 = ','2 + 2 = ']);
      // The offline demo was trained on English characters and these arithmetic examples.
      return locale()==='en' ? [
        arithmetic,
        example(1,t('Greeting'),'hello ','w',['welcome ','good ','the sky is ']),
        example(2,t('Sky color'),'the sky is ','f',['the sun is ','2 + 2 = '])
      ] : [
        arithmetic,
        example(4,t('Plain addition'),'2 + 2 = ','6',['3 + 3 = ','1 + 1 = ','1+1=2, 2 + 2 = ']),
        example(5,t('Another sum'),'1 + 1 = ','4',['2 + 2 = ','3 + 3 = ','1+1=2, 2 + 2 = '])
      ];
    }
    // Resolve authored examples in the UI language. Live inputs and returned model text stay literal.
    const capitals=example(0,t('Capitals'),t('The capital of France is'),t(' London'),
      [t("France's capital city is"),t('The capital of Italy is'),'7 + 5 = ']);
    const greetingPrompt=t('When writing a formal email, start with');
    const greetingComparisons=[t('To open a formal letter, write'),t('When texting a friend, start with'),'17 + 8 = '];
    const greeting=example(1,t('Greeting'),greetingPrompt,t(' Hey'),greetingComparisons);
    const arithmetic=example(2,t('Arithmetic'),'2 + 2 = ','5',['1 + 1 = ','3 + 3 = ','4 + 3 = ']);
    const items=[capitals,greeting,arithmetic];
    if (qwenExample()) {
      // Preserve the trailing spaces used in the local README measurements.
      items.push(example(6,t('Days in a week'),t('1 week =')+' ','8',
        [t('2 weeks =')+' ',t('1 day =')+' ','3 + 4 = ']));
      if(locale()==='ko') items.push(example(3,t('Inside a Korean greeting'),greetingPrompt,
        t(' there'),greetingComparisons,'model.layers.27.mlp.down_proj.weight[752, 6305]'));
    }
    return items;
  }
  function exampleDraft(examples, id) {
    const {id:preset,prompt,target,comparisons,coord}=examples.find(item=>item.id===id)??examples[0];
    return {preset,prompt,target,comparisons,coord,presetLocale:locale()};
  }
  const comparisonLabel = s => t('Comparison prompts ({count}) \xb7 {coordinate}', {
    count:compareList(s).length, coordinate:s.coord?esc(s.coord):t('Choose a specific weight')
  });
  let current;
  function reset(index = 0) {
    clearTimeout(current?.timer);
    current = {...ctx(), ...exampleDraft(presets(),index),
      trace:null, mode:'output', weight:null, layer:null, checked:null, flight:null, seq:0,
      error:'', status:'', pending:false, started:false, custom:false, historyFilter:'', fileRead:0,
      history:current?.session_id === ctx().session_id ? current.history : []};
    return current;
  }
  function choose(weight, examples) {
    const s = reset();
    s.coord = coordinate(weight);
    s.custom = true;
    s.preset = null;
    const rows = (examples || []).filter(row => row.prompt && !/[\r\n]/.test(row.prompt)).slice(0,8);
    s.target = '';
    if (rows.length) {
      s.prompt = rows[0].prompt;
      s.target = rows[0].target || '';
      s.comparisons = rows.slice(1).map(x => x.prompt).join('\n');
      s.imported = true;
    }
  }
  function setPlan({prompt,target,comparisons}) {
    Object.assign(reset(),{prompt,target,comparisons:comparisons.join('\n'),preset:null,custom:true});
  }
  function parseCoordinate(str) {
    const m = /^(.+)\[([^\]]*)\]$/.exec(str.trim());
    const indices = m && m[2].trim() !== '' ? m[2].split(',').map(x => /^\d+$/.test(x.trim()) ? Number(x) : NaN) : [];
    if (!m || !indices.every(Number.isSafeInteger)) throw Error('Use tensor[row, column], such as head.weight[2, 3].');
    return {tensor:m[1].trim(), indices};
  }
  function compareList(s) { return s.comparisons.split(/\r?\n/).filter(x=>x.length); }

  function inputs(s) {
    const options = s.trace?.options;
    const intro = !s.trace && !s.receipt;
    const demoGoal=isDemo() && s.preset===0 && !s.receipt;
    return `<div class="ws-title"><h1>${t('Weight studio')}</h1>
      <div class="ws-row">${button('open-file',icon('folder')+t('Open trial'),'id="ws-open-file"','small ghost')}
      <span hidden><input type="file" id="ws-file" accept=".json,application/json" aria-label="${esc(t('Open trial'))}"></span>
      ${button('ai-plan',icon('flask')+t('Plan with AI'),'','small ghost')}
      ${s.history.length ? button('history',t('Saved trials ({count})',{count:s.history.length}), '', 'small') : ''}</div></div>
      ${s.fileError?`<p class="ws-problem" role="alert" id="ws-file-error">${esc(t(s.fileError))}</p>`:''}
      ${s.showHistory ? historyView(s) : ''}
      ${!s.pending && demoGoal?`<p class="ws-goal">${icon('target')}${t('Try changing 4 to 6. The model stays unchanged until you apply.')}</p>`:''}
      <form id="ws-form" class="ws-prompt">
        <div class="ws-row ws-presets"><span>${t('Try an example')}</span>
          ${presets().map(ex=>button('preset',ex.label,
            `data-index="${ex.id}" aria-pressed="${s.preset===ex.id && s.prompt===ex.prompt && s.target===ex.target}"`,'small')).join('')}
        </div>
        <div class="ws-fields">
          <label>${t('Start a sentence')}<input required id="ws-prompt" maxlength="8192" autocomplete="off" value="${esc(s.prompt)}"></label>
          <label>${t('Next word to test')}<input id="ws-target" maxlength="2048" autocomplete="off" value="${esc(s.target)}" placeholder="${esc(t('Top prediction'))}"></label>
          <button type="submit" id="ws-run" class="primary">${icon('play')}${t('Find weights')}</button>
        </div>
        <div class="ws-tools">
          <details id="ws-settings" ${s.custom?'open':''}>
            <summary>${comparisonLabel(s)}</summary>
            <label>${t('One per line, up to seven. Keep leading and trailing spaces.')}
              <textarea id="ws-comparisons" rows="3" maxlength="57350">${esc(s.comparisons)}</textarea></label>
            <label>${t('Optional weight coordinate')}<input id="ws-coord" autocomplete="off" placeholder="model.layers.27.mlp.down_proj.weight[752, 6305]" value="${esc(s.coord)}"></label>
            ${s.coord?button('clear',t('Find candidates automatically'),'','small'):''}
          </details>
          <span class="ws-spacing" id="ws-spacing" ${s.prompt.endsWith(' ')?'':'hidden'}>${t('This input ends with a space.')}</span>
          <span>${t('First token only \xb7 \u2423 means a space')}</span>
        </div>
        ${s.imported ? `<p class="ws-note">${t('Testing this coordinate on the current model with up to eight single-line examples as literal text.')}</p>`:''}
        ${options ? tokenChoices(options) : ''}
      </form>
      ${intro && !s.pending && !demoGoal ? `<section class="ws-intro"><h2>${t('What would change this answer?')}</h2>
        <p>${t('Pick an example or type a sentence. The model tries a change to one weight and checks other sentences for side effects.')}</p>
        <p>${isDemo()?t('This demo predicts one character at a time. Keep the space after the equals sign.'):t('The first run loads the model. Leave the next word empty to inspect the current winner.')}</p></section>`:''}`;
  }
  function tokenChoices(o) {
    const top = o.choices.slice(0,5);
    if (!top.some(x=>x.token_id===o.selected.token_id)) top.push(o.selected);
    return `<div class="ws-row ws-choices">
      <div class="ws-choice-label"><span>${t('Current favorite')} ${token(top[0])}</span>
        <strong>${t('Select a token to test')}</strong></div>
      ${top.map(x=>button('token',`${token(x)} <span>${pct(x.probability)}</span><i aria-hidden="true" style="width:${Math.min(100,Math.max(0,x.probability*100))}%"></i>`,`data-id="${x.token_id}" aria-pressed="${x.token_id===o.selected.token_id}"`)).join('')}
      </div>
      <span class="ws-note">${t('Token ID {id} \xb7 Rank {rank}',{id:o.selected.token_id,rank:o.selected.rank})}</span>
      ${o.remainder?`<p class="ws-note">${t('Tracking the first token {token} \xb7 Remaining text excluded {remainder}',{
        token:token(o.selected),remainder:`<bdi>${esc(o.remainder)}</bdi>`
      })}</p>`:''}`;
  }
  function candidateView(s) {
    const o = s.trace.options, inside = s.mode==='inner';
    const rows = inside ? s.inner.candidates : o.candidates;
    const layers = s.trace.layers || [];
    return `<div class="ws-choose">
      <div class="ws-row">
        ${button('output',t('Output weights'),`aria-pressed="${s.mode==='output'}"`)}
        ${layers.length?`${button('inner',t('Inside the model'),`id="ws-inner" aria-pressed="${inside}"`)}
          <select id="ws-layer" aria-label="${esc(t('Internal layer'))}">${layers.map(x=>`<option value="${x}" ${(s.layer??layers.at(-1))===x?'selected':''}>${t('Layer {n}',{n:x})}</option>`).join('')}</select>`:''}
        ${s.mode==='manual'?`<strong>${t('Entered coordinate')}</strong>`:''}</div>
      ${s.mode==='manual'?'':`<div class="ws-row ws-candidates">
        ${rows.map((w,i)=>button('weight',
          `${inside?`[${w.indices.join(', ')}]`:t('Channel {n}',{n:w.indices.at(-1)})}<small>${inside?signed(w.delta_log_probability):
            w.priority==='low_spillover'?t('Less spillover'):w.priority==='small_change'?t('Small change'):fmt(w.value)}</small>`,
          `data-index="${i}" aria-pressed="${s.weight===w}" title="${esc(coordinate(w))}"`,'ws-candidate')).join('')}
        </div>
        ${inside?`<p class="ws-note">${t('Shortlist of {n} connections. Ranked by measured change in log probability after setting each to zero.',{n:s.inner.tested})}</p>`:''}
        ${!rows.length?`<p class="ws-note">${t('No candidates here. Try another layer or enter a coordinate above.')}</p>`:''}`}
      </div>`;
  }
  function formula(w, row, value) {
    if (!row?.eligible || !Number.isFinite(value)) return null;
    const logit = row.logit + (value - w.value) * row.activation;
    const competitor = row.others[0];
    const wins = logit > competitor.logit || (logit===competitor.logit && row.token_id < competitor.token_id);
    return {top:wins?row:competitor, target:{probability:1/(1+Math.exp(row.logsumexp_other-logit))}};
  }
  const numberValue = s => s.value.trim()==='' ? NaN : Number(s.value);
  function graphic(s) {
    const w = s.weight, c = w.contexts?.[0];
    if (!c?.eligible) return '';
    const {lo, hi} = s;
    const span = hi - lo;
    if (!(span > 0 && Number.isFinite(span))) return '';
    const point = v => 4 + 392 * ((v-lo)/span);
    const y = v => 65 - 60 * formula(w,c,v).target.probability;
    const d = Array.from({length:121},(_,i)=>{
      const v=lo+span*(i/120);
      return (i?'L':'M')+point(v).toFixed(2)+' '+y(v).toFixed(2);
    }).join(' ');
    const now = numberValue(s);
    const x = point(now);
    return `<svg class="ws-curve" viewBox="0 0 400 70" preserveAspectRatio="none" aria-hidden="true">
      <path d="M4 5H396 M4 35H396 M4 65H396" stroke="var(--line)" stroke-dasharray="3,5"/>
      <path d="${d} V65 H4Z" fill="var(--accent-dark)"/>
      <path d="${d}" fill="none" stroke="var(--accent)" stroke-width="2"/>
      <path d="M${point(w.value)} 4V66" stroke="var(--muted)" stroke-dasharray="3,3"/>
      <circle cx="${point(w.value)}" cy="${y(w.value)}" r="3" fill="var(--muted)"/>
      ${x>=4&&x<=396?`<path d="M${x} 4V66" stroke="var(--positive)"/><circle cx="${x}" cy="${y(now)}" r="4" fill="var(--positive)"/>`:''}
    </svg>`;
  }
  function explanation(s) {
    const w=s.weight, m=w.mechanism, o=s.trace.options;
    if (m) {
      const layer=m.layer==null?'':esc(t('Layer {n}',{n:m.layer}))+' \xb7 ';
      return `<strong>${layer}${esc(t(m.title))} ${m.token_id!=null?token(m):''}</strong> ${esc(t(m.explanation))}`;
    }
    if (s.mode==='inner') return t('At {token}, this connection contributes {effect} to this internal channel. The model check measures the downstream effect.',{
      token:token({token:w.position_token, token_id:w.position_token_id}),effect:`<b>${signed(w.contribution)}</b>`
    });
    const params={token:token(o.selected),effect:`<b>${signed(w.contribution)}</b>`};
    if (w.contribution===0) return t('This connection does not shift the score for {token} on this prompt ({effect}).',params);
    if (w.contribution>0) return t('This connection raises the score for {token} on this prompt ({effect}).',params);
    return t('This connection lowers the score for {token} on this prompt ({effect}).',params);
  }
  function editor(s) {
    const w=s.weight;
    const suggested = w.suggested_value!=null && s.mode==='output';
    const label = s.trace.options.selected.rank === 1 ? t('Try runner-up') : t('Try making it first');
    return `<div class="ws-editor">
      <div class="ws-coordinate"><code>${esc(coordinate(w))}</code>
        ${button('copy',icon('copy'),`title="${esc(t('Copy coordinate'))}" aria-label="${esc(t('Copy coordinate'))}"`,'ghost icon-button')}</div>
      <p>${explanation(s)}</p>
      <div class="ws-editline">
        <div><span>${t('Current weight')}</span><strong>${fmt(w.value)}</strong></div>${icon('arrow')}
        <label>${t('Trial value')}<input id="ws-value" type="number" step="any" value="${esc(s.value)}"></label>
      </div>
      <div id="ws-chart">${graphic(s)}</div>
      <input type="range" id="ws-slider" min="${s.lo}" max="${s.hi}" step="any" aria-label="${esc(t('Trial weight'))}" value="${esc(s.value)}">
      <div class="ws-scale"><span>${fmt(s.lo)}</span><span>${w.eligible?t('Target probability \xb7 before / trial') :t('Release to run the model')}</span><span>${fmt(s.hi)}</span></div>
      <div class="ws-row ws-adjustments">
        ${suggested?button('suggest',label,'','small'):''}
        ${button('zero',t('Set to zero'),'','small')}
        ${button('reverse',t('Flip sign'),'','small')}
        ${button('reset',t('Reset'),'','small ghost')}
        ${button('sweep',icon('graph')+t('Compare values'),'id="ws-sweep"','small')}
      </div>
      <details class="ws-tech" data-disclosure="studio-values"><summary>${t('Enter comparison values')}</summary>
        <form class="ws-custom" id="ws-custom">
          <label>${t('Enter 1 to 8 numbers separated by spaces.')}
            <input id="ws-numbers" dir="ltr" maxlength="256" autocomplete="off" spellcheck="false"
              value="${esc(s.sweepText||'')}" placeholder="-1 -0.5 0 0.5 1" aria-describedby="ws-numbers-error">
          </label>
          <button type="submit" class="small">${t('Compare these values')}</button>
          <span id="ws-numbers-error" role="alert"></span>
        </form>
      </details>
      <details class="ws-tech" data-disclosure="studio-formula"><summary>${t('Calculation and source matrix')}</summary>
        <p>${w.original!=null?t('Original file')+' '+fmt(w.original)+' \xb7 ':''}${t('Selected token')} #${s.trace.options.selected.token_id}</p>
        ${Number.isFinite(w.activation)?`<p>${t('Input signal \xd7 weight')}<br>${fmt(w.activation)} \xd7 ${fmt(w.value)} = ${signed(w.contribution)}</p>`:''}
        ${s.mode==='output' && s.trace.options.tied?`<p>${t('This row also embeds the same token when it appears in the input.')}</p>`:''}
        ${button('matrix',t('Open matrix'),'','small')}
      </details>
    </div>`;
  }
  // Only the other measured contexts belong in the side-effect summary.
  function strongestComparison(report) {
    return report.contexts.slice(1).reduce((best,row)=>
      !best || Math.abs(row.target_change)>Math.abs(best.target_change) ? row : best,null);
  }
  function comparisonNotice(report) {
    const rest=report.contexts.slice(1);
    const peak=strongestComparison(report);
    if(!peak) return button('compare',t('No other prompts checked. Add a comparison before applying.'),'','ws-impact');
    const changed=rest.filter(x=>x.top_changed).length;
    return button('review',`<span>${t('Changed first choice on {changed} of {total} other prompts.',{changed,total:rest.length})}
       <span>${t('Largest shift for {token} on another prompt',{token:token(peak.before.target)})}
         <strong class="${sign(peak.target_change)}">${points(peak.target_change)}</strong></span></span>${icon('chevron')}`,
       'aria-controls="ws-comparisons-report"','ws-impact');
  }
  function prediction(s) {
    const w=s.weight, report=s.checked?.report, o=s.trace.options;
    const measurement = report?.contexts[0];
    const before = measurement?.before || {top:o.choices[0],target:o.selected};
    const after = measurement?.after || formula(w,w.contexts?.[0],numberValue(s));
    const p = before.target.probability, q = after?.target.probability;
    const unchanged=after?.top?.token_id===before.top.token_id;
    const name = report?t('Full model check'):after?t('Formula \xb7 before storage rounding'):t('Full check needed');
    const probLine = (text,value,kind)=>`<div class="ws-bar ${kind}"><span>${text}</span><div><i style="width:${Number.isFinite(value)?value*100:0}%"></i></div><strong>${pct(value)}</strong></div>`;
    if(!Number.isFinite(numberValue(s)))return `<div class="ws-problem" role="alert">${t('Enter a finite number to check this weight.')}</div>`;
    return `<div class="ws-row ws-method ${report?'verified':''}">${report?icon('check'):icon('graph')}${name}</div>
      ${unchanged?`<div class="ws-caption">${before.top.token_id===o.selected.token_id ? `${t('{token} probability',{token:token(o.selected)})} · ${t('Still first')}` : `${token(before.top)} · ${t('Still first')} · ${t('{token} probability',{token:token(o.selected)})}`}</div>
        <div class="ws-winner ws-probability">${pct(p)} ${icon('arrow')} <strong class="${sign(q-p)}">${pct(q)}</strong></div>`:
        `<div class="ws-caption">${t('Most likely next token')}</div>
        <div class="ws-winner">${token(before.top)} ${icon('arrow')} <strong>${token(after?.top)}</strong></div>`}
      <div class="ws-row ws-label"><span>${unchanged?t('Probability change'):t('{token} probability',{token:token(o.selected)})}</span>
        ${after?`<strong class="${sign(q-p)}">${points(q-p)}</strong>`:''}</div>
      ${probLine(t('Before'),p,'before')}${probLine(t('Trial'),q,'after '+sign(q-p))}
      ${report?`<div class="ws-note">${t('Stored value')} <b>${esc(report.value)}</b> \xb7 ${esc(s.checked.preview.dtype)}</div>`:''}
      ${report?comparisonNotice(report):''}
      ${after && !report ? `<p class="ws-note">${t('The curve uses the captured input. Check the stored value with the full model before applying.')}</p>`:''}`;
  }
  function actions(s) {
    const valid=Number.isFinite(numberValue(s));
    const ready=valid && !!s.checked?.preview.changed && s.checked.preview.value===numberValue(s) && !s.flight;
    return `<div class="ws-row">
      ${button('check', t('Check'),`id="ws-check" ${s.checked?'hidden':''} ${valid&&!s.flight?'':'disabled'}`)}
      ${button('generate',icon('play')+t('Compare text'),`id="ws-generate" ${valid&&!s.flight?'':'disabled'}`)}
      ${button('apply', t('Apply 1 weight'),`id="ws-apply" ${ready?'':'disabled'}`,'primary')}
    </div>
    ${s.checked && !s.checked.preview.changed?`<p class="ws-note">${t('This value is unchanged at storage precision.')}</p>`:''}`;
  }
  function generationView(g) {
    if (!g) return '';
    const first = g.before_tokens.findIndex((x,i)=>x!==g.after_tokens[i]);
    const pos = first>=0?first:g.before_tokens.length;
    const repeat = g.after_tokens.some((id,i,a)=>i>=2&&a[i-1]===id&&a[i-2]===id);
    return `<section id="ws-generation" tabindex="-1"><h3>${t('Greedy continuation \xb7 Up to {n} tokens',{n:g.max_tokens})}</h3>
      <div><span>${t('Before')}</span><samp>${esc(g.before)||'\u2205'}</samp></div>
      <div><span>${t('Trial')}</span><samp>${esc(g.after)||'\u2205'}</samp></div>
      <p class="ws-note">${g.tokens_changed?t('First different token at {n}',{n:pos+1}):t('Same tokens within this limit.')}
        ${repeat?`<strong class="ws-down">${t('A token repeats at least three times in a row.')}</strong>`:''}</p>
    </section>`;
  }
  // Keep the tested token and the most affected token distinct, especially in hidden layers.
  function interpretation(r) {
    const changed=r.contexts.filter(x=>x.most_affected);
    if(!changed.length)return t('No probability changed on these inputs.');
    const strongest=changed.reduce((a,b)=>Math.abs(a.most_affected.change)>=Math.abs(b.most_affected.change)?a:b);
    const x=strongest.most_affected;
    const repeats=changed.filter(row=>row.most_affected.token_id===x.token_id && row.most_affected.change*x.change>0).length;
    const effect=`<strong>${token(x)}</strong> \xb7 ${pct(x.before)} \u2192 ${pct(x.after)} <b class="${sign(x.change)}">(${points(x.change)})</b>`;
    const response={prompt:`<bdi>\u201c${esc(strongest.prompt)}\u201d</bdi>`,effect};
    const sentence=r.value===0 && r.current!==0
      ? t('When zeroed, the largest shift follows {prompt} \xb7 {effect}', response)
      : t('With this edit, the largest shift follows {prompt} \xb7 {effect}', response);
    const agreement=t('This token moved most in the same direction on {matched} of {total} prompts.',{
      matched:repeats,total:r.contexts.length
    });
    return `<div class="ws-finding">${sentence}<p>${agreement}</p></div>`;
  }
  function probesView(s) {
    if (!s.probes) return '';
    const ranked=s.probes.contexts.slice().sort((a,b)=>b.tv_distance-a.tv_distance);
    return `<section class="ws-probes"><h3>${t('New contexts, same weight')}</h3>
      <p class="ws-note">${t('Eight fixed prompts ranked by total variation. Each row shows its most affected token. Select a row to test the sentence.')}</p>
      ${ranked.map(x=>{
        const z=x.most_affected;
        return button('probe-row',`<span>${esc(x.prompt)}</span><span>${token(z)}</span>
          <b class="${sign(z?.change)}">${points(z?.change??0)}</b>
          <span class="ws-meter"><i style="width:${100*x.tv_distance}%"></i></span>`,
          `data-index="${s.probes.contexts.indexOf(x)}" title="TV ${fmt(x.tv_distance)}"`,'ws-probe');
      }).join('')}</section>`;
  }
  async function probe(s) {
    const prompts=isDemo()
      ? (locale()==='en'
        ? ['hello ','good ','the sky is ','the sun is ','def greet(): ','2 + 2 = ','1 + 1 = ','welcome ']
        : ['1 + 1 = ','2 + 2 = ','3 + 3 = ','3 + 1 = ','1 + 3 = ','2 + 4 = ','4 + 2 = ','1+1=2, 3 + 3 = '])
      : [t('Say hello to a friend. Hi'),t('Hello'),t('Thank you'),t('The capital of France is'),
        t('The capital of Japan is'),'12 + 5 = ',t('In Python, define a function with'),t('The opposite of hot is')];
    const ref=traceTarget(s);
    s.pending=true;
    s.status='Checking eight other contexts\u2026';
    s.error='';
    paint(s);
    try {
      const {trace_id}=await api('/studio/trace',{...ctx(),prompts,target_id:ref.target_id});
      const result=await api('/studio/check',{...ref,trace_id,...address(s.weight),value:s.checked.report.value,tokens:0});
      s.probes=result.report;
    } catch(e) {s.error=e.message;}
    finally {
      s.status='';
      s.pending=false;
      paint(s);
      if(current===s) document.querySelector('.ws-probes')?.scrollIntoView?.({block:'nearest'});
    }
  }
  function evidence(s) {
    const r=s.checked?.report;
    if (!r) return '';
    const [first,...rest]=r.contexts;

    const peak=strongestComparison(r);
    const w=s.weight;
    const shifts = [...r.biggest_increases.slice(0,4),...r.biggest_decreases.slice(0,4)];
    const item = row => `<div class="ws-observation${row===peak && row.target_change!==0?' peak':''}">
      <span>${esc(row.prompt)}</span><span>${token(row.before.top)} ${icon('arrow')} ${token(row.after.top)}</span>
      <span>${pct(row.before.target.probability)} \u2192 ${pct(row.after.target.probability)}</span>
      <strong class="${sign(row.target_change)}">${points(row.target_change)}</strong>
    </div>`;
    return `${replayView(s,r)}${generationView(r.generation)}
      <section class="ws-proof" id="ws-comparisons-report" tabindex="-1">
        <div class="ws-title"><h3>${t('Where else does it matter?')}</h3>
          <div class="ws-row">${button('compare',t('Edit prompts'),'','small ghost')}
            ${button('ai-explain',icon('flask')+t('Explain with AI'),'','small')}</div></div>
        <p class="ws-note">${t('Next-token winners and the probability of {token} on each input.',{token:token(first.before.target)})} \xb7
          ${t('Other winners changed {changed}/{total}',{changed:rest.filter(x=>x.top_changed).length,total:rest.length})}</p>
        <div class="ws-observation ws-columns" aria-hidden="true">
          <span>${t('Input sentence')}</span><span>${t('Top token')}</span>
          <span>${t('Target probability')}</span><span>${t('Difference')}</span>
        </div>
        ${r.contexts.map(item).join('')}
        ${interpretation(r)}
        <details class="ws-tech"><summary>${t('Which tokens gained or lost probability?')}</summary>
          <p>${esc(first.prompt)}</p>
          <div class="ws-row">${shifts.map(x=>`<span>${token(x)} <b class="${sign(x.change)}">${points(x.change)}</b></span>`).join('')||t('No measurable shift.')}</div>
          ${r.contexts.map(x=>`<p><bdi>${esc(x.prompt)}</bdi> \xb7 TV ${fmt(x.tv_distance)} \xb7 \u0394 log p ${signed(x.target_log_probability_change)}${x.most_affected?` \xb7 ${token(x.most_affected)} ${points(x.most_affected.change)}`:''}</p>`).join('')}
          <p>${t('TV is half the sum of absolute probability changes over the whole vocabulary. A single context cannot establish a universal role.')}</p>
        </details>
        ${probesView(s)}
        <div class="ws-row ws-store">
          ${button('probe',icon('search')+t('Test eight more contexts'),'id="ws-probe"','small')}
          ${button('keep',t('Keep in this tab'),'','small')}
          ${button('download',icon('down')+t('Download results'),'','small ghost')}
          <code>${esc(coordinate(w))}</code></div>
      </section>`;
  }
  function receipt(s) {
    const a=s.receipt;
    return `<div class="ws-receipt"><div><h2>${t('One weight applied')}</h2>
      <code>${esc(coordinate(a.weight))} \xb7 ${fmt(a.before)} \u2192 ${fmt(a.after)}</code>
      <p>${t('Only this session changed. Export to keep a separate checkpoint.')}</p>
      <p>${esc(a.prompt)} ${token(a.effect.before.top)} \u2192 ${token(a.effect.after.top)}</p></div>
      <div class="ws-row">
        ${button('undo',icon('undo')+t('Undo this edit'),'id="ws-undo"','primary')}
        <button data-action="tab" data-tab="history" type="button">${icon('down')}${t('Review and export')}</button>
      </div></div>`;
  }
  function executionWarning(settings) {
    if(!settings.changed)return '';
    return `<p class="ws-warning ws-execution">${t('Saved with {saved}. Now using {current}. The top token can change.',{
      saved:esc(settings.saved),current:esc(settings.current)})}</p>`;
  }
  function fileView(s) {
    const saved=s.fileTrial, r=saved.report;
    const before=r.contexts[0].before.target;
    const settings=trials.settings(saved,state.server.runtime);
    return `<section class="ws-file-review" aria-labelledby="ws-review-heading">
      <h2 id="ws-review-heading" tabindex="-1">${t('Review the saved trial')}</h2>
      <p>${t('Recorded on {model}',{model:esc(saved.model)})} ${settings.changed?'':`<code>${esc(settings.saved)}</code>`}</p>
      ${executionWarning(settings)}
      <div class="ws-row"><code>${esc(coordinate(r))}</code><span>${r.current} \u2192 ${r.value}</span>
        <strong>${t('Selected token')} ${token(before)} #${r.target_id}</strong></div>
      <ol>${saved.prompts.map(p=>`<li><bdi>${esc(p)}</bdi></li>`).join('')}</ol>
      <p class="ws-note">${t('Only these inputs, the token and the weight will be tested again. Nothing is applied.')}</p>
      ${saved.model!==state.server.model.name?`<p class="ws-warning">${t('The open model has a different name. Check the token and coordinate before comparing.')}</p>`:''}
      <div class="ws-row">
        ${button('run-file',t('Test on {model}',{model:esc(state.server.model.name)}),'id="ws-run-file"','primary')}
        ${button('close-file',t('Cancel'),'','ghost')}
      </div></section>`;
  }
  function replayView(s,report) {
    if(!s.replayed)return '';
    const result=trials.compare(s.replayed,report);
    if(!result)return '';
    const {matching,total,maxDifference,differentWeight}=result;
    return `<section class="ws-replay" role="status">
      <h3>${t('Compared with the saved trial')}</h3>
      ${executionWarning(trials.settings(s.replayed,state.server.runtime))}
      <p>${t('Top token IDs matched in {matching} of {total} predictions before and after the edit.',{matching,total})}</p>
      <p>${t('Target probability differed by up to {delta}.',{delta:points(maxDifference).replace(/^\+/,'')})}</p>
      ${differentWeight?`<p class="ws-warning">${t('The starting or stored weight differs from the saved trial.')}</p>`:''}
      <p class="ws-note">${t('Matching predictions do not verify identical model files.')}</p>
    </section>`;
  }
  async function readTrial(s,file) {
    if(!file || s.pending || !same(s))return;
    const seq=++s.fileRead;
    let trial=null, error='';
    if(file.size>trials.maxBytes) error='Choose a trial JSON file up to 8 MiB.';
    else {
      try {
        const body=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
        trial=trials.parse(JSON.parse(body));
      } catch {error='Choose a Weight Studio results file or a measured example in JSON format.';}
    }
    if(current!==s || !same(s) || s.fileRead!==seq || s.pending || state.busy || state.tab!=='studio')return;
    s.fileError=error;
    s.fileTrial=trial;
    paint(s);
    reveal(s,trial?'review-heading':'open-file','center');
  }
  async function reopen(s,entry) {
    if(s.flight) await s.flight;
    if(current!==s || !same(s) || state.tab!=='studio' || s.pending)return;
    const draft=reset();
    Object.assign(draft,{prompt:entry.prompts[0],target:entry.target,comparisons:entry.prompts.slice(1).join('\n'),
      coord:coordinate(entry.report),preset:null});
    await run(entry);
  }
  function historyView(s) {
    return `<section class="ws-history"><label>${t('Find a saved trial in this tab')}<input type="search" id="ws-filter" placeholder="${esc(t('Token, sentence or coordinate'))}" value="${esc(s.historyFilter)}"></label>
      <p class="ws-note">${t('Last 24 pinned trials. Choose one to test its value on the current revision. Download before refreshing.')}</p>
      <p id="ws-no-trials" ${s.history.some(entry=>matchesTrial(entry,s.historyFilter))?'hidden':''}>${t('No trials match your search.')}</p>
      ${s.history.map((entry,i)=>{
        const row=entry.report.contexts[0], report=entry.report;
        const text=`r${entry.revision} \xb7 ${esc(entry.prompts[0])} ${token(row.before.top)} \u2192 ${token(row.after.top)}
          \xb7 ${token(row.before.target)} \xb7 ${esc(coordinate(report))} \xb7 ${fmt(report.value)}`;
        return button('reopen',text,`data-index="${i}" ${matchesTrial(entry,s.historyFilter)?'':'hidden'}`);
      }).join('')}</section>`;
  }
  function matchesTrial(entry, query) {
    const {before,after}=entry.report.contexts[0];
    return [`r${entry.revision}`,entry.prompts[0],before.top.token,after.top.token,before.target.token,
      coordinate(entry.report),fmt(entry.report.value)].join(' ').toLowerCase().includes(query.toLowerCase());
  }
  function sweepView(s) {
    if(!s.sweep?.length) return '';
    const controls=s.trace.prompts.length>1;
    const first=s.sweep[0].report.contexts[0].before.target;
    return `<section class="ws-values" aria-labelledby="ws-sweep-title">
      <h3 id="ws-sweep-title">${t('One weight at different values')}</h3>
      <p class="ws-note">${t('Choose a measured result. Each bar shows the probability of {token}.',{token:token(s.trace.options.selected)})}
        ${t('The mark shows the starting probability of {probability}.',{probability:pct(first.probability)})}
        ${controls?t('Max TV is the largest shift in the next-token distribution across the other prompts.'):''}</p>
      <div class="ws-points ${controls?'with-controls':''}">
        <div class="ws-point-head" aria-hidden="true"><span>${t('Trial value')}</span><span>${t('Top token')}</span>
          <span>${t('Target probability')}</span>${controls?`<span>${t('Other answers changed')}</span><span>${t('Max TV')}</span>`:''}</div>
        ${s.sweep.map((item,i)=>{
          const report=item.report, row=report.contexts[0], other=report.contexts.slice(1);
          const p=row.after.target.probability, flips=other.filter(x=>x.top_changed).length;
          const shortProbability=p>0 && p<0.00001?(p*100).toExponential(2)+'%':pct(p);
          const tv=controls?Math.max(...other.map(x=>x.tv_distance)):0;
          const label=[t('Trial value'),report.value,t('Top token'),row.after.top.token||'#'+row.after.top.token_id,
            t('Target probability'),pct(p)];
          if(controls) label.push(t('Other answers changed'),flips+'/'+other.length,t('Max TV'),pct(tv));
          return button('point',`<span class="ws-stored">${fmt(report.value)}</span>
            <strong>${token(row.after.top)}</strong>
            <span class="ws-rate"><span class="ws-meter"><i style="width:${100*p}%"></i>
              <span class="ws-start" style="left:${100*first.probability}%"></span></span>${shortProbability}</span>
            ${controls?`<small><span>${t('Other answers changed')} </span>${flips}/${other.length}</small>
              <small><span>${t('Max TV')} </span>${pct(tv)}</small>`:''}`,
            `data-index="${i}" title="${report.value}" aria-label="${esc(label.join(' '))}" aria-pressed="${s.checked?.report.value===report.value}"`);
        }).join('')}</div></section>`;
  }
  async function sweep(s, custom) {
    const ref=traceTarget(s), w=s.weight;
    const proposed=numberValue(s);
    const span=Math.max(Math.abs(w.value),Math.abs(w.suggested_value??0),Number.isFinite(proposed)?Math.abs(proposed):0,1e-4);
    const values=custom||[-span,0,w.value,span/2,span,span*1.5];
    if (!custom && Number.isFinite(proposed)) values.push(proposed);
    const trials=[...new Set(values)].sort((a,b)=>a-b);
    s.pending=true;
    s.error='';
    s.sweep=[];
    s.sweeping=true;
    s.status='Running one weight at several values';
    paint(s);
    clearTimeout(s.timer);
    const stopped=()=>s!==current || !same(s) || state.tab!=='studio' || s.cancel;
    try {
      if(s.flight) await s.flight;
      if(stopped())return;
      let expected;
      for await(const {preview,report,total} of streamApi('/studio/sweep',{...ref,...address(w),values:trials})) {
        if(s!==current || !same(s))break;
        expected=total;
        s.sweep.push({preview,report});
        if(stopped())break;
        s.status='Running one weight at several values {current} / {total}';
        s.statusValues={current:s.sweep.length,total};
        update(s);
      }
      if(!stopped() && expected!==s.sweep.length) throw new Error(t('The comparison stopped early. Run it again.'));
    } catch(e) {if(!stopped())s.error=e.message;}
    finally {
      s.status='';
      s.pending=false;
      s.cancel=false;
      s.sweeping=false;
      paint(s);
      if(current===s && state.tab==='studio') {
        if(s.error) reveal(s,'status');
        else document.querySelector('.ws-values')?.scrollIntoView?.({block:'nearest'});
      }
    }
  }
  function statusView(s) {
    return `<div id="ws-status" role="status" tabindex="-1">${status(s)}</div>`;
  }
  function panel(s) {
    if (!s.trace) return statusView(s);
    const candidates=candidateView(s);
    return `${s.weight?`<div class="ws-toolbar">
      <details data-disclosure="studio-candidates" class="ws-picker">
        <summary>${icon('layers')}${t('Choose another weight')}</summary>
        ${candidates}</details>
      <span class="ws-caption">${t('Trial only. Apply to change this session.')}</span>
      ${button('return-input',t('Edit the input'),'','small ghost ws-back')}
    </div>`:statusView(s)+candidates}
      ${s.weight?`<div class="ws-desk" id="ws-desk" tabindex="-1" role="region" aria-label="${esc(t('Edit one weight'))}">
        ${editor(s)}
        <div class="ws-output"><div id="ws-result" aria-live="polite" aria-atomic="true">${prediction(s)}</div>
          ${statusView(s)}
          <div id="ws-actions">${actions(s)}</div></div>
      </div>
      <div id="ws-values">${sweepView(s)}</div>
      <div id="ws-evidence">${evidence(s)}</div>`:''}`;
  }
  function view() {
    if(canRun && !canRun())return `<div id="ws-root" lang="${esc(locale())}">
      <div class="ws-title"><h1>${t('Weight studio')}</h1></div>
      <section class="ws-prompt"><p>${t('This model is open for inspection. Review the execution requirements to run a trial.')}</p>
        <div>${button('requirements',t('Check requirements'),'','primary')}</div></section></div>`;
    const s=same(current)?current:reset();
    if(!s.started && s.preset!=null && s.presetLocale!==locale()) {
      Object.assign(s,exampleDraft(presets(),s.preset));
    }
    return `<div id="ws-root" lang="${esc(locale())}">
      ${s.receipt?receipt(s):''}
      ${s.sweeping?button('stop',t('Stop after this value'),'','small'):''}
      ${s.fileTrial?fileView(s):''}
      <fieldset id="ws-controls"  ${s.pending||s.fileTrial?'disabled':''}>${inputs(s)}
        <div id="ws-panel">${panel(s)}</div>
      </fieldset></div>`;
  }
  function errorLabel(message) {
    const dynamic = [
      [/^Use prompts of at most (?<n>\d+) tokens for next-token analysis\.$/,'Use prompts of at most {n} tokens for next-token analysis.'],
      [/^Internal weight search supports a primary prompt of up to (?<n>\d+) tokens\.$/,'Internal weight search supports a primary prompt of up to {n} tokens.'],
      [/^Target text must fit within (?<n>\d+) characters\.$/,'Target text must fit within {n} characters.'],
      [/^Provide one to (?<n>\d+) prompts with at most (?<max>\d+) characters each\.$/,'Provide one to {n} prompts with at most {max} characters each.'],
      [/^Unknown tensor: (?<tensor>.+)$/s,'Unknown tensor: {tensor}'],
      [/^Indices must contain (?<n>\d+) dimensions for (?<tensor>.+)\.$/s,'Indices must contain {n} dimensions for {tensor}.'],
      [/^Tensor index out of bounds: (?<index>.+)$/s,'Tensor index out of bounds: {index}'],
      [/^(?<tensor>.+) is not an executable model parameter$/s,'{tensor} is not an executable model parameter']
    ];
    for (const [pattern, key] of dynamic) {
      const match=pattern.exec(message);
      if (match) return t(key,match.groups);
    }
    return t(message);
  }
  function status(s) {
    if (s.error) return `<div class="ws-problem" role="alert">${esc(errorLabel(s.error))}
      ${button('retry',s.retryTokens!=null?t('Retry this value'):t('Refresh and retry'),'','small')}</div>`;
    const key = s.status || (s.flight?'Running the full model\u2026':'');
    const label = key ? t(key,s.statusValues) : '';
    return label?`<span class="spinner"></span> ${esc(label)}`:'';
  }
  function reveal(s, id, align='nearest') {
    if(current!==s || state.tab!=='studio')return;
    const target=$(id);
    if(!target || target.disabled)return;
    target.focus({preventScroll:true});
    target.scrollIntoView?.({block:align});
  }
  function paint(s) {
    if (current===s && state.tab==='studio') {
      const focus = document.activeElement?.id;
      render();
      // HTML parsing removes an initial newline immediately after a textarea tag.
      const controls=$('comparisons');
      if(controls && controls.value!==s.comparisons)controls.value=s.comparisons;
      if(focus?.startsWith('ws-')) document.getElementById(focus)?.focus({preventScroll:true});
    }
  }
  function update(s) {
    if (current!==s || state.tab!=='studio' || !$('root')) return;
    $('status').innerHTML=status(s);
    if (!$('result')||!s.weight) return;
    $('chart').innerHTML=graphic(s);
    $('result').innerHTML=prediction(s);
    $('actions').innerHTML=actions(s);
    $('evidence').innerHTML=evidence(s);
    $('values').innerHTML=sweepView(s);
  }
  function invalidate(s) {
    clearTimeout(s.timer);
    s.seq++;
    s.checked=null;
    s.probes=null;
    s.retryTokens=null;
    s.replayed=null;
    s.error='';
  }
  async function check(s,tokens=0) {
    if(!s.weight || !s.trace || !same(s) || state.tab!=='studio') return;
    clearTimeout(s.timer);
    const seq=++s.seq;
    const value=numberValue(s);
    if (!Number.isFinite(value)) return;
    if(s.flight) await s.flight;
    if(seq!==s.seq || current!==s || !same(s) || state.tab!=='studio') return;
    const request = {...traceTarget(s),...address(s.weight),value,tokens};
    s.error='';
    s.retryTokens=null;
    s.flight=api('/studio/check',request).then(result=>{
      if(s.seq===seq && same(s)) s.checked=result;
    }).catch(e=>{
      if(s.seq===seq) {
        s.error=e.message;
        s.retryTokens=tokens;
        s.checked=null;
      }
    }).finally(()=>{s.flight=null; update(s);});
    update(s);
    await s.flight;
  }
  function selectWeight(s, w, initial) {
    invalidate(s);
    s.weight=w;
    s.sweep=null;
    s.sweepText='';
    if (!w) return;
    const proposed=initial??w.suggested_value??0;
    s.value=String(proposed);
    const distance=Math.max(Math.abs(w.value-proposed),Math.abs(w.value)*0.3,0.0001);
    s.lo=Math.min(0,w.value,proposed)-distance*0.45;
    s.hi=Math.max(0,w.value,proposed)+distance*0.45;
  }
  function editValue(s, input) {
    invalidate(s);
    s.value=input;
    if ($('value').value!==input) $('value').value=input;
    if(Number.isFinite(numberValue(s))) {
      const slider=$('slider');
      if(numberValue(s)<s.lo) slider.min=s.lo=numberValue(s);
      if(numberValue(s)>s.hi) slider.max=s.hi=numberValue(s);
      if(slider.value!==input) slider.value=input;
      const scale=slider.nextElementSibling;
      scale.firstElementChild.textContent=fmt(s.lo);
      scale.lastElementChild.textContent=fmt(s.hi);
      if(!s.dragging) s.timer=setTimeout(()=>check(s),450);
    }
    update(s);
  }
  async function prepare(s, label, task) {
    if(s.pending || current!==s) return;
    invalidate(s);
    s.pending=true;
    s.status=label;
    s.weight=null;
    paint(s);
    let ok=false;
    try {
      if (s.flight) await s.flight;
      if(current!==s || !same(s)) return;
      await task();
      ok=true;
    } catch(e) { s.error=e.message; }
    finally {
      s.status='';
      s.pending=false;
      if(same(s) && current===s) paint(s);
    }
    if (ok && current===s && s.weight) {
      const seq=s.seq+1;
      await check(s);
      const focus=document.activeElement;
      if(seq===s.seq && (!focus || focus===document.body || focus.id==='ws-run' || focus.id==='main')) {
        reveal(s,s.error?'status':'desk');
      }
    } else if(s.error) reveal(s,'status');
  }
  async function run(stored=null) {
    const s=current;
    if(s.pending) return;
    s.started=true;
    s.trace=null;
    s.mode='output';
    s.inner=null;
    s.layer=null;
    const prompts=[s.prompt,...compareList(s)];
    await prepare(s,'Reading the model and comparing prompts\u2026',async()=>{
      if (prompts.length>8) throw Error('Choose at most seven comparison prompts.');
      const coord=s.coord.trim()?parseCoordinate(s.coord):null;
      if(stored) s.targetId=stored.report.target_id;
      if(stored?.report.contexts)s.replayed=stored;
      const selection = s.targetId!=null ? {target_id:s.targetId} : {target:s.target};
      s.trace=await api('/studio/trace',{...ctx(),prompts,...selection});
      if(s.replayed && s.trace.options.selected.token!==s.replayed.report.contexts[0].before.target.token) {
        s.trace=null;
        s.targetId=null;
        throw Error('The saved token ID has different text on this model. Open the original model or choose a new target.');
      }
      if (coord) {
        s.mode='manual';
        const info=await api('/studio/inspect',{...traceRef(s),...coord});
        if (!s.target && !stored && ['output','tied'].includes(info.mechanism.kind)) {
          s.trace.options=(await api('/studio/select',{...traceRef(s),target_id:info.mechanism.token_id})).options;
        }
        selectWeight(s,{...info,value:info.current},stored?.report.value);
        if(stored?.report.contexts)s.replayed=stored;
      } else selectWeight(s,s.trace.options.candidates[0]);
    });
  }
  function selectToken(s, id) {
    return prepare(s,'Reading candidate weights\u2026',async()=>{
      const next=await api('/studio/select',{...traceRef(s),target_id:id});
      s.trace.options=next.options;
      s.targetId=id;
      s.target=next.options.selected.token;
      s.mode='output';
      s.preset=null;
      s.coord='';
      s.imported=false;
      selectWeight(s,next.options.candidates[0]);
    });
  }
  function findInner(s) {
    return prepare(s,'Testing individual internal weights\u2026',async()=>{
      const inner=await api('/studio/inner',{...traceTarget(s),layer:s.layer});
      s.inner=inner;
      s.mode='inner';
      s.layer=inner.layer;
      s.coord='';
      selectWeight(s,inner.candidates[0]);
    });
  }
  function snapshot(s) {
    return {schema:trials.schema,version:state.server.version,revision:s.revision,model:state.server.model.name,
      device:state.server.runtime?.compatibility?.device || undefined,
      execution_dtype:s.trace.options.execution_dtype,storage_dtype:s.checked.preview.dtype,
      requested_value:s.checked.preview.value,prompts:s.trace.prompts,target:s.target,
      sweep:s.sweep?.map(x=>x.report)||[], probes:s.probes||null, report:s.checked.report};
  }
  function download(s) {
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([JSON.stringify(snapshot(s),null,2)],{type:'application/json'}));
    a.download='weight-studio-r'+s.revision+'.json';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  function apply(s, undo) {
    if(s.flight || s.pending || !same(s)) return;
    const checked=s.checked;
    if(!undo && (!checked?.preview.changed || checked.preview.value!==numberValue(s))) return;
    if(undo && !s.receipt) return;
    return action(undo?t('Restoring\u2026'):t('Applying one weight\u2026'),async()=>{
      const result = undo ? await api('/undo',s.receipt.context) :
        await api('/weight-apply',{...checked.preview.request,preview_id:checked.preview.preview_id});
      const next = reset();
      const receipt = undo?null:{weight:address(s.weight),before:checked.report.current,after:checked.report.value,
        prompt:s.prompt, effect:checked.report.contexts[0],context:{session_id:s.session_id,revision:result.revision}};
      Object.assign(next,{prompt:s.prompt,target:s.target,comparisons:s.comparisons,coord:s.coord,
        preset:s.preset,presetLocale:s.presetLocale,started:true,targetId:s.targetId,receipt,revision:result.revision});
      if(result.state_refresh_required) {
        state.manualApplied={session:s.session_id,revision:result.revision,changes:1,refreshWarning:result.warning,reopenRequired:true};
        throw Error(result.warning);
      }
      await refreshAfterEdit();
      if(undo) toast(t('Restored the previous weight.'));
      reveal(next,undo?'run':'undo','center');
    });
  }
  async function dispatch(b) {
    const s=current, key=b.dataset.ws, i=Number(b.dataset.index);
    if(key==='requirements') return requirements();
    if(key==='stop' && s.pending) {s.cancel=true;b.disabled=true;return;}
    if (!same(s) || s.pending || state.busy) return;
    if(key==='open-file')return $('file').click();
    if(key==='close-file') {s.fileTrial=null;paint(s);return reveal(s,'open-file');}
    if(key==='run-file' && s.fileTrial)return reopen(s,s.fileTrial);
    if(s.fileTrial)return;
    if(key==='ai-plan') return openAssistant('plan',null,locale());
    if(key==='ai-explain' && s.checked) return openAssistant('explain',s.checked.report,locale());
    if(key==='sweep') return sweep(s);
    if(key==='point') {
      if(s.flight) return;
      const item=s.sweep[i];
      invalidate(s);
      s.value=String(item.preview.value);
      s.lo=Math.min(s.lo,item.preview.value);
      s.hi=Math.max(s.hi,item.preview.value);
      s.checked=item;
      paint(s);
      reveal(s,'desk');
      return;
    }
    if(key==='preset') {
      invalidate(s);
      if(s.flight) await s.flight;
      if(current!==s || state.tab!=='studio' || !presets().some(ex=>ex.id===i)) return;
      reset(i);
      await run();
    }
    if(key==='clear') {s.coord='';s.imported=false;await run();}
    if(key==='review')return reveal(s,'comparisons-report','start');
    if(key==='return-input')return reveal(s,'prompt','center');
    if(key==='copy') {
      try {await navigator.clipboard.writeText(coordinate(s.weight));toast(t('Coordinate copied.'));}
      catch {toast(t('Select the coordinate to copy it manually.'),true);}
      return;
    }
    if(key==='retry') {
      if(s.retryTokens==null)return run(s.replayed);
      const tokens=s.retryTokens;
      await check(s,tokens);
      return reveal(s,s.error?'status':tokens?'generation':'desk');
    }
    if(key==='compare') {s.custom=true;$('settings').open=true;$('comparisons').focus();}
    if(key==='token') await selectToken(s,Number(b.dataset.id));
    if(key==='inner') await findInner(s);
    if(key==='weight'||key==='output') {
      if(key==='output') {s.mode='output';s.coord='';}
      const rows=s.mode==='inner'?s.inner.candidates:s.trace.options.candidates;
      selectWeight(s,rows[key==='weight'?i:0]);
      paint(s);
      const seq=s.seq+1;
      await check(s);
      if(seq===s.seq && document.activeElement===document.body) reveal(s,s.error?'status':'desk');
    }
    if(key==='matrix') {
      clearTimeout(s.timer);
      if(s.flight)await s.flight;
      if(current===s && state.tab==='studio')await openWeight(s.weight);
    }
    if(key==='zero') editValue(s,'0');
    if(key==='reverse') editValue(s,String(-s.weight.value));
    if(key==='suggest') editValue(s,String(s.weight.suggested_value));
    if(key==='reset') editValue(s,String(s.weight.value));
    if(key==='check'||key==='generate') {
      const seq=s.seq+1;
      await check(s,key==='generate'?8:0);
      if(s.seq===seq && (!document.activeElement || document.activeElement===document.body)) {
        reveal(s,s.error?'status':key==='generate'?'generation':'desk');
      }
    }
    if(key==='apply'||key==='undo') await apply(s,key==='undo');
    if(key==='download' && s.checked) download(s);
    if(key==='probe' && s.checked && !s.flight) return probe(s);
    if(key==='probe-row' && s.probes && !s.flight) {
      const row=s.probes.contexts[i];
      const next=reset();
      const watch=row.most_affected||row.before.target;
      Object.assign(next,{prompt:row.prompt,target:watch.token,targetId:watch.token_id,
        comparisons:s.trace.prompts.filter(p=>p!==row.prompt).slice(0,7).join('\n'),
        coord:coordinate(s.weight),preset:null});
      await run({report:{value:s.probes.value,target_id:watch.token_id}});
    }
    if(key==='keep' && s.checked) {
      s.history=[snapshot(s),...s.history].slice(0,24);
      paint(s);
      toast(t('Saved in this tab until refresh.'));
    }
    if(key==='reopen')return reopen(s,s.history[i]);
    if(key==='history') {s.showHistory=!s.showHistory;paint(s);reveal(s,s.showHistory?'filter':'prompt');}
  }
  document.addEventListener('click',e=>{
    const b=e.target.closest('#ws-root [data-ws]');
    if(b && !b.disabled) dispatch(b).catch(err=>toast(errorLabel(err.message),true));
  });
  document.addEventListener('submit',e=>{
    if(e.target.id==='ws-custom') {
      e.preventDefault();
      if(current.pending || state.busy || !same(current))return;
      const input=$('numbers'), entries=input.value.trim().split(/\s+/);
      if(entries.length>8 || entries.some(x=>!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/.test(x) || !Number.isFinite(Number(x)))) {
        input.setAttribute('aria-invalid','true');
        $('numbers-error').textContent=t('Use spaces between numbers and a decimal point. Enter up to 8 values.');
        input.focus();
        return;
      }
      sweep(current,entries.map(Number));
      return;
    }
    if(e.target.id!=='ws-form')return;
    e.preventDefault();
    if(!current.pending && !state.busy) run();
  });
  document.addEventListener('change',e=>{
    if(e.target.id==='ws-file') {
      const file=e.target.files[0];
      e.target.value='';
      return readTrial(current,file);
    }
    if(e.target.id==='ws-layer') {
      current.layer=Number(e.target.value);
      findInner(current);
    }
  });
  document.addEventListener('toggle',e=>{
    if(e.target===$('settings') && same(current)) current.custom=e.target.open;
  },true);
  document.addEventListener('pointerdown',e=>{
    if (e.target.id==='ws-slider') {
      current.dragging=true;
      clearTimeout(current.timer);
    }
  });
  function endDrag() {
    if (!current?.dragging) return;
    current.dragging=false;
    if (!current.checked) check(current);
  }
  document.addEventListener('pointerup',endDrag);
  document.addEventListener('pointercancel',endDrag);
  document.addEventListener('input',e=>{
    if(!e.target.closest('#ws-root') || !same(current)) return;
    const s=current, key=e.target.id.slice(3), v=e.target.value;
    if(key==='numbers') {
      s.sweepText=v;
      e.target.removeAttribute('aria-invalid');
      $('numbers-error').textContent='';
    } else if(key==='filter') {
      s.historyFilter=v;
      $('no-trials').hidden=s.history.some(entry=>matchesTrial(entry,v));
      document.querySelectorAll('[data-ws=reopen]').forEach(b=>{b.hidden=!matchesTrial(s.history[Number(b.dataset.index)],v);});
    } else if(key==='slider'||key==='value') editValue(s,v);
    else if(['prompt','target','comparisons','coord'].includes(key)) {
      invalidate(s);
      s[key]=v;
      if(key==='prompt') $('spacing').hidden=!v.endsWith(' ');
      document.querySelector('#ws-root .ws-goal')?.remove();
      if(key==='target') s.targetId=null;
      $('settings').querySelector('summary').innerHTML=comparisonLabel(s);
      s.preset=null;
      s.custom=$('settings').open;
      s.weight=s.trace=null;
      s.imported=false;
      $('panel').innerHTML=statusView(s);
      $('form').querySelectorAll('.ws-choices,.ws-note').forEach(x=>x.remove());
      $('form').querySelectorAll('[aria-pressed]').forEach(x=>x.setAttribute('aria-pressed','false'));
    }
  });
  function startExample() {
    if(canRun && !canRun()) return;
    const greeting=locale()==='ko' && window.location.hash.toLowerCase()==='#studio-ko-example';
    reset(isDemo()?0:qwenExample()?(greeting?3:6):2);
    return run();
  }
  return {choose,run,view,startExample,setPlan};
};
