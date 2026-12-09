/* Structured evaluation inputs preserve authored text and the measured protocol. */
window.NWLEvaluationUI = function ({esc, number}) {
  const encode = value => JSON.stringify(value, null, 2);
  const rawFormat = () => ({mode:'raw',system:'',template_name:null,enable_thinking:null});
  const parseDocument = text => {
    if (typeof text !== 'string') return text;
    try { return JSON.parse(text); }
    catch { return text.split(/\r?\n/).filter(line=>line.trim()).map(line=>JSON.parse(line)); }
  };
  function datasetRows(dataset) {
    const document = parseDocument(dataset);
    const rows = Array.isArray(document) ? document : Array.isArray(document?.examples) ? document.examples : document && Object.hasOwn(document,'prompt') ? [document] : null;
    if (!rows || rows.some(row=>!row || typeof row!=='object' || Array.isArray(row))) throw new Error('Use an example array, JSONL, or a dataset object containing examples.');
    return {document,rows};
  }
  function replaceRows(task, rows) {
    const source = task.dataset, {document} = datasetRows(source);
    const changed = Array.isArray(document) ? rows : Array.isArray(document.examples) ? {...document,examples:rows} : rows.length===1 ? rows[0] : rows;
    task.dataset = typeof source==='string' ? encode(changed) : changed;
  }
  function readSuite(text) {
    const suite = JSON.parse(text);
    if (!suite || typeof suite!=='object' || Array.isArray(suite) || !Array.isArray(suite.tasks) || suite.tasks.some(task=>!task || typeof task!=='object' || Array.isArray(task))) throw new Error('A suite must be an object containing a tasks array.');
    return suite;
  }
  function newTask(id) {
    return {id,name:'New task',dataset:{name:'New task examples',examples:[{id:'example-1',prompt:'',target:'',split:'holdout'}]},split:'holdout',max_new_tokens:16,stop:[],prompt_format:rawFormat()};
  }
  function demoSuite() {
    const task = (id,name,pairs) => ({id,name,dataset:{name,description:'Authored demo inputs overlap the disclosed demo training corpus. They check functionality only.',examples:pairs.map(([prompt,target],index)=>({id:id+'-'+(index+1),prompt,target,split:'holdout'}))},split:'holdout',max_new_tokens:16,stop:[],prompt_format:rawFormat()});
    return {schema:'nwl-evaluation-suite-v1',name:'Demo task comparison',tasks:[task('greetings','Greetings',[['hello',' world'],['good',' morning']]),task('arithmetic','Arithmetic examples',[['1 + 1 =',' 2'],['2 + 2 =',' 4']])]};
  }
  const emptySuite = () => ({schema:'nwl-evaluation-suite-v1',name:'My evaluation suite',tasks:[newTask('task-1')]});
  function inputSpec(fields) {
    if (fields.promptMode==='raw') return rawFormat();
    return {mode:fields.promptMode,system:fields.promptSystem,template_name:fields.promptTemplate===''?null:fields.promptTemplate,enable_thinking:fields.promptThinking===''?null:fields.promptThinking==='true'};
  }
  function promptFields(spec, prefix) {
    const format = {...rawFormat(),...(spec||{})}, suite = Number.isInteger(prefix);
    const attribute = key => suite ? `data-suite-task="${prefix}" data-suite-format="${key}"` : `data-research-field="${{mode:'promptMode',system:'promptSystem',template_name:'promptTemplate',enable_thinking:'promptThinking'}[key]}"`;
    const options = (values,current) => values.map(([value,label])=>`<option value="${esc(value)}" ${String(current??'')===value?'selected':''}>${label}</option>`).join('');
    return `<details class="settings-details prompt-format-settings" data-disclosure="prompt-format-${suite?'task-'+prefix:'single'}"><summary>Prompt format · ${format.mode==='chat'?'Native chat template':'Raw text'}</summary><label>How to format these evaluation prompts<select ${attribute('mode')}>${options([['raw','Raw text · exactly as entered'],['chat','Native chat template']],format.mode)}</select></label>${format.mode==='chat'?`<label>System message · optional<textarea rows="2" maxlength="2048" ${attribute('system')}>${esc(format.system)}</textarea></label><label>Template name · optional<input maxlength="128" ${attribute('template_name')} value="${esc(format.template_name??'')}" placeholder="Use the tokenizer default"></label><label>Thinking option<select ${attribute('enable_thinking')}>${options([['','Keep the template default'],['false','Disable thinking explicitly'],['true','Enable thinking explicitly']],format.enable_thinking)}</select></label><p class="caption">Use the local tokenizer's native chat template with one user message. An explicit thinking option requires a template that supports it. The server records the exact rendered inputs and rejects unsupported formatting before scoring.</p>`:'<p class="caption">The prompt is evaluated as entered. No chat template or system message is added.</p>'}<p class="caption">These settings apply to this evaluation only. Other research tools keep their own input protocol.</p></details>`;
  }
  function suiteEditor(text) {
    let suite;
    try { suite = readSuite(text); }
    catch { return `<div class="callout warning"><p>Correct the suite JSON to use the task editor.</p></div>${suiteJson(text)}`; }
    return `<label>Suite name<input data-suite-field="name" value="${esc(suite.name??'')}" required></label><p class="caption">Fix all tasks and their inputs before comparing. Each task has equal weight in the summary; individual outcomes stay visible.</p><div class="suite-tasks">${suite.tasks.map((task,index)=>taskEditor(task,index,suite.tasks.length)).join('')}</div><button class="small" type="button" data-action="research-suite-add-task" ${suite.tasks.length>=8?'disabled':''}>Add task</button>${suiteJson(text)}`;
  }
  function suiteJson(text) {
    return `<details class="json-editor" data-disclosure="json-suite"><summary>Edit or import suite JSON</summary><label>Complete task suite · JSON<textarea rows="8" data-research-field="suite">${esc(text)}</textarea></label><label class="button-link">Load suite file<input type="file" id="research-suite-file" accept=".json,application/json" hidden></label></details>`;
  }
  function taskEditor(task,index,total) {
    let rows;
    try { rows = datasetRows(task.dataset).rows; }
    catch { return `<fieldset class="suite-task"><legend>Task ${index+1}</legend><p class="info-note">This task's dataset cannot be edited as rows. Correct its dataset in the suite JSON; existing data has been retained.</p><button class="small ghost" type="button" data-action="research-suite-remove-task" data-suite-task="${index}" ${total<=1?'disabled':''}>Remove task</button></fieldset>`; }
    const split = task.split??'holdout', selected = rows.filter(row=>row.split===split).length;
    const stop = task.stop??[], stopMode = Array.isArray(stop)&&stop.length===0?'eos':Array.isArray(stop)&&stop.length===1&&stop[0]==='\n'?'newline':'custom';
    return `<fieldset class="suite-task" data-suite-card="${index}"><legend>Task ${index+1}</legend><div class="suite-task-heading"><label>Task name<input data-suite-task="${index}" data-suite-field="name" value="${esc(task.name??task.id??'')}" required></label><button class="small ghost" type="button" data-action="research-suite-remove-task" data-suite-task="${index}" ${total<=1?'disabled':''} aria-label="Remove task ${index+1}">Remove task</button></div><p class="caption suite-task-count">${selected} selected ${selected===1?'example':'examples'} · ${rows.length} declared · ${esc(split)} split</p>${rows.map((row,rowIndex)=>exampleEditor(row,index,rowIndex,rows.length)).join('')}<button class="small" type="button" data-action="research-suite-add-example" data-suite-task="${index}">Add example to this task</button>${promptFields(task.prompt_format,index)}<details class="settings-details" data-disclosure="suite-task-settings-${index}"><summary>Task settings</summary><label>Stable task ID<input data-suite-task="${index}" data-suite-field="id" value="${esc(task.id??'')}" required></label><div class="form-row"><label>Evaluate split<select data-suite-task="${index}" data-suite-field="split">${['holdout','validation','edit'].map(value=>`<option ${value===split?'selected':''}>${value}</option>`).join('')}</select></label><label>Maximum generated tokens<input type="number" min="1" max="128" step="1" data-suite-task="${index}" data-suite-field="max_new_tokens" value="${esc(task.max_new_tokens??16)}" required></label></div><label>Stop generation<select data-suite-task="${index}" data-suite-field="stop_mode"><option value="eos" ${stopMode==='eos'?'selected':''}>At the model's end-of-answer token or token limit</option><option value="newline" ${stopMode==='newline'?'selected':''}>Also stop at the first line break</option>${stopMode==='custom'?'<option value="custom" selected>Custom markers retained from JSON</option>':''}</select></label>${stopMode==='custom'?`<p class="caption">Custom markers: <code>${esc(JSON.stringify(stop))}</code>. Change them in the suite JSON.</p>`:''}</details></fieldset>`;
  }
  function exampleEditor(row,task,index,total) {
    const references = Array.isArray(row.answers)?row.answers:[row.target??''];
    return `<div class="example-row suite-example"><div class="example-row-head"><span>${esc(row.id??'Example '+(index+1))}</span><button class="small ghost" type="button" data-action="research-suite-remove-example" data-suite-task="${task}" data-suite-row="${index}" ${total<=1?'disabled':''} aria-label="Remove example ${index+1} from task ${task+1}">Remove</button></div><label>Prompt<textarea rows="2" data-suite-task="${task}" data-suite-row="${index}" data-suite-example="prompt">${esc(row.prompt??'')}</textarea></label>${references.map((answer,answerIndex)=>`<label>${references.length===1?'Expected answer':'Accepted answer '+(answerIndex+1)+(answer===row.target?' · scored target':'')}<textarea rows="2" data-suite-task="${task}" data-suite-row="${index}" data-suite-example="answer" data-suite-answer="${answerIndex}">${esc(answer)}</textarea></label>`).join('')}<label>Data split<select data-suite-task="${task}" data-suite-row="${index}" data-suite-example="split">${['holdout','validation','edit'].map(value=>`<option ${row.split===value?'selected':''}>${value}</option>`).join('')}</select></label></div>`;
  }
  function changeSuite(text,element) {
    const suite = readSuite(text), data = element.dataset;
    if (!Object.hasOwn(data,'suiteTask')) suite[data.suiteField] = element.value;
    else {
      const task = suite.tasks[Number(data.suiteTask)];
      if (!task) throw new Error('The selected task is no longer present.');
      if (data.suiteFormat) {
        const key = data.suiteFormat;
        task.prompt_format = {...rawFormat(),...(task.prompt_format||{})};
        task.prompt_format[key] = key==='enable_thinking' ? (element.value===''?null:element.value==='true') : key==='template_name'&&element.value==='' ? null : element.value;
        if (key==='mode'&&element.value==='raw') Object.assign(task.prompt_format,rawFormat());
      } else if (data.suiteExample) {
        const rows = datasetRows(task.dataset).rows, row = rows[Number(data.suiteRow)];
        if (data.suiteExample==='answer') updateAnswer(row,Number(data.suiteAnswer),element.value);
        else row[data.suiteExample] = element.value;
        replaceRows(task,rows);
      } else if (data.suiteField==='stop_mode') {
        if (element.value==='eos') task.stop=[];
        else if (element.value==='newline') task.stop=['\n'];
      } else task[data.suiteField] = data.suiteField==='max_new_tokens'?Number(element.value):element.value;
    }
    return encode(suite);
  }
  function updateAnswer(row,index,value) {
    if (Array.isArray(row.answers)) {
      const previous = row.answers[index];
      row.answers[index] = value;
      if (row.target===previous) row.target=value;
    } else row.target=value;
  }
  function editSuite(text,action,data) {
    const suite = readSuite(text), index=Number(data.suiteTask);
    if (action==='research-suite-add-task') {
      if (suite.tasks.length>=8) throw new Error('A suite supports at most eight tasks.');
      let id=suite.tasks.length+1;while(suite.tasks.some(task=>task.id==='task-'+id))id++;
      suite.tasks.push(newTask('task-'+id));
    } else if (action==='research-suite-remove-task') {
      if(suite.tasks.length<=1)throw new Error('Keep at least one task in the suite.');
      suite.tasks.splice(index,1);
    } else {
      const task=suite.tasks[index],rows=datasetRows(task.dataset).rows;
      if(action==='research-suite-add-example') {
        let id=rows.length+1;while(rows.some(row=>row.id==='example-'+id))id++;
        rows.push({id:'example-'+id,prompt:'',target:'',split:task.split??'holdout'});
      } else if(action==='research-suite-remove-example') {
        if(rows.length<=1)throw new Error('Keep at least one example in each task.');
        rows.splice(Number(data.suiteRow),1);
      }
      replaceRows(task,rows);
    }
    return encode(suite);
  }
  function promptManifest(manifest) {
    if(!manifest)return '';
    const spec=manifest.prompt_format||manifest.format||manifest.protocol||{},mode=spec.mode||manifest.mode;
    return `<details class="prompt-evidence"><summary>Measured prompt format${mode?' · '+esc(mode):''}</summary><p class="caption">Formatting was fixed before scoring. Exact template, rendered-input and token identities are retained in the full measurements.</p><pre>${esc(encode(manifest))}</pre></details>`;
  }
  function suiteResult(result) {
    const tasks=result.tasks||[],complete=result.status==='completed'&&tasks.every(task=>task.status==='completed'),aggregate=complete?result.aggregate:null;
    let html=`<div class="callout ${complete?'neutral':'warning'} suite-status"><p>${complete?'All fixed tasks completed.':'This suite is incomplete. Completed measurements are retained, and no overall score is reported.'}</p></div>`;
    if(aggregate) {
      const interval=aggregate.primary_confidence_interval?.interval;
      html+=`<h3>Equal-task mean · normalized exact match</h3><div class="table-wrap"><table class="suite-aggregate"><thead><tr><th>Original</th><th>Current</th><th>Change</th><th>Paired interval</th></tr></thead><tbody><tr><td class="numeric">${number(aggregate.baseline)}</td><td class="numeric">${number(aggregate.current)}</td><td class="numeric">${number(aggregate.mean_delta)}</td><td>${interval?`[${number(interval[0])}, ${number(interval[1])}]`:'Not estimated'}</td></tr></tbody></table></div><p class="info-note">Each task has equal weight, regardless of its number of examples. The interval resamples questions within the fixed tasks. This is not an estimate across all tasks, models or abilities.</p>${(aggregate.primary_confidence_interval?.warnings||[]).map(warning=>`<p class="info-note">${esc(warning)}</p>`).join('')}`;
    } else html+='<p class="info-note suite-incomplete">Overall result unavailable. Do not average the completed tasks as if the entire suite had finished.</p>';
    html+=`<div class="table-wrap"><table class="suite-task-results"><thead><tr><th>Task</th><th>Status</th><th>Examples</th><th>Original match</th><th>Current match</th><th>Change</th><th>Regressions</th></tr></thead><tbody>${tasks.map(task=>{const report=task.comparison||{},before=report.baseline?.aggregate,after=report.current?.aggregate,difference=report.difference?.aggregate;return `<tr><td>${esc(task.name||task.id)}</td><td>${esc(task.status)}</td><td class="numeric">${number(task.selected_examples)}</td><td class="numeric">${number(before?.normalized_exact_match)}</td><td class="numeric">${number(after?.normalized_exact_match)}</td><td class="numeric">${number(difference?.normalized_exact_match)}</td><td class="numeric">${number(difference?.regressed_examples?.normalized_exact_match)}</td></tr>`;}).join('')}</tbody></table></div><p class="caption">Match scores range from 0 to 1. Log-probability changes remain separate in each task's full report. Evaluation never chooses or applies a winning edit.</p>`;
    for(const [index,task] of tasks.entries()) {
      const comparison=task.comparison||{},baseline=comparison.baseline?.examples||[],current=comparison.current?.examples||[],ids=[...new Set([...baseline,...current].map(row=>row.id))];
      html+=`<details class="task-result-details" data-disclosure="suite-result-${index}"><summary>${esc(task.name||task.id)} · measured answers</summary>${ids.length?`<div class="table-wrap"><table><thead><tr><th>Example</th><th>Original answer</th><th>Current answer</th><th>Match change</th></tr></thead><tbody>${ids.map(id=>{const before=baseline.find(row=>row.id===id),after=current.find(row=>row.id===id);return `<tr><td>${esc(id)}</td><td><pre class="answer-output">${before?esc(before.completion):'Not measured'}</pre></td><td><pre class="answer-output">${after?esc(after.completion):'Not measured'}</pre></td><td class="numeric">${before&&after?number(after.metrics.normalized_exact_match-before.metrics.normalized_exact_match):'—'}</td></tr>`;}).join('')}</tbody></table></div>`:'<p class="caption">No answer measurement was returned for this task.</p>'}${comparison.known_demo_training_overlap?.length?`<p class="info-note">${comparison.known_demo_training_overlap.length} selected examples overlap with training prompts in the demo corpus. These are functionality measurements.</p>`:''}${promptManifest(task.prompt_manifest)}${(comparison.warnings||[]).map(warning=>`<p class="info-note">${esc(warning)}</p>`).join('')}</details>`;
    }
    return html;
  }
  return {demoSuite,emptySuite,inputSpec,promptFields,suiteEditor,changeSuite,editSuite,updateAnswer,promptManifest,suiteResult};
};
