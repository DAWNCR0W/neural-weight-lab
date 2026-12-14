/* Structured evaluation inputs preserve authored text and the measured protocol. */
window.NWLEvaluationUI = function ({esc, number}) {
  const t = window.NWLI18n?.translator('evaluation') ?? ((key, values) =>
    key.replace(/\{(\w+)\}/g, (match, name) => values?.[name] ?? match));
  const h = (key, values) => esc(t(key, values));
  const encode = value => JSON.stringify(value, null, 2);
  const count = value => Number.isSafeInteger(value)&&value>=0?value.toLocaleString('en-US'):'—';
  const rawFormat = () => ({mode:'raw',system:'',template_name:null,enable_thinking:null});
  const reviewFilters = [
    ['all', 'All examples'],
    ['changed', 'Changed text'],
    ['regression', 'Regressions'],
    ['improvement', 'Improved matches'],
    ['limit', 'Reached token limit'],
    ['incomplete', 'Missing measurements']
  ];
  const filterByReport = new WeakMap(), filterByReview = new Map();

  window.document.addEventListener('click', event => {
    if (event.defaultPrevented) return;
    const repair = event.target.closest?.('[data-evaluation-repair-suite]');
    if (repair) {
      const editor = repair.closest('.evaluation-editor')?.querySelector('.json-editor');
      if (editor) {
        event.preventDefault();
        editor.open = true;
        editor.querySelector('textarea')?.focus();
      }
      return;
    }
    const load = event.target.closest?.('[data-evaluation-load-suite]');
    if (!load) return;
    const input = load.closest('.json-editor')?.querySelector('input[type="file"]');
    if (input) {
      event.preventDefault();
      input.click();
    }
  });

  function visibleCount(visible, total) {
    return (total===1 ? t("Showing {visible} of {total} example", {visible:count(visible),total:count(total)}) : t("Showing {visible} of {total} examples", {visible:count(visible),total:count(total)}));
  }

  window.document.addEventListener('change', event => {
    const select = event.target;
    if (!select.matches?.('[data-answer-filter]')) return;
    const preference = filterByReview.get(select.dataset.answerFilter);
    if (preference) preference.value = select.value;
    const review = select.closest('.answer-review');
    const examples = [...review.querySelectorAll('[data-answer-filters]')];
    let visible = 0;
    for (const example of examples) {
      example.hidden = !example.dataset.answerFilters.split(' ').includes(select.value);
      if (!example.hidden) visible++;
    }
    review.querySelector('.answer-review-count').textContent = visibleCount(visible, examples.length);
    review.querySelector('.answer-review-empty').hidden = visible>0;
    if (visible && !examples.some(example => !example.hidden && example.open)) {
      examples.find(example => !example.hidden).open = true;
    }
  });
  function parseJSON(text) {
    const value=JSON.parse(text),stack=[];
    // Validate keys before structured edits can collapse an invalid mapping.
    for(const token of text.match(/"(?:\\[\s\S]|[^"\\])*"|[{}\[\],]/g)||[]) {
      const frame=stack.at(-1);
      if(token==='{')stack.push({keys:new Set(),expectKey:true});
      else if(token==='[')stack.push(null);
      else if(token==='}'||token===']')stack.pop();
      else if(token===','&&frame)frame.expectKey=true;
      else if(token.startsWith('"')&&frame?.expectKey) {
        const key=JSON.parse(token);
        if(frame.keys.has(key))throw new Error(t("Duplicate JSON key: {key}. Correct the suite JSON; existing input has been retained.", {key}));
        frame.keys.add(key);frame.expectKey=false;
      }
    }
    return value;
  }
  const parseDocument = text => {
    if (typeof text !== 'string') return text;
    try { return parseJSON(text); }
    catch(error) { if(!(error instanceof SyntaxError))throw error;return text.split(/\r?\n/).filter(line=>line.trim()).map(line=>parseJSON(line)); }
  };
  function datasetRows(dataset) {
    const document = parseDocument(dataset);
    const rows = Array.isArray(document) ? document : Array.isArray(document?.examples) ? document.examples : document && Object.hasOwn(document,'prompt') ? [document] : null;
    if (!rows || rows.some(row=>!row || typeof row!=='object' || Array.isArray(row))) throw new Error(t("Use an example array, JSONL, or a dataset object containing examples."));
    return {document,rows};
  }
  function replaceRows(task, rows) {
    const source = task.dataset, {document} = datasetRows(source);
    const changed = Array.isArray(document) ? rows : Array.isArray(document.examples) ? {...document,examples:rows} : rows.length===1 ? rows[0] : rows;
    task.dataset = typeof source==='string' ? encode(changed) : changed;
  }
  function readSuite(text) {
    const suite = parseJSON(text);
    if (!suite || typeof suite!=='object' || Array.isArray(suite) || !Array.isArray(suite.tasks) || suite.tasks.some(task=>!task || typeof task!=='object' || Array.isArray(task))) throw new Error(t("A suite must be an object containing a tasks array."));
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
  const linkedMode = suite => suite.schema==='nwl-evaluation-suite-v2'||Object.hasOwn(suite,'sampling');
  function caseList(suite) {
    const sampling=suite.sampling;
    if(!sampling||typeof sampling!=='object'||Array.isArray(sampling)||sampling.unit!=='linked_case'||!Array.isArray(sampling.cases))throw new Error(t("Correct the related-input sampling JSON before editing case links. Existing metadata has been retained."));
    const ids=new Set();
    for(const item of sampling.cases) {
      if(!item||typeof item!=='object'||Array.isArray(item)||typeof item.id!=='string'||!item.members||typeof item.members!=='object'||Array.isArray(item.members)||Object.values(item.members).some(value=>typeof value!=='string')||ids.has(item.id))throw new Error(t("Case IDs must be unique and each case needs a task-to-example members object. Correct the suite JSON; existing links have been retained."));
      ids.add(item.id);
    }
    return sampling.cases;
  }
  function linksFor(cases,taskId,exampleId) {
    return cases.filter(item=>Object.hasOwn(item.members,taskId)&&item.members[taskId]===exampleId);
  }
  function stableTask(suite,task) {
    if(typeof task?.id!=='string'||!/^[A-Za-z0-9_.-]{1,64}$/.test(task.id)||suite.tasks.filter(item=>item.id===task.id).length!==1)throw new Error(t("Give each task a unique stable ID before editing its case links."));
  }
  function stableExample(task,row) {
    if(typeof row?.id!=='string'||!row.id.length||datasetRows(task.dataset).rows.filter(item=>item.id===row.id).length!==1)throw new Error(t("Give each example a unique stable ID before editing its case link."));
  }
  function removeMember(cases,item,taskId) {
    delete item.members[taskId];
    if(!Object.keys(item.members).length)cases.splice(cases.indexOf(item),1);
  }
  function assignCase(suite,task,row,value) {
    const cases=caseList(suite);stableTask(suite,task);stableExample(task,row);
    if(row.split!==(task.split??'holdout'))throw new Error(t("Only examples in the selected task split can receive case links."));
    const current=linksFor(cases,task.id,row.id);
    if(current.length>1)throw new Error(t("This example belongs to more than one case. Correct the suite JSON before changing its link."));
    const next=cases.find(item=>item.id===value);
    if(value&&next&&Object.hasOwn(next.members,task.id)&&next.members[task.id]!==row.id)throw new Error(t("Case {id} already links another example in this task. Clear that example's Case ID first.", {id:value}));
    if(current[0]?.id===value)return;
    if(current.length)removeMember(cases,current[0],task.id);
    if(value) {
      if(next)next.members={...next.members,[task.id]:row.id};
      else cases.push({id:value,members:{[task.id]:row.id}});
    }
  }
  function renameTask(suite,task,value) {
    const cases=caseList(suite),previous=task.id;
    if(previous===value)return;
    if(!/^[A-Za-z0-9_.-]{1,64}$/.test(value)||suite.tasks.some(item=>item!==task&&item.id===value))throw new Error(t("A linked task needs a unique stable ID of 1 to 64 letters, digits, dots, underscores or hyphens."));
    const affected=cases.filter(item=>Object.hasOwn(item.members,previous));
    if(affected.length)stableTask(suite,task);
    if(affected.some(item=>Object.hasOwn(item.members,value)))throw new Error(t("The requested task ID already appears in case metadata. Correct that link in the suite JSON first."));
    for(const item of affected) {
      item.members={...item.members,[value]:item.members[previous]};
      delete item.members[previous];
    }
    task.id=value;
  }
  function renameExample(suite,task,row,value) {
    const cases=caseList(suite),previous=row.id;
    if(previous===value)return;
    if(!value.length||value.length>120||datasetRows(task.dataset).rows.some(item=>item!==row&&item.id===value))throw new Error(t("A linked example needs a unique stable ID of 1 to 120 characters."));
    const affected=linksFor(cases,task.id,previous);
    if(affected.length){stableTask(suite,task);stableExample(task,row);}
    if(linksFor(cases,task.id,value).length)throw new Error(t("The requested example ID already appears in case metadata. Correct that link in the suite JSON first."));
    for(const item of affected)item.members={...item.members,[task.id]:value};
    row.id=value;
  }
  function relatedInputs(suite) {
    const linked=linkedMode(suite);
    let cases=[],error='',selected=[];
    if(linked)try{cases=caseList(suite);}catch(failure){error=failure.message;}
    for(const [taskIndex,task] of suite.tasks.entries()) {
      try{for(const [rowIndex,row] of datasetRows(task.dataset).rows.entries())if(row.split===(task.split??'holdout'))selected.push({task,taskIndex,row,rowIndex});}catch{}
    }
    const selectedKeys=new Set(selected.map(({task,row})=>JSON.stringify([task.id,row.id])));
    const obsolete=cases.flatMap(item=>Object.entries(item.members).filter(([taskId,exampleId])=>!selectedKeys.has(JSON.stringify([taskId,exampleId]))).map(([taskId,exampleId])=>item.id+': '+taskId+'/'+exampleId));
    const ambiguous=selected.some(({task,row})=>linksFor(cases,task.id,row.id).length>1);
    const missingIds=selected.some(({row})=>typeof row.id!=='string'||!row.id.length);
    const idNote=missingIds?`<p class="info-note" role="alert">${h("Give every selected example an explicit stable ID before assigning case links. Existing inputs have been retained; IDs are never inferred from row positions.")}</p>`:'';
    return `<details class="settings-details suite-related-inputs" data-disclosure="suite-related-inputs">
      <summary>${linked?h("Related inputs · Linked cases"):h("Related inputs · Independent tasks")}</summary>
      <label>${h("How these inputs are related")}<select data-suite-sampling="mode">
        <option value="independent" ${linked?'':'selected'}>${h("Independent tasks")}</option>
        <option value="linked" ${linked?'selected':''}>${h("Related inputs · paired cases")}</option>
      </select></label>
      ${linked?`<p class="caption suite-case-count">${h("{cases} declared cases · {prompts} selected prompts per condition", {cases:count(cases.length),prompts:count(selected.length)})}</p>
        <p class="caption">${h("Use the same Case ID for one example per task that tests the same question.")}</p>
        ${error?`<p class="info-note" role="alert">${esc(error)}</p>`:''}
        ${obsolete.length?`<p class="info-note" role="alert">${h("Some links refer to missing or unselected inputs. Restore those inputs or correct the suite JSON: {links}. Existing links have been retained.", {links:obsolete.join('; ')})}</p>`:''}
        ${ambiguous?`<p class="info-note" role="alert">${h("An example belongs to more than one case. Correct the suite JSON before changing its link.")}</p>`:''}
        ${idNote}
        <div class="table-wrap evaluation-case-scroll" role="region" tabindex="0" aria-label="${h("Case assignments")}">
          <table class="suite-case-editor">
            <thead><tr><th scope="col">${h("Task")}</th><th scope="col">${h("Stable example ID")}</th><th scope="col">${h("Case ID")}</th></tr></thead>
            <tbody>${selected.map(({task,taskIndex,row,rowIndex})=>{
              const matches=linksFor(cases,task.id,row.id);
              return `<tr>
                <th scope="row">${esc(task.name??task.id??t("Task {n}", {n:taskIndex+1}))}<p class="caption">${esc(String(row.prompt??'').slice(0,80))}</p></th>
                <td><input aria-label="${h("Stable example ID for task {task}, example {example}", {task:taskIndex+1,example:rowIndex+1})}" maxlength="120" data-suite-task="${taskIndex}" data-suite-row="${rowIndex}" data-suite-example="id" value="${esc(row.id??'')}" ${error?'disabled':''} required></td>
                <td><input aria-label="${h("Case ID for task {task}, example {example}", {task:taskIndex+1,example:rowIndex+1})}" maxlength="64" pattern="[A-Za-z0-9_.-]{1,64}" data-suite-task="${taskIndex}" data-suite-row="${rowIndex}" data-suite-case="id" value="${esc(matches.length===1?matches[0].id:'')}" placeholder="${h("Assign a case ID")}" ${error||matches.length>1?'disabled':''} required></td>
              </tr>`;
            }).join('')}</tbody>
          </table>
        </div>
        <details class="evaluation-evidence-note" data-disclosure="suite-case-guidance">
          <summary>${h("How case links work")}</summary>
          <p class="caption">${h("Assign the same Case ID only when inputs belong to the same underlying question or entity. Each case needs one selected example in every task. No links are inferred from text, row order or group labels. Cases are assumed independent for uncertainty; you must verify the grouping.")}</p>
          <p class="caption">${h("Adding an input leaves it unassigned. Removing a linked input explicitly removes its link; remaining incomplete cases must be completed before evaluation. Changing the selected split retains links until you correct them.")}</p>
        </details>
        <button class="small ghost" type="button" data-action="research-suite-use-independent">${h("Remove all case links and use independent tasks")}</button>
      `:`<p class="caption">${h("The default interval resamples questions separately within each task. Choose paired cases when several tasks probe the same underlying questions or entities.")}</p>`}
    </details>`;
  }
  function inputSpec(fields) {
    if (fields.promptMode==='raw') return rawFormat();
    return {mode:fields.promptMode,system:fields.promptSystem,template_name:fields.promptTemplate===''?null:fields.promptTemplate,enable_thinking:fields.promptThinking===''?null:fields.promptThinking==='true'};
  }
  function promptFields(spec, prefix) {
    const format = {...rawFormat(),...(spec||{})}, suite = Number.isInteger(prefix);
    const attribute = key => suite ? `data-suite-task="${prefix}" data-suite-format="${key}"` : `data-research-field="${{mode:'promptMode',system:'promptSystem',template_name:'promptTemplate',enable_thinking:'promptThinking'}[key]}"`;
    const options = (values,current) => values.map(([value,label])=>`<option value="${esc(value)}" ${String(current??'')===value?'selected':''}>${h(label)}</option>`).join('');
    return `<details class="settings-details prompt-format-settings" data-disclosure="prompt-format-${suite?'task-'+prefix:'single'}"><summary>${format.mode==='chat'?h("Prompt format · Native chat template"):h("Prompt format · Raw text")}</summary><label>${h("How to format these evaluation prompts")}<select ${attribute('mode')}>${options([['raw','Raw text · exactly as entered'],['chat','Native chat template']],format.mode)}</select></label>${format.mode==='chat'?`<label>${h("System message · optional")}<textarea rows="2" maxlength="2048" ${attribute('system')}>${esc(format.system)}</textarea></label><label>${h("Template name · optional")}<input maxlength="128" ${attribute('template_name')} value="${esc(format.template_name??'')}" placeholder="${h("Use the tokenizer default")}"></label><label>${h("Thinking option")}<select ${attribute('enable_thinking')}>${options([['','Keep the template default'],['false','Disable thinking explicitly'],['true','Enable thinking explicitly']],format.enable_thinking)}</select></label><p class="caption">${h("Use the local tokenizer's native chat template with one user message. An explicit thinking option requires a template that supports it. The server records the exact rendered inputs and rejects unsupported formatting before scoring.")}</p>`:`<p class="caption">${h("The prompt is evaluated as entered. No chat template or system message is added.")}</p>`}<p class="caption">${h("These settings apply to this evaluation only. Other research tools keep their own input protocol.")}</p></details>`;
  }
  function suiteEditor(text) {
    let suite;
    try { suite = readSuite(text); }
    catch(error) {
      return `<div class="evaluation-editor">
        <div class="callout warning" role="alert"><p>${h("Correct the suite JSON to use the task editor. {error}", {error:error.message})}</p></div>
        ${suiteJson(text, true)}
      </div>`;
    }
    const linked = linkedMode(suite);
    return `<div class="evaluation-editor">
      <label>${h("Suite name")}<input data-suite-field="name" value="${esc(suite.name??'')}" required></label>
      <div class="evaluation-section-heading">
        <div>
          <h3>${h("Tasks to compare")}</h3>
          <p class="caption">${h("Each task contributes equally to the overall score.")}</p>
        </div>
        <button type="button" data-action="research-suite-add-task" ${suite.tasks.length>=8?'disabled':''}>${h("Add task")}</button>
      </div>
      <div class="suite-tasks">${suite.tasks.map((task,index)=>taskEditor(task,index,suite.tasks.length,linked)).join('')}</div>
      <div class="evaluation-suite-options">${relatedInputs(suite)}${suiteJson(text)}</div>
    </div>`;
  }
  function suiteJson(text, repair=false) {
    return `<details class="json-editor" data-disclosure="${repair?'json-suite-repair':'json-suite'}" ${repair?'open':''}>
      <summary>${h("Edit or import suite JSON")}</summary>
      <label>${h("Complete task suite · JSON")}<textarea rows="8" data-research-field="suite">${esc(text)}</textarea></label>
      <div class="inline-actions">
        <button type="button" data-evaluation-load-suite>${h("Load suite file")}</button>
        <input type="file" id="research-suite-file" accept=".json,application/json" hidden>
        <button type="button" data-action="research-download-suite">${h("Download task setup")}</button>
      </div>
    </details>`;
  }
  const splits = [
    ['holdout', 'Holdout (final evaluation)'],
    ['validation', 'Validation (development)'],
    ['edit', 'Edit (goal selection)']
  ];
  function splitOptions(selected) {
    const valid = splits.some(([value]) => value === selected);
    return `${valid ? '' : `<option value="" selected disabled>${h("Choose a split")}</option>`}${splits.map(([value, label]) =>
      `<option value="${value}" ${value === selected ? 'selected' : ''}>${h(label)}</option>`).join('')}`;
  }

  function taskEditor(task,index,total,linked=false) {
    const remove = `<button class="small ghost" type="button" data-action="research-suite-remove-task" data-suite-task="${index}" ${total<=1?'disabled':''} aria-label="${linked?h("Remove task {n} and its case links", {n:index+1}):h("Remove task {n}", {n:index+1})}">${linked?h("Remove task and case links"):h("Remove task")}</button>`;
    let rows;
    try { rows = datasetRows(task.dataset).rows; }
    catch {
      return `<fieldset class="suite-task" data-suite-card="${index}">
        <legend>${h("Task {n}", {n:index+1})}</legend>
        <p class="info-note">${h("This task's dataset cannot be edited as rows. Correct its dataset in the suite JSON; existing data has been retained.")}</p>
        <div class="inline-actions">
          <button type="button" data-evaluation-repair-suite>${h("Edit or import suite JSON")}</button>
          ${remove}
        </div>
      </fieldset>`;
    }
    const split = task.split??'holdout', selected = rows.filter(row=>row.split===split).length;
    const stop = task.stop??[], stopMode = Array.isArray(stop)&&stop.length===0?'eos':Array.isArray(stop)&&stop.length===1&&stop[0]==='\n'?'newline':'custom';
    return `<fieldset class="suite-task" data-suite-card="${index}">
      <legend>${h("Task {n}", {n:index+1})}</legend>
      <div class="suite-task-heading">
        <label>${h("Task name")}<input data-suite-task="${index}" data-suite-field="name" value="${esc(task.name??task.id??'')}" required></label>
        <label>${h("Split to evaluate")}<select data-suite-task="${index}" data-suite-field="split" required>${splitOptions(split)}</select></label>
        ${remove}
      </div>
      <div class="evaluation-section-heading">
        <div>
          <h4>${h("Examples")}</h4>
          <p class="caption suite-task-count">${h("{selected} of {total} examples selected. Only examples in this split will run.", {selected, total:rows.length})}</p>
        </div>
        <button class="small" type="button" data-action="research-suite-add-example" data-suite-task="${index}">${h("Add example to this task")}</button>
      </div>
      ${selected===0?`<p class="info-note">${rows.length?h("Choose a split with examples or assign an example to this split."):h("Add an example to run this task.")}</p>`:''}
      <div class="evaluation-suite-examples">${rows.map((row,rowIndex)=>exampleEditor(row,index,rowIndex,rows.length,linked,split)).join('')}</div>
      <div class="evaluation-suite-options">
        ${promptFields(task.prompt_format,index)}
        <details class="settings-details" data-disclosure="suite-task-settings-${index}">
          <summary>${h("Task settings")}</summary>
          <label>${h("Stable task ID")}<input data-suite-task="${index}" data-suite-field="id" value="${esc(task.id??'')}" required></label>
          <label>${h("Maximum generated tokens")}<input type="number" min="1" max="128" step="1" data-suite-task="${index}" data-suite-field="max_new_tokens" value="${esc(task.max_new_tokens??16)}" required></label>
          <label>${h("Stop generation")}<select data-suite-task="${index}" data-suite-field="stop_mode"><option value="eos" ${stopMode==='eos'?'selected':''}>${h("At the model's end-of-answer token or token limit")}</option><option value="newline" ${stopMode==='newline'?'selected':''}>${h("Also stop at the first line break")}</option>${stopMode==='custom'?`<option value="custom" selected>${h("Custom markers retained from JSON")}</option>`:''}</select></label>
          ${stopMode==='custom'?`<p class="caption">${h("Custom markers")} <code>${esc(JSON.stringify(stop))}</code>. ${h("Change them in the suite JSON.")}</p>`:''}
        </details>
      </div>
    </fieldset>`;
  }
  function exampleEditor(row,task,index,total,linked,split) {
    const references = Array.isArray(row.answers)?row.answers:[row.target??''];
    const selected = row.split === split;
    return `<div class="example-row suite-example" data-evaluation-included="${selected}">
      <div class="example-row-head">
        <div class="evaluation-example-label">
          <span>${esc(row.id??t("Example {n}", {n:index+1}))}</span>
          <span class="evaluation-example-state">${selected?h("Included in this run"):h("Outside the selected split")}</span>
        </div>
        <label>${h("Data split")}<select data-suite-task="${task}" data-suite-row="${index}" data-suite-example="split" required>${splitOptions(row.split)}</select></label>
        <button class="small ghost" type="button" data-action="research-suite-remove-example" data-suite-task="${task}" data-suite-row="${index}" ${total<=1?'disabled':''} aria-label="${linked?h("Remove example {example} from task {task} and its case link", {example:index+1,task:task+1}):h("Remove example {example} from task {task}", {example:index+1,task:task+1})}">${linked?h("Remove example and case link"):h("Remove")}</button>
      </div>
      <div class="evaluation-example-fields">
        <label>${h("Prompt")}<textarea rows="2" data-suite-task="${task}" data-suite-row="${index}" data-suite-example="prompt">${esc(row.prompt??'')}</textarea></label>
        <div class="evaluation-answer-fields">${references.map((answer,answerIndex)=>`<label>${references.length===1?h("Expected answer"):answer===row.target?h("Accepted answer {n} · scored target", {n:answerIndex+1}):h("Accepted answer {n}", {n:answerIndex+1})}<textarea rows="2" data-suite-task="${task}" data-suite-row="${index}" data-suite-example="answer" data-suite-answer="${answerIndex}" ${!Array.isArray(row.answers)||answer===row.target?'required':''}>${esc(answer)}</textarea></label>`).join('')}</div>
      </div>
    </div>`;
  }
  function changeSuite(text,element) {
    const suite = readSuite(text), data = element.dataset;
    if(data.suiteSampling==='mode') {
      if(element.value==='linked') {
        if(Object.hasOwn(suite,'sampling'))caseList(suite);
        else suite.sampling={unit:'linked_case',cases:[]};
        suite.schema='nwl-evaluation-suite-v2';
      } else if(element.value==='independent') {
        if(Object.hasOwn(suite,'sampling')&&caseList(suite).length)throw new Error(t("Case links are still present. Use \"Remove all case links and use independent tasks\" to discard them explicitly."));
        suite.schema='nwl-evaluation-suite-v1';delete suite.sampling;delete suite.sampling_sha256;
      }
    } else if (!Object.hasOwn(data,'suiteTask')) suite[data.suiteField] = element.value;
    else {
      const task = suite.tasks[Number(data.suiteTask)];
      if (!task) throw new Error(t("The selected task is no longer present."));
      if(data.suiteCase) {
        assignCase(suite,task,datasetRows(task.dataset).rows[Number(data.suiteRow)],element.value);
      } else if (data.suiteFormat) {
        const key = data.suiteFormat;
        task.prompt_format = {...rawFormat(),...(task.prompt_format||{})};
        task.prompt_format[key] = key==='enable_thinking' ? (element.value===''?null:element.value==='true') : key==='template_name'&&element.value==='' ? null : element.value;
        if (key==='mode'&&element.value==='raw') Object.assign(task.prompt_format,rawFormat());
      } else if (data.suiteExample) {
        const rows = datasetRows(task.dataset).rows, row = rows[Number(data.suiteRow)];
        if (data.suiteExample==='answer') updateAnswer(row,Number(data.suiteAnswer),element.value);
        else if(data.suiteExample==='id'&&linkedMode(suite))renameExample(suite,task,row,element.value);
        else row[data.suiteExample] = element.value;
        replaceRows(task,rows);
      } else if (data.suiteField==='stop_mode') {
        if (element.value==='eos') task.stop=[];
        else if (element.value==='newline') task.stop=['\n'];
      } else if(data.suiteField==='id'&&linkedMode(suite))renameTask(suite,task,element.value);
      else task[data.suiteField] = data.suiteField==='max_new_tokens'?Number(element.value):element.value;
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
    if(action==='research-suite-use-independent') {
      suite.schema='nwl-evaluation-suite-v1';delete suite.sampling;delete suite.sampling_sha256;
    } else if (action==='research-suite-add-task') {
      if (suite.tasks.length>=8) throw new Error(t("A suite supports at most eight tasks."));
      let id=suite.tasks.length+1;while(suite.tasks.some(task=>task.id==='task-'+id))id++;
      suite.tasks.push(newTask('task-'+id));
    } else if (action==='research-suite-remove-task') {
      if(suite.tasks.length<=1)throw new Error(t("Keep at least one task in the suite."));
      if(linkedMode(suite)) {
        const task=suite.tasks[index],cases=caseList(suite);stableTask(suite,task);
        for(const item of [...cases])if(Object.hasOwn(item.members,task.id))removeMember(cases,item,task.id);
      }
      suite.tasks.splice(index,1);
    } else {
      const task=suite.tasks[index],rows=datasetRows(task.dataset).rows;
      if(action==='research-suite-add-example') {
        let id=rows.length+1;while(rows.some(row=>row.id==='example-'+id))id++;
        rows.push({id:'example-'+id,prompt:'',target:'',split:task.split??'holdout'});
      } else if(action==='research-suite-remove-example') {
        if(rows.length<=1)throw new Error(t("Keep at least one example in each task."));
        if(linkedMode(suite)) {
          const row=rows[Number(data.suiteRow)],cases=caseList(suite);stableTask(suite,task);stableExample(task,row);
          for(const item of linksFor(cases,task.id,row.id))removeMember(cases,item,task.id);
        }
        rows.splice(Number(data.suiteRow),1);
      }
      replaceRows(task,rows);
    }
    return encode(suite);
  }
  function promptManifest(manifest) {
    if(!manifest)return '';
    const spec=manifest.prompt_format||manifest.format||manifest.protocol||{},mode=spec.mode||manifest.mode;
    return `<details class="prompt-evidence"><summary>${h("Measured prompt format")}${mode?' · '+h(mode):''}</summary><p class="caption">${h("Formatting was fixed before scoring. Exact template, rendered-input and token identities are retained in the full measurements.")}</p><pre>${esc(encode(manifest))}</pre></details>`;
  }
  const stopReason = row => ['eos','stop_sequence','length'].includes(row?.stop_reason)?row.stop_reason:'unknown';
  const stopLabel = row => ({eos:t("EOS"),stop_sequence:t("Declared stop"),length:t("Token limit"),unknown:t("Unknown")})[stopReason(row)];
  function recordedGeneration(condition) {
    if(condition?.generation_diagnostics)return condition.generation_diagnostics;
    if(!Array.isArray(condition?.examples))return null;
    const stop_reasons={eos:0,stop_sequence:0,length:0,unknown:0};
    const matching_answers={exact_match:{observed_stop:0,length_limit:0,unknown:0},normalized_exact_match:{observed_stop:0,length_limit:0,unknown:0}};
    for(const row of condition.examples) {
      const reason=stopReason(row),category=['eos','stop_sequence'].includes(reason)?'observed_stop':reason==='length'?'length_limit':'unknown';
      stop_reasons[reason]++;
      for(const metric of Object.keys(matching_answers))if(row.metrics?.[metric]===1)matching_answers[metric][category]++;
    }
    return {examples:condition.examples.length,stop_reasons,matching_answers,observed_stop_count:stop_reasons.eos+stop_reasons.stop_sequence,length_limit_count:stop_reasons.length,unknown_stop_count:stop_reasons.unknown};
  }
  function generationSummary(comparison, paired=null, key='generation-diagnostics') {
    const changes=paired||comparison?.difference?.generation_diagnostics;
    const before=changes?.baseline||recordedGeneration(comparison?.baseline),after=changes?.current||recordedGeneration(comparison?.current);
    if(!before&&!after)return `<p class="caption generation-unavailable">${h("Generation termination details were not retained in this record.")}</p>`;
    const rows=[
      ['EOS observed',item=>item?.stop_reasons?.eos],
      ['Declared stop observed',item=>item?.stop_reasons?.stop_sequence],
      ['Token limit reached',item=>item?.length_limit_count],
      ['Termination unknown',item=>item?.unknown_stop_count],
      ['Matching answer with observed stop',item=>item?.matching_answers?.normalized_exact_match?.observed_stop],
      ['Matching answer at token limit',item=>item?.matching_answers?.normalized_exact_match?.length_limit]
    ];
    const limits = Number.isSafeInteger(before?.length_limit_count) || Number.isSafeInteger(after?.length_limit_count);
    const regressions = changes?.target_score_up_match_down;
    return `<details class="generation-diagnostics evaluation-evidence-note" data-disclosure="${esc(key)}">
      <summary>
        <span>${h("How generation ended")}</span>
        ${limits?`<span class="evaluation-summary-meta">${h("At token limit · original {before} / current {after}", {before:count(before?.length_limit_count),after:count(after?.length_limit_count)})}</span>`:''}
      </summary>
      <div class="table-wrap">
        <table>
          <thead><tr><th scope="col">${h("Answer observations")}</th><th scope="col">${h("Original")}</th><th scope="col">${h("Current")}</th></tr></thead>
          <tbody>${rows.map(([label,value])=>`<tr><td>${h(label)}</td><td class="numeric">${count(value(before))}</td><td class="numeric">${count(value(after))}</td></tr>`).join('')}</tbody>
        </table>
      </div>
      ${changes?`<dl class="evaluation-generation-transitions">
        <div><dt>${h("Observed stop → token limit:")}</dt><dd>${count(changes.observed_stop_to_length_limit)}</dd></div>
        <div><dt>${h("Token limit → observed stop:")}</dt><dd>${count(changes.length_limit_to_observed_stop)}</dd></div>
        <div><dt>${h("Changed returned strings:")}</dt><dd>${count(changes.changed_returned_strings)}</dd></div>
      </dl>`:''}
      ${regressions?`<p class="info-note">${h(regressions===1?"{n} answer regression has a higher target likelihood. Likelihood gains do not imply answer gains.":"{n} answer regressions have a higher target likelihood. Likelihood gains do not imply answer gains.", {n:count(regressions)})}</p>`:''}
      <p class="caption">${h("These are counts of returned answers. Match uses the existing normalized exact-match rule. An EOS or declared stop does not prove a complete or correct answer. At a token limit, further output is unobserved; even a matching string may have continued. Unknown legacy termination remains unknown.")}</p>
      ${changes?.counting?`<p class="caption">${h(changes.counting)}</p>`:''}
    </details>`;
  }
  function preservedOutput(value) {
    // A child element preserves an initial line break. Encode carriage returns
    // so HTML input preprocessing preserves them in the DOM text as well.
    return `<pre class="answer-output"><span>${esc(value).replaceAll('\r','&#13;')}</span></pre>`;
  }

  function answerCondition(row, label) {
    if (!row) return `<section class="answer-condition"><h4>${label}</h4><p class="caption">${h("Not measured")}</p></section>`;
    const reason = stopReason(row), metrics = row.metrics || {};
    const output = typeof row.completion === 'string' ? preservedOutput(row.completion) : `<p class="caption">${h("Returned string not retained")}</p>`;
    const marker = reason === 'stop_sequence' && typeof row.matched_stop === 'string'
      ? `<p class="caption">${h("Removed stop marker")} <code>${esc(JSON.stringify(row.matched_stop))}</code></p>` : '';
    return `<section class="answer-condition">
      <h4>${label}</h4>
      ${output}${row.completion === '' ? `<p class="caption">${h("Empty returned string")}</p>` : ''}
      <p><span class="answer-stop badge ${reason === 'length' ? 'warning' : 'neutral'}">${esc(stopLabel(row))}</span>
        <span class="answer-token-count">${h("{n} generated tokens", {n:count(row.generated_tokens)})}</span></p>
      ${marker}
      <p class="caption">${h("Normalized match {normal} · Exact match {exact}", {normal:number(metrics.normalized_exact_match),exact:number(metrics.exact_match)})}</p>
      <p class="caption">${h("Mean target log probability {value}", {value:number(metrics.mean_target_logprob)})}</p>
    </section>`;
  }

  function classifyPair(original, current) {
    const filters = ['all'];
    const before = original?.metrics?.normalized_exact_match, after = current?.metrics?.normalized_exact_match;
    const hasScores = Number.isFinite(before) && Number.isFinite(after);
    const hasText = typeof original?.completion === 'string' && typeof current?.completion === 'string';
    if (hasText && original.completion !== current.completion) filters.push('changed');
    if (stopReason(original) === 'length' || stopReason(current) === 'length') filters.push('limit');
    if (!hasScores || !hasText) filters.push('incomplete');
    if (hasScores && after < before) filters.push('regression');
    if (hasScores && after > before) filters.push('improvement');
    return {
      filters,
      match: filters.includes('regression') ? t("Regression")
        : filters.includes('improvement') ? t("Improved match")
        : hasScores ? t("Same match score") : t("Partial measurement"),
      text: hasText ? (filters.includes('changed') ? t("Text changed") : t("Same text")) : t("Text unavailable")
    };
  }

  function exampleSummary(row, id, match, text, filters, endings='') {
    const tone = filters.includes('regression') ? 'regression'
      : filters.includes('improvement') ? 'improved' : 'neutral';
    const prompt = typeof row.prompt === 'string' && row.prompt.trim()
      ? `<span class="evaluation-prompt-preview">${esc(row.prompt)}</span>` : '';
    return `<summary>
      <span class="evaluation-example-summary">
        <span class="evaluation-example-summary-title"><span class="evaluation-record-id">${esc(id)}</span>${prompt}</span>
        <span class="evaluation-example-summary-status"><span class="answer-review-status" data-evaluation-outcome="${tone}">${esc(match)}</span> · ${esc(text)}${endings?' · '+esc(endings):''}</span>
      </span>
    </summary>`;
  }

  function reviewExample({id, old, next, match, text, filters}, key, selected, show) {
    const row = old || next;
    const prompt = typeof row.prompt === 'string' ? preservedOutput(row.prompt) : `<p class="caption">${h("Prompt not retained")}</p>`;
    const currentPrompt = old && next && old.prompt !== next.prompt
      ? `<h4>${h("Current measured prompt")}</h4>${typeof next.prompt === 'string' ? preservedOutput(next.prompt) : `<p class="caption">${h("Prompt not retained")}</p>`}` : '';
    const references = Array.isArray(row.answers) ? preservedOutput(encode(row.answers)) : `<p class="caption">${h("Accepted answers not retained")}</p>`;
    const target = typeof row.target === 'string' ? `<p class="caption">${h("Target used for likelihood")} <code>${esc(JSON.stringify(row.target))}</code></p>` : '';
    const quoted = filters.includes('changed') ? `<details class="answer-inputs" data-disclosure="${esc(key+'-quoted-'+id)}">
      <summary>${h("Compare exact text with line breaks escaped")}</summary>
      ${preservedOutput(encode({original:old.completion,current:next.completion}))}
    </details>` : '';
    const endings = (old?stopLabel(old):t("Not measured"))+' → '+(next?stopLabel(next):t("Not measured"));
    return `<details class="answer-example" data-answer-id="${esc(id)}" data-answer-filters="${filters.join(' ')}" data-disclosure="${esc(key+'-example-'+id)}" ${filters.includes(selected) ? '' : 'hidden'} ${show?'open':''}>
      ${exampleSummary(row,id,match,text,filters,endings)}
      <div class="answer-pair">${answerCondition(old,h("Original weights"))}${answerCondition(next,h("Current weights at measurement"))}</div>
      <details class="answer-inputs" data-disclosure="${esc(key+'-inputs-'+id)}">
        <summary>${h("Measured prompt and accepted answers")}</summary>
        <h4>${h("Measured prompt")}</h4>${prompt}${currentPrompt}
        <h4>${h("Accepted answers in JSON")}</h4>${references}${target}
      </details>
      ${quoted}
    </details>`;
  }

  function pairedReview(comparison, key, {classify, renderExample, labels, changedLabel, description}) {
    const original = new Map((comparison?.baseline?.examples || []).map(row => [row.id, row]));
    const current = new Map((comparison?.current?.examples || []).map(row => [row.id, row]));
    const ids = [...new Set([...original.keys(), ...current.keys()])];
    if (!ids.length) return `<p class="caption answer-review-unavailable">${h("This record has no individual comparison results.")}</p>`;
    const pairs = ids.map(id => {
      const old = original.get(id), next = current.get(id);
      return {id, old, next, ...classify(old, next)};
    });
    const counts = new Map(labels.map(([filter]) => [filter, pairs.filter(pair => pair.filters.includes(filter)).length]));
    const preference = filterByReport.get(comparison) || {value:'all'};
    filterByReport.set(comparison, preference);
    filterByReview.set(key, preference);
    const selected = preference.value;
    const options = labels.map(([filter, label]) =>
      `<option value="${filter}" ${filter === selected ? 'selected' : ''}>${h(label)} (${count(counts.get(filter))})</option>`).join('');
    const visible = counts.get(selected), regressions = counts.get('regression'), changed = counts.get('changed');
    const visiblePairs = pairs.filter(pair => pair.filters.includes(selected));
    const first = visiblePairs.find(pair => pair.filters.includes('regression'))
      ?? visiblePairs.find(pair => pair.filters.includes('changed')) ?? visiblePairs[0];
    return `<details class="answer-review" data-disclosure="${esc(key)}" open>
      <summary>
        <span>${h(ids.length===1?"Review {n} example":"Review {n} examples", {n:count(ids.length)})}</span>
        <span class="evaluation-summary-meta">${h(regressions===1?"{n} regression":"{n} regressions", {n:count(regressions)})} · ${h(changedLabel==="text" ? (changed===1?"{n} text change":"{n} text changes") : (changed===1?"{n} choice change":"{n} choice changes"), {n:count(changed)})}</span>
      </summary>
      <div class="answer-review-controls">
        <label>${h("Filter examples")}<select data-answer-filter="${esc(key)}" aria-label="${h("Filter measured examples")}">${options}</select></label>
        <p class="caption answer-review-count" role="status">${visibleCount(visible, ids.length)}</p>
      </div>
      <p class="caption evaluation-review-help">${esc(description)}</p>
      <p class="caption answer-review-empty" ${visible ? 'hidden' : ''}>${h("No examples match this filter. Choose another filter to see more.")}</p>
      ${pairs.map(pair => renderExample(pair, key, selected, pair===first)).join('')}
    </details>`;
  }
  function answerReview(comparison, key = 'single-answer-review') {
    return pairedReview(comparison, key, {
      classify:classifyPair, renderExample:reviewExample, labels:reviewFilters, changedLabel:'text',
      description:t("Regressions lost a normalized match. Text changes include spacing and line breaks. Scores and missing measurements are shown separately.")
    });
  }

  function choicePrediction(row) {
    const index = row?.prediction;
    return Number.isSafeInteger(index) && typeof row?.choices?.[index] === 'string' ? index : null;
  }

  function classifyChoice(old, next) {
    const filters = ['all'];
    const before = old?.metrics?.accuracy, after = next?.metrics?.accuracy;
    const hasScores = Number.isFinite(before) && Number.isFinite(after);
    const previousChoice = choicePrediction(old), currentChoice = choicePrediction(next);
    const hasPredictions = previousChoice !== null && currentChoice !== null;
    if (hasPredictions && previousChoice !== currentChoice) filters.push('changed');
    if (!hasPredictions || !hasScores) filters.push('incomplete');
    if (hasScores && after < before) filters.push('regression');
    if (hasScores && after > before) filters.push('improvement');
    const match = filters.includes('regression') ? t("Regression")
      : filters.includes('improvement') ? t("Improved match")
      : hasScores ? t("Same accuracy") : t("Partial measurement");
    const text = hasPredictions ? (filters.includes('changed') ? t("Choice changed") : t("Same choice")) : t("Choice unavailable");
    return {filters, match, text};
  }

  function choiceCondition(row, title) {
    const index = choicePrediction(row), accuracy = row?.metrics?.accuracy;
    const status = accuracy === 1 ? t("Correct") : accuracy === 0 ? t("Incorrect") : t("Accuracy unavailable");
    const selected = index === null ? `<p class="caption">${h("Choice not recorded")}</p>`
      : `<p>${h("Choice {n} · {status}", {n:count(index+1),status})}</p>${preservedOutput(row.choices[index])}`;
    return `<section class="answer-condition"><h4>${title}</h4>${selected}${row?.tie ? `<p class="caption">${h("Score tie. The first tied choice was selected.")}</p>` : ''}</section>`;
  }

  function choiceReview(comparison) {
    const normalizations = {sum:t("Summed log likelihood"),char:t("Log likelihood per character"),token:t("Log likelihood per token")};
    const normalization = comparison?.protocol?.primary_normalization;
    const primary = Object.hasOwn(normalizations, normalization) ? normalizations[normalization] : null;
    const labels = reviewFilters.filter(([filter]) => filter !== 'limit').map(([filter, label]) =>
      [filter, filter === 'changed' ? 'Changed choice' : label]);
    return pairedReview(comparison, 'multiple-choice-review', {
      classify:classifyChoice, labels, changedLabel:'choice',
      description:primary
        ? t("Primary score uses {score}. Regressions changed from correct to incorrect under this score.", {score:primary.toLowerCase()})
        : t("Regressions changed from correct to incorrect under the recorded primary score."),
      renderExample({id, old, next, match, text, filters}, key, selected, show) {
        const row = old || next;
        const prompt = typeof row.prompt === 'string' ? preservedOutput(row.prompt) : `<p class="caption">${h("Prompt not retained")}</p>`;
        const correct = row.choices?.[row.answer];
        const sameChoices = Array.isArray(row.choices) && (!old || !next || (
          row.choices.length === next.choices?.length && row.choices.every((choice, index) => choice === next.choices[index])
        ));
        const scores = primary && sameChoices ? `<details class="answer-inputs" data-disclosure="${esc(key+'-inputs-'+id)}">
          <summary>${h("Scores for all choices")}</summary>
          <div class="table-wrap"><table>
            <caption>${esc(primary)}</caption>
            <thead><tr><th scope="col">${h("Choice")}</th><th scope="col">${h("Original")}</th><th scope="col">${h("Current")}</th></tr></thead>
            <tbody>${row.choices.map((choice, index) => `<tr><td>${count(index+1)}${index === row.answer ? ' '+h("(correct)") : ''}${preservedOutput(choice)}</td>
              <td class="numeric">${number(old?.scores?.[normalization]?.[index])}</td>
              <td class="numeric">${number(next?.scores?.[normalization]?.[index])}</td></tr>`).join('')}</tbody>
          </table></div>
        </details>` : '';
        return `<details class="answer-example" data-answer-id="${esc(id)}" data-answer-filters="${filters.join(' ')}" data-disclosure="${esc(key+'-example-'+id)}" ${filters.includes(selected) ? '' : 'hidden'} ${show?'open':''}>
          ${exampleSummary(row,id,match,text,filters)}
          <div class="answer-pair">${choiceCondition(old,h("Original weights"))}${choiceCondition(next,h("Current weights at measurement"))}</div>
          <details class="answer-inputs" data-disclosure="${esc(key+'-question-'+id)}">
            <summary>${h("Prompt and correct choice")}</summary>
            <h4>${h("Prompt")}</h4>${prompt}
            <h4>${typeof correct === 'string' ? h("Correct choice {n}", {n:count(row.answer+1)}) : h("Correct choice")}</h4>
            ${typeof correct === 'string' ? preservedOutput(correct) : `<p class="caption">${h("Correct choice not retained")}</p>`}
          </details>
          ${scores}
        </details>`;
      }
    });
  }
  function caseResults(aggregate) {
    const outcomes=aggregate.case_outcomes||{},cases=aggregate.case_results||[];
    return `<details class="task-result-details linked-case-results" data-disclosure="linked-case-results"><summary>${h("Linked case outcomes · {n} cases", {n:count(aggregate.case_count)})}</summary><div class="table-wrap"><table><thead><tr><th>${h("Original: all correct")}</th><th>${h("Current: all correct")}</th><th>${h("Cases with a regression")}</th><th>${h("Cases with an answer change")}</th></tr></thead><tbody><tr><td>${count(outcomes.baseline_all_correct_cases)}</td><td>${count(outcomes.current_all_correct_cases)}</td><td>${count(outcomes.cases_with_any_regression)}</td><td>${count(outcomes.cases_with_normalized_completion_changes)}</td></tr></tbody></table></div><p class="caption">${h("A case is all correct only when every tested task member is correct. Answer changes compare the original and current answer for the same member, using Unicode, case and whitespace normalization while retaining punctuation. Correctness consistency includes cases where every answer is wrong; it does not establish correctness or semantic equivalence.")}</p><div class="table-wrap"><table class="linked-case-table"><thead><tr><th>${h("Case")}</th><th>${h("Original mean")}</th><th>${h("Current mean")}</th><th>${h("Change")}</th><th>${h("Any regression")}</th><th>${h("Answer changes")}</th></tr></thead><tbody>${cases.map(item=>`<tr><td>${esc(item.id)}</td><td>${number(item.baseline)}</td><td>${number(item.current)}</td><td>${number(item.mean_delta)}</td><td>${item.any_regression?t("Yes"):t("No")}</td><td>${count(item.normalized_completion_changes)}</td></tr>`).join('')}</tbody></table></div></details>`;
  }
  function suiteAggregate(aggregate) {
    const interval=aggregate.primary_confidence_interval?.interval;
    const linked=aggregate.sampling_unit==='linked_case';
    const warnings=aggregate.primary_confidence_interval?.warnings||[];
    return `<section class="evaluation-aggregate">
      <h3>${h("Equal-task mean · normalized exact match")}</h3>
      ${linked?`<p class="caption linked-case-count">${h("{cases} declared cases · {answers} answer pairs", {cases:count(aggregate.case_count),answers:count(aggregate.answer_observations)})}</p>`:''}
      <div class="table-wrap">
        <table class="suite-aggregate">
          <thead><tr><th scope="col">${h("Original")}</th><th scope="col">${h("Current")}</th><th scope="col">${h("Change")}</th><th scope="col">${linked?h("Paired case interval"):h("Paired interval")}</th></tr></thead>
          <tbody><tr>
            <td class="numeric">${number(aggregate.baseline)}</td>
            <td class="numeric">${number(aggregate.current)}</td>
            <td class="numeric">${number(aggregate.mean_delta)}</td>
            <td>${interval?`[${number(interval[0])}, ${number(interval[1])}]`:h("Not estimated")}</td>
          </tr></tbody>
        </table>
      </div>
      <details class="evaluation-evidence-note" data-disclosure="suite-score-method">
        <summary>${h("How the score and interval are calculated")}</summary>
        <p class="caption">${linked?h("Each fixed task has equal weight. The interval resamples declared cases jointly across tasks, carrying their related answers together. Cases are assumed independent and the tested phrasings remain fixed."):h("Each task has equal weight, regardless of its number of examples. The interval resamples questions within the fixed tasks.")} ${h("This is not an estimate across all tasks, models or abilities.")}</p>
      </details>
      ${warnings.map(warning=>`<p class="info-note">${h(warning)}</p>`).join('')}
    </section>`;
  }

  function suiteTaskTable(tasks) {
    return `<section class="evaluation-task-scores">
      <h3>${h("Scores by task")}</h3>
      <div class="table-wrap evaluation-results-scroll" role="region" tabindex="0" aria-label="${h("Scores by task")}">
        <table class="suite-task-results">
          <thead><tr>
            <th scope="col">${h("Task")}</th><th scope="col">${h("Match (original → current)")}</th>
            <th scope="col">${h("Change")}</th><th scope="col">${h("Regressions")}</th>
          </tr></thead>
          <tbody>${tasks.map(task=>{
            const report=task.comparison||{};
            const before=report.baseline?.aggregate,after=report.current?.aggregate,difference=report.difference?.aggregate;
            return `<tr>
              <th scope="row"><span>${esc(task.name||task.id)}</span>
                <span class="caption evaluation-task-meta">${h(task.status)}${Number.isSafeInteger(task.selected_examples)?
                  ' · '+h(task.selected_examples===1?"{n} example":"{n} examples", {n:count(task.selected_examples)}):''}</span>
              </th>
              <td class="numeric evaluation-task-score">${number(before?.normalized_exact_match)} → ${number(after?.normalized_exact_match)}</td>
              <td class="numeric">${number(difference?.normalized_exact_match)}</td>
              <td class="numeric">${count(difference?.regressed_examples?.normalized_exact_match)}</td>
            </tr>`;
          }).join('')}</tbody>
        </table>
      </div>
      <p class="caption">${h("Match scores range from 0 to 1. Log-probability changes remain separate in each task's full report. Evaluation never chooses or applies a winning edit.")}</p>
    </section>`;
  }

  function suiteResult(result) {
    const tasks=result.tasks||[],complete=result.status==='completed'&&tasks.every(task=>task.status==='completed'),aggregate=complete?result.aggregate:null;
    const firstWithAnswers=tasks.findIndex(task=>task.comparison?.baseline?.examples?.length||task.comparison?.current?.examples?.length);
    return `<div class="evaluation-suite-result">
      <div class="callout ${complete?'neutral':'warning'} suite-status">
        <p>${complete?h("All fixed tasks completed."):h("This suite is incomplete. Completed measurements are retained, and no overall score is reported.")}</p>
        ${!aggregate?`<p class="caption suite-incomplete">${h("Overall result unavailable. Do not average the completed tasks as if the entire suite had finished.")}</p>`:''}
      </div>
      ${aggregate?suiteAggregate(aggregate):''}
      ${tasks.length?suiteTaskTable(tasks):''}
      ${tasks.map((task,index)=>{
        const comparison=task.comparison||{};
        return `<details class="task-result-details" data-disclosure="suite-result-${index}" ${index===firstWithAnswers?'open':''}>
          <summary>${h("{task} · measured answers", {task:task.name||task.id})}</summary>
          ${answerReview(comparison,'suite-answers-'+index)}${generationSummary(comparison,null,'suite-generation-'+index)}
          ${comparison.known_demo_training_overlap?.length?`<p class="info-note">${h("{n} selected examples overlap with training prompts in the demo corpus. These are functionality measurements.", {n:comparison.known_demo_training_overlap.length})}</p>`:''}
          ${promptManifest(task.prompt_manifest)}
          ${(comparison.warnings||[]).map(warning=>`<p class="info-note">${h(warning)}</p>`).join('')}
        </details>`;
      }).join('')}
      ${aggregate?.sampling_unit==='linked_case'?caseResults(aggregate):''}
      ${aggregate&&result.generation_diagnostics?generationSummary(null,result.generation_diagnostics,'suite-generation-all'):''}
    </div>`;
  }
  return {demoSuite,emptySuite,inputSpec,promptFields,suiteEditor,changeSuite,editSuite,updateAnswer,promptManifest,suiteResult,generationSummary,answerReview,choiceReview};
};
