/* Research protocols use real asynchronous jobs; the original editor stays usable. */
window.NWLResearch = function ({api, openInfluence, openAtlas, state, esc, number, toast, render, refreshAfterEdit, refreshState, prepareTensor, runAction, tensorChoices, tensorSearchControl, tensorChoiceSummary}) {
  const encode = value => JSON.stringify(value, null, 2);
  const evaluationUI = window.NWLEvaluationUI({esc,number});
  const sample = (prompt, target, group = 'sample') => ({prompt, target, group});
  const labels = {runtime_check:'Execution check',benchmark:'Generation evaluation',evaluation_suite:'Task suite evaluation',multiple_choice:'Multiple-choice evaluation',campaign:'Cumulative editing',replication:'Replication study',guarded_optimize:'Validated editing',activation_patch:'Activation patching',profile:'Contrastive profile',sae_train:'Sparse features · SAE',sae_import:'External SAE',semantic_validate:'Semantic hypotheses',framework_alignment:'Framework alignment',directional:'Directional sensitivity',certificate:'Linear circuit bounds'};
  const s = {kind:'benchmark',compareKind:'benchmark',mode:'research',error:'',refreshPending:false,artifactsPending:false,submittedSignatures:{},submittedDrafts:{},reviewedJobs:{},savedInputs:{},jobs:[],results:{},openedResults:{},modules:[],artifacts:[],resource:null,validation:null,pending:false,timer:null,pollFailures:0,showAllJobs:false,seen:new Set(),cancelling:new Set(),
    fields:{dataset:[{id:'edit-1',...sample('hello',' world'),split:'edit'},{id:'validation-1',...sample('good',' morning'),split:'validation'},
      {id:'holdout-1',...sample('the sky is',' blue'),split:'holdout'},{id:'holdout-2',...sample('welcome',' friend'),split:'holdout'}].map(row=>JSON.stringify(row)).join('\n'),
      split:'holdout',maxTokens:'16',bootstrap:'1000',suite:encode(evaluationUI.demoSuite()),promptMode:'raw',promptSystem:'',promptTemplate:'',promptThinking:'',stopMode:'newline',module:'mlp',clean:'hello',corrupt:'jello',target:' world',features:'',
      choiceDataset:encode(window.NWLExamples.multipleChoice),choiceNormalization:'sum',campaignPlan:encode(window.NWLExamples.campaign),
      replicationPlan:encode(window.NWLExamples.replication),semanticExamples:encode(window.NWLExamples.semantic),
      hypothesis:'A declared greeting hypothesis',semanticThreshold:'',semanticInjection:'',maxDelta:'64',permutations:'1000',
      alignmentExamples:encode([{prompt:'The capital of France is',target:' Paris'},{prompt:'The sky is',target:' blue'}]),alignmentProfiles:'both',
      saeSource:'external-sae',saeSourceURL:'',saeRevision:'',saeLicense:'',
      targets:encode([sample('hello',' world','target')]),preserve:encode([sample('good',' morning','preserve')]),holdout:encode([sample('the sky is',' blue','holdout')]),
      step:'0.01',probe:'0.005',maxParameters:'256',preserveDrop:'0.001',holdoutDrop:'0.001',
      profile:encode([{...sample('hello',' world'),label:1,split:'discovery'},{...sample('1 + 1 =',' 2'),label:0,split:'discovery'},
        {...sample('good',' morning'),label:1,split:'holdout'},{...sample('2 + 2 =',' 4'),label:0,split:'holdout'}]),
      saeTrain:encode([sample('hello',' world'),sample('good',' morning'),sample('1 + 1 =',' 2'),sample('2 + 2 =',' 4')]),
      saeHoldout:encode([sample('the sky is',' blue'),sample('welcome',' friend')]),saeFeatures:'32',saeSteps:'100',artifact:'',feature:'0',featureScale:'0',coordinates:'',certificateCoordinates:'[[0,0],[0,1]]',epsilon:'0.01'}};
  const initialFields={...s.fields};
  const emptyFields={suite:encode(evaluationUI.emptySuite()),targets:encode([sample('','','target')]),preserve:encode([sample('','','preserve')]),holdout:encode([sample('','','holdout')]),dataset:encode([{id:'holdout-1',prompt:'',target:'',split:'holdout'}]),choiceDataset:encode([{id:'question-1',prompt:'',choices:['',''],answer:null,split:'holdout'}])};
  function parseDocument(text){try{return JSON.parse(text);}catch{return text.split(/\r?\n/).filter(line=>line.trim()).map(line=>JSON.parse(line));}}
  function readRows(key){const document=parseDocument(s.fields[key]),rows=Array.isArray(document)?document:document?.examples;if(!Array.isArray(rows))throw new Error('Expected a dataset array or an object containing examples.');return {document,rows};}
  function writeRows(key,rows){const document=readRows(key).document;s.fields[key]=encode(Array.isArray(document)?rows:{...document,examples:rows});}
  function sameExamples(left,right){try{return JSON.stringify(parseDocument(left))===JSON.stringify(parseDocument(right));}catch{return left===right;}}
  function configureModel(){const demo=Boolean(state.server?.runtime?.demo);for(const [key,empty] of Object.entries(emptyFields)){if(!demo&&sameExamples(s.fields[key],initialFields[key]))s.fields[key]=empty;else if(demo&&sameExamples(s.fields[key],empty))s.fields[key]=initialFields[key];}if(!demo){for(const key of ['clean','corrupt','target'])if(s.fields[key]===initialFields[key])s.fields[key]='';}}
  const field = (name,label,{rows,type='text',value,min,max,step}={}) => `<label>${label}${rows?`<textarea data-research-field="${name}" rows="${rows}">${esc(value??s.fields[name])}</textarea>`:`<input data-research-field="${name}" type="${type}" value="${esc(value??s.fields[name])}" ${min!==undefined?`min="${min}"`:''} ${max!==undefined?`max="${max}"`:''} ${step?`step="${step}"`:''}>`}</label>`;
  const jsonField = (name,label) => field(name,label,{rows:7});
  const numeric = (name,label,min=0,max=10000,step='any') => field(name,label,{type:'number',min,max,step});
  const parsed = name => {try{return JSON.parse(s.fields[name]);}catch{throw new Error(`${name}: Enter valid JSON.`);}};
  const arrayNumbers = value => value.trim()?value.split(',').map(x=>{const n=Number(x.trim());if(!Number.isInteger(n)||n<0)throw new Error('Feature index must be a nonnegative integer.');return n;}):null;
  const moduleField = () => `<label>Module to intervene on<select data-research-field="module">${s.modules.map(m=>`<option value="${esc(m.name)}" ${m.name===s.fields.module?'selected':''}>${esc(m.name)} · ${esc(m.type)}</option>`).join('')}</select></label>`;
  const artifactField = () => `<label>Saved SAE artifact<select data-research-field="artifact"><option value="" ${s.fields.artifact?'':'selected'}>Select an artifact</option>${s.artifacts.map(a=>`<option value="${esc(a.id)}" ${s.fields.artifact===a.id?'selected':''}>${esc(a.id.slice(0,12))} · ${esc(a.manifest.module||'')}</option>`).join('')}</select></label>`;
  function selection() {
    const limit=report()?.resources?.limits?.gradient_tensor_elements;
    const guided=s.kind==='guarded_optimize';
    const options=tensorChoices().items.map(tensor=>{
      const eligibility=window.NWLWorkflow.gradientEligibility(tensor,limit);
      const blocked=guided&&!eligibility.eligible;
      return `<option value="${esc(tensor.name)}" ${tensor.name===state.tensor?'selected':''} ${blocked?'disabled':''}>${esc(tensor.name)} · ${Number(tensor.count||0).toLocaleString('en-US')} values${blocked?' · '+esc(eligibility.reason):''}</option>`;
    }).join('');
    const context=guided
      ?'The tool searches within this tensor for weights to adjust.'
      :`Selected coordinate [${esc(state.selection?.indices?.join(', ')||'none')}]`;
    return `<div class="research-selection">${tensorSearchControl('edit')}<label>Tensor to edit<select data-edit-tensor>${options}</select></label>${tensorChoiceSummary()}<p class="caption">${context}</p>${state.tensorChoiceNote?`<p class="caption">${esc(state.tensorChoiceNote)}</p>`:''}</div>`;
  }
  const visible = () => ['research','compare','edit','start'].includes(state.tab);
  const report = () => state.compatibility||state.server?.compatibility||state.server?.runtime?.compatibility;
  const operation = kind => kind==='certificate'?'certificate':kind==='framework_alignment'?'framework_alignment':kind==='runtime_check'?'inference':'research';
  function blockedReason(kind=s.kind){if(kind==='guarded_optimize'){const eligibility=window.NWLWorkflow.gradientEligibility(state.tensors.find(t=>t.name===state.tensor),report()?.resources?.limits?.gradient_tensor_elements);if(!eligibility.eligible)return eligibility.reason;}const entry=report()?.operations?.[operation(kind)];if(entry&&entry.available===false)return entry.reason||'This operation is not available for the current model.';return !state.server?.runtime?.available&&kind!=='runtime_check'?(state.server?.runtime?.reason||'Model execution is unavailable. Open Start to check requirements.'):null;}
  function examplesEditor(key,title,hint){
    let rows;try{rows=JSON.parse(s.fields[key]);if(!Array.isArray(rows)||rows.some(row=>!row||typeof row!=='object'||Array.isArray(row)))throw new Error();}catch{return `<div class="callout warning"><p>Fix the ${esc(title.toLowerCase())} JSON to use the example editor.</p></div>${jsonField(key,title+' · JSON')}`;}
    return `<fieldset class="example-set"><legend>${title}</legend><p class="caption">${hint}</p>${rows.map((row,index)=>`<div class="example-row"><div class="example-row-head"><span>Example ${index+1}</span><button type="button" class="small ghost" data-action="research-remove-example" data-set="${key}" data-index="${index}" ${rows.length<=1?'disabled':''} aria-label="Remove ${esc(title.toLowerCase())} example ${index+1}">Remove</button></div><label>Prompt<textarea rows="2" data-example-set="${key}" data-example-index="${index}" data-example-field="prompt" required>${esc(row.prompt)}</textarea></label><label>Target continuation<input data-example-set="${key}" data-example-index="${index}" data-example-field="target" value="${esc(row.target)}" required></label></div>`).join('')}<button type="button" class="small" data-action="research-add-example" data-set="${key}">Add example</button><details class="json-editor" data-disclosure="json-${key}"><summary>Edit as JSON</summary>${jsonField(key,title+' · JSON')}</details></fieldset>`;
  }
  function datasetEditor(){
    let rows;try{rows=readRows('dataset').rows;if(!Array.isArray(rows)||rows.some(row=>!row||typeof row!=='object'||Array.isArray(row)))throw new Error();}catch{return jsonField('dataset','Dataset · JSON array or JSONL');}
    return `<fieldset class="example-set"><legend>Evaluation examples</legend><p class="caption">Enter each prompt and its expected answer. Keep holdout examples separate from examples used to choose an edit.</p>${rows.map((row,index)=>`<div class="example-row"><div class="example-row-head"><span>${esc(row.id||'Example '+(index+1))}</span><button type="button" class="small ghost" data-action="research-remove-dataset" data-index="${index}" ${rows.length<=1?'disabled':''} aria-label="Remove evaluation example ${index+1}">Remove</button></div><label>Prompt<textarea rows="2" data-dataset-index="${index}" data-dataset-field="prompt">${esc(row.prompt)}</textarea></label>${(Array.isArray(row.answers)?row.answers:[row.target||'']).map((answer,answerIndex)=>`<label>${Array.isArray(row.answers)?'Accepted answer '+(answerIndex+1):'Expected answer'}<textarea rows="2" data-dataset-index="${index}" data-dataset-answer-index="${answerIndex}" data-dataset-field="answer">${esc(answer)}</textarea></label>`).join('')}<label>Data split<select data-dataset-index="${index}" data-dataset-field="split">${['holdout','validation','edit'].map(split=>`<option value="${split}" ${row.split===split?'selected':''}>${split==='holdout'?'Holdout · final evaluation':split==='validation'?'Validation · development':'Edit · goal selection'}</option>`).join('')}</select></label></div>`).join('')}<button class="small" type="button" data-action="research-add-dataset">Add evaluation example</button><details class="json-editor" data-disclosure="json-dataset"><summary>Edit or import JSON / JSONL</summary>${jsonField('dataset','Dataset · JSON array or JSONL')}<label class="button-link">Load dataset file<input type="file" id="research-dataset-file" accept=".json,.jsonl,application/json" hidden></label></details></fieldset>`;
  }
  function choiceEditor(){
    let rows;try{rows=readRows('choiceDataset').rows;if(!Array.isArray(rows)||rows.some(row=>!row||typeof row!=='object'||!Array.isArray(row.choices)))throw new Error();}catch{return jsonField('choiceDataset','Multiple-choice data · JSON / JSONL');}
    return `<fieldset class="example-set"><legend>Multiple-choice questions</legend><p class="caption">Write a prompt, at least two possible continuations, and the correct choice. Leading spaces in choices are preserved.</p>${rows.map((row,index)=>`<div class="example-row"><div class="example-row-head"><span>${esc(row.id||'Question '+(index+1))}</span><button class="small ghost" type="button" data-action="research-choice-remove-question" data-index="${index}" ${rows.length<=1?'disabled':''}>Remove question</button></div><label>Prompt<textarea rows="2" data-choice-index="${index}" data-choice-field="prompt" required>${esc(row.prompt)}</textarea></label>${(row.choices||[]).map((choice,c)=>`<label>Choice ${c+1}<input data-choice-index="${index}" data-choice-field="choice" data-choice-option="${c}" value="${esc(choice)}" required></label>`).join('')}<div class="inline-actions"><button class="small" type="button" data-action="research-choice-add-option" data-index="${index}" ${row.choices?.length>=8?'disabled':''}>Add choice</button><button class="small ghost" type="button" data-action="research-choice-remove-option" data-index="${index}" ${row.choices?.length<=2?'disabled':''}>Remove last choice</button></div><div class="form-row"><label>Correct answer<select data-choice-index="${index}" data-choice-field="answer" required><option value="" ${Number.isInteger(row.answer)?'':'selected'}>Choose the correct answer</option>${(row.choices||[]).map((_,c)=>`<option value="${c}" ${row.answer===c?'selected':''}>Choice ${c+1}</option>`).join('')}</select></label><label>Data split<select data-choice-index="${index}" data-choice-field="split">${['holdout','validation','edit'].map(split=>`<option value="${split}" ${row.split===split?'selected':''}>${split}</option>`).join('')}</select></label></div></div>`).join('')}<button class="small" type="button" data-action="research-choice-add-question">Add question</button><details class="json-editor" data-disclosure="json-choices"><summary>Edit or import JSON / JSONL</summary>${jsonField('choiceDataset','Multiple-choice data · JSON / JSONL')}<label class="button-link">Load questions<input type="file" id="research-choice-file" accept=".json,.jsonl,application/json" hidden></label></details></fieldset>`;
  }
  function toolPicker(){
    const groups=[['Evaluate outputs',['benchmark','evaluation_suite','multiple_choice','replication']],['Investigate an edit',['directional','guarded_optimize','campaign']],['Study model internals',['activation_patch','profile','sae_train','sae_import','semantic_validate']],['Check assumptions',['framework_alignment','certificate']]];
    return `<details class="tool-picker" data-disclosure="tool-picker"><summary>Choose another tool <span>${esc(labels[s.kind])}</span></summary><div class="tool-groups">${groups.map(([title,kinds])=>`<section><h3>${title}</h3>${kinds.map(key=>`<button type="button" class="${s.kind===key?'active':''}" data-action="research-kind" data-kind="${key}" aria-pressed="${s.kind===key}">${labels[key]}</button>`).join('')}</section>`).join('')}</div><button type="button" class="ghost" data-action="tab" data-tab="analysis">Open weight experiments · gradients, ablation, SVD, generation</button></details>`;
  }
  const activeJob = job => ['queued','running'].includes(job.status);
  const statusLabel = j => ({queued:'Queued',running:j.cancel_requested?'Cancelling':'Running',succeeded:'Completed',cancelled:'Cancelled',failed:'Failed'})[j.status];
  const jobName = job => job.kind==='atlas'?'Weight atlas':job.kind==='influence'?'Influence map':labels[job.kind]||job.kind;
  function cancelButton(job, style='small ghost') {
    const requesting=s.cancelling.has(job.id);
    return `<button type="button" class="${style}" data-action="research-cancel" data-id="${esc(job.id)}" aria-label="Cancel ${esc(jobName(job))}" ${job.cancel_requested||requesting?'disabled':''}>${requesting?'Requesting…':job.cancel_requested?'Cancelling…':'Cancel'}</button>`;
  }
  function jobProgress(job) {
    if(!activeJob(job))return '';
    if(job.cancel_requested)return '<small class="job-task-progress">Waiting for computation to stop and temporary weights to be restored.</small>';
    if(job.status==='queued') {
      const ahead=s.jobs.filter(other=>activeJob(other)&&other.created_at<job.created_at).length;
      return `<small class="job-task-progress">${ahead?`${ahead} ${ahead===1?'job':'jobs'} ahead`:'Waiting for the worker'}</small>`;
    }
    if(!job.progress||job.status!=='running')return '';
    const {phase, task_id, completed_tasks, total_tasks}=job.progress;
    const description={preflight:'Checking all tasks',baseline:'Generating original answers',current:'Generating edited answers',completed:'Finishing the report'}[phase]||phase;
    return `<small class="job-task-progress">${completed_tasks}/${total_tasks} tasks complete · ${esc(description)}${task_id?' · '+esc(task_id):''}</small>`;
  }
  function jobsView() {
    const active=s.jobs.filter(activeJob);
    const completed=s.jobs.filter(job=>!activeJob(job));
    const shown=[...active,...(s.showAllJobs?completed:completed.slice(0,5))];
    const connection=s.pollFailures?`<div class="callout warning research-job-status" role="status"><p>${s.pollFailures<=5?'Job status is temporarily unavailable. Checking again automatically.':'Job status could not be refreshed. Your inputs are still here.'}</p><button type="button" class="small" data-action="research-refresh-jobs">Refresh job status</button></div>`:'';
    const rows=shown.map(job=>`<div class="research-job" role="listitem" data-job="${esc(job.id)}"><span class="badge ${job.status==='failed'?'warning':job.status==='succeeded'?'accent':'neutral'}">${
      statusLabel(job)}</span><span>${esc(jobName(job))} <small>r${job.model_revision}</small>${jobProgress(job)}</span>${activeJob(job)?cancelButton(job):`<button type="button" class="small ghost" data-action="research-result" data-id="${esc(job.id)}" aria-label="Open ${esc(jobName(job))} result">${job.status==='succeeded'?'View result':'View details'}</button>`}</div>`).join('');
    const list=rows?`<div class="research-job-list" role="list" aria-label="Experiments in this session">${rows}</div>`:'<p class="caption">Run an experiment to see job status here.</p>';
    return connection+list+(completed.length>5?`<button type="button" class="small ghost" data-action="research-toggle-jobs">${s.showAllJobs?'Show fewer completed jobs':`Show all ${completed.length} completed jobs`}</button>`:'');
  }
  const lastJobsMarkup=new WeakMap();
  function runStatus() {
    const relevant=s.jobs.filter(job=>job.kind===s.kind);
    const active=relevant.filter(activeJob);
    const last=active[0]||relevant[0];
    if(!last)return '';
    if(active.length)return `<p class="caption" role="status">${statusLabel(last)} · ${esc(jobName(last))}${active.length>1?` · ${active.length} scheduled`:''}${jobProgress(last)}</p>${cancelButton(last)}`;
    return `<p class="caption" role="status">${statusLabel(last)} · ${esc(jobName(last))}</p><button type="button" class="small" data-action="research-result" data-id="${esc(last.id)}">${last.status==='succeeded'?'View measured result':'View job details'}</button>`;
  }
  function paintJobs() {
    paintStatus('#research-jobs',jobsView());
    paintStatus('#research-run-status',runStatus());
  }
  function paintStatus(selector,markup) {
    const container=document.querySelector(selector);
    if(!container)return;
    if(lastJobsMarkup.get(container)===markup)return;
    const focused=document.activeElement;
    const action=container.contains(focused)?focused.dataset.action:null;
    const jobId=action?focused.dataset.id:null;
    container.innerHTML=markup;
    lastJobsMarkup.set(container,markup);
    if(action){
      const controls=Array.from(container.querySelectorAll('button:not(:disabled)'));
      const match=controls.find(control=>control.dataset.action===action&&control.dataset.id===jobId);
      const result=jobId&&controls.find(control=>control.dataset.id===jobId);
      (match||result||container).focus({preventScroll:true});
    }
  }
  const raw = result => `<details class="json-details"><summary>Full measurements · protocol · scope</summary><pre>${esc(encode(result))}</pre></details>`;
  const resultKey = job => job.kind==='sae_evaluate'?(job.result?.manifest?.schema==='nwl-external-sae-v1'?'sae_import':'sae_train'):job.kind;
  function metricTable(metrics){return `<div class="table-wrap"><table><thead><tr><th>Metric</th><th class="numeric">Value</th></tr></thead><tbody>${Object.entries(metrics||{}).filter(([,v])=>typeof v==='number'||v===null).map(([k,v])=>`<tr><td>${esc(k)}</td><td class="numeric">${number(v)}</td></tr>`).join('')}</tbody></table></div>`;}
  const proposalFields=['targets','preserve','holdout','step','maxParameters','preserveDrop','holdoutDrop'];
  function proposalPayload() {
    const f=s.fields;
    return {tensor:state.tensor,target_examples:parsed('targets'),preserve_examples:parsed('preserve'),holdout_examples:parsed('holdout'),step_size:Number(f.step),max_parameters:Number(f.maxParameters),max_preserve_drop:Number(f.preserveDrop),max_holdout_drop:Number(f.holdoutDrop)};
  }
  function proposalInputCheck(payload) {
    const sets=[['Target',payload.target_examples],['Preservation',payload.preserve_examples],['Held-out',payload.holdout_examples]];
    const seen=new Map();
    for(const [label, rows] of sets){
      if(!Array.isArray(rows)||!rows.length)throw new Error(`Add at least one ${label.toLowerCase()} example.`);
      for(const [index,row] of rows.entries()){
        const name=`${label} example ${index+1}`;
        if(typeof row?.prompt!=='string'||typeof row?.target!=='string'||!row.target.length)
          throw new Error(`${name} needs a prompt and a continuation.`);
        if(seen.has(row.prompt))throw new Error(`${name} repeats the prompt from ${seen.get(row.prompt)}. Use a different prompt.`);
        seen.set(row.prompt,name);
      }
    }
  }
  function formSignature(kind){try{if(kind==='guarded_optimize')return encode(proposalPayload());if(kind==='campaign')return encode(JSON.parse(s.fields.campaignPlan));}catch{return null;}return undefined;}
  function changedSettings(envelope=s.results[s.kind]){return envelope&&s.submittedSignatures[envelope.id]!==undefined&&s.submittedSignatures[envelope.id]!==formSignature(envelope.kind);}
  function needsSavedReview(envelope=s.results[s.kind]){return envelope&&['guarded_optimize','campaign'].includes(envelope.kind)&&s.submittedSignatures[envelope.id]===undefined&&(!Object.hasOwn(s.reviewedJobs,envelope.id)||s.reviewedJobs[envelope.id]!==formSignature(envelope.kind));}
  function savedReviewView(envelope){if(!['guarded_optimize','campaign'].includes(envelope.kind)||s.submittedSignatures[envelope.id]!==undefined)return '';const reviewed=!needsSavedReview(envelope),inputs=s.savedInputs[envelope.id];return `<section class="saved-proposal-review"><div class="callout warning"><p>This is a saved proposal. The current form is not its recorded input. Review the saved inputs before applying the measured changes.</p></div><button class="small" type="button" data-action="research-review-inputs">Review saved inputs</button>${inputs?`<details class="json-details" open><summary>Recorded experiment inputs</summary><pre>${esc(encode(inputs))}</pre></details><button type="button" class="small" data-action="research-acknowledge-proposal" ${reviewed?'disabled':''}>${reviewed?'Saved inputs reviewed':'I reviewed these saved inputs'}</button>`:''}</section>`;}
  const staleModel = envelope => envelope.session_id!==state.server.session_id||envelope.model_revision!==state.server.model.revision;
  function refreshProposalState(){
    const envelope=s.results[s.kind],result=envelope?.result;
    const button=document.querySelector('#research-result [data-action="research-apply"]');
    if(!button||!result)return;
    const changed=changedSettings(envelope),stale=staleModel(envelope),review=needsSavedReview(envelope);
    button.disabled=!result.accepted||result.applied||stale||changed||review;
    button.textContent=result.applied?'Applied':!result.accepted?'No proposal to apply':stale?'Measure again at the current revision':review?'Review saved inputs first':changed?'Use the measured settings first':s.kind==='campaign'?'Apply the cumulative proposal once':s.submittedSignatures[envelope.id]===undefined?'Apply reviewed saved proposal':'Apply validated edit proposal';
    const note=document.querySelector('#research-settings-note');
    if(note)note.hidden=!changed;
    const acknowledgement=document.querySelector('[data-action=research-acknowledge-proposal]');
    if(acknowledgement){
      acknowledgement.disabled=!review;
      acknowledgement.textContent=review?'I reviewed these saved inputs':'Saved inputs reviewed';
    }
  }
  function proposalMeasurements(result) {
    const thresholds=result.thresholds||{};
    const groups=[
      ['Target',result.target_report,'Mean change',result.target_report?.change,thresholds.min_target_gain,'Greater than'],
      ['Preservation',result.preserve_report,'Lowest change',Math.min(result.preserve_report?.worst_example_change,result.preserve_report?.worst_group_change),-thresholds.max_preserve_drop,'At least'],
      ['Held-out',result.holdout_report,'Lowest change',Math.min(result.holdout_report?.worst_example_change,result.holdout_report?.worst_group_change),-thresholds.max_holdout_drop,'At least']
    ];
    const signed=value=>Number.isFinite(value)?(value>0?'+':'')+number(value):'Unavailable';
    return `<div class="proposal-measurements"><p class="caption">${esc(result.tensor||'Selected tensor')} · ${result.changes?.length||0} proposed weight changes</p><div class="table-wrap"><table><caption>Checks on mean target-token log probability</caption><thead><tr><th scope="col">Examples</th><th scope="col">Measured change</th><th scope="col">Required change</th></tr></thead><tbody>${groups.map(([label,report,metric,actual,limit,relation])=>`<tr><th scope="row">${label}</th><td>${report?`${metric} ${signed(actual)}`:label==='Held-out'&&!result.holdout_evaluated?'Skipped':'Unavailable'}</td><td>${relation.toLowerCase()} ${signed(limit)}</td></tr>`).join('')}</tbody></table></div><p class="caption">A positive change means the specified continuation became more likely. This measures the supplied examples.</p></div>`;
  }
  function resultView(){
    const envelope=s.results[s.kind];if(!envelope)return '<div class="result-placeholder"><h3>Measurements will appear here.</h3><p>Jobs are bound to the current model session and revision.</p></div>';
    if(!envelope.result)return `<div class="callout warning" role="status"><p>${esc(envelope.error||(envelope.status==='cancelled'?'This job was cancelled. No complete measurement is available.':'No measurements were returned.'))}</p><p>Review your inputs before running another experiment.</p></div><button class="small form-action" type="button" data-action="research-download">Download job details as JSON</button>${raw(envelope)}`;
    const r=envelope.result,modelStale=staleModel(envelope),settingsChanged=changedSettings(envelope),reviewRequired=needsSavedReview(envelope),stale=modelStale||settingsChanged||reviewRequired;
    const canRestore=!modelStale&&!r.applied&&(s.submittedDrafts[envelope.id]||envelope.kind==='campaign'&&s.submittedSignatures[envelope.id]);
    let html=`<p class="caption">${r.applied?'Applied from':modelStale?'Measured before the latest model change at':'Measured on'} revision ${envelope.model_revision}.</p><div id="research-settings-note" class="callout warning" ${settingsChanged?'':'hidden'}><p>The form differs from the measured inputs. Use the measured inputs or measure a new proposal with fresh holdout examples.</p>${canRestore?'<button type="button" class="small" data-action="research-restore-settings">Use measured inputs</button>':''}</div>`;
    html+=savedReviewView(envelope);
    if(['benchmark','evaluation_suite','multiple_choice'].includes(s.kind))html+='<p class="caption">These are the inputs and settings fixed for this report. Editing the form does not rerun or change an existing measurement.</p>';
    if(envelope.error)html+=`<div class="callout warning"><p>${esc(envelope.error)}</p><p>Incomplete evidence is retained below. No complete aggregate is available.</p></div>`;
    if(r.warnings?.length)html+=`<div class="callout warning"><div>${r.warnings.map(w=>`<p>${esc(w)}</p>`).join('')}</div></div>`;
    if(r.journal_warning)html+=`<div class="callout warning"><p>${esc(r.journal_warning)}</p></div>`;
    if(r.known_demo_training_overlap?.length)html+=`<p class="info-note">Of the selected examples, ${r.known_demo_training_overlap.length} overlap with training prompts in the demo corpus. These results do not establish independent capability improvement.</p>`;
    if(s.kind==='benchmark'){
      const before=r.baseline?.aggregate||{},after=r.current?.aggregate||{},diff=r.difference?.aggregate||{};
      html+=evaluationUI.promptManifest(r.prompt_manifest);
      html+=`<div class="table-wrap"><table><thead><tr><th>Metric</th><th class="numeric">Original</th><th class="numeric">Current</th><th class="numeric">Change</th></tr></thead><tbody>${['exact_match','normalized_exact_match','token_f1','mean_target_logprob'].map(k=>`<tr><td>${esc(k)}</td><td class="numeric">${number(before[k])}</td><td class="numeric">${number(after[k])}</td><td class="numeric">${number(typeof diff[k]==='number'?diff[k]:diff[k]?.mean_delta)}</td></tr>`).join('')}</tbody></table></div><p class="info-note">Accuracy and F1 range from 0 to 1. Log-probability gains and accuracy gains are separate metrics. Full measurements include confidence intervals, changes by group, and regressions.</p>`;
      html+=evaluationUI.generationSummary(r)+evaluationUI.answerReview(r);
    }else if(s.kind==='evaluation_suite'){
      html+=evaluationUI.suiteResult(r);
    }else if(s.kind==='multiple_choice'){
      const before=r.baseline?.aggregate||{},after=r.current?.aggregate||{},diff=r.difference?.aggregate||{};
      html+=`<div class="table-wrap"><table><thead><tr><th>Accuracy</th><th class="numeric">Original</th><th class="numeric">Current</th><th class="numeric">Change</th></tr></thead><tbody>${['accuracy','accuracy_sum','accuracy_char','accuracy_token'].map(key=>`<tr><td>${esc(key)}</td><td class="numeric">${number(before[key])}</td><td class="numeric">${number(after[key])}</td><td class="numeric">${number(after[key]-before[key])}</td></tr>`).join('')}</tbody></table></div>${metricTable({wins:diff.wins,losses:diff.losses,flips:diff.flips,examples:after.examples})}<p class="info-note">Distinguish summed conditional log probability, mean per character, and mean per token. Ties select the first choice. Full measurements contain individual scores and confidence intervals.</p>`;
      html+=evaluationUI.choiceReview(r);
    }else if(s.kind==='campaign'){
      const matrix=r.target_score_matrix||{columns:[],rows:[]};
      html+=`<div class="callout ${r.accepted?'neutral':'warning'}"><p>${r.accepted?(r.audit_gate_enforced?'This proposal passed the final audit and cumulative preservation checks.':'Cumulative preservation checks passed. Final audit is recorded only and was not an approval gate.'):`Cumulative proposal rejected. ${esc(r.rejection_reason||'Approval conditions not met')}`}</p></div>${metricTable({accepted_steps:r.accepted_steps,rejected_steps:r.rejected_steps,proposed_coordinates:r.changes?.length??0,worst_audit_change:r.audit_report?.worst_example_change})}<h3>Previous target scores after cumulative edits</h3><div class="table-wrap"><table><thead><tr><th>Measurement stage</th>${matrix.columns.map(c=>`<th class="numeric">${esc(c.id)}</th>`).join('')}</tr></thead><tbody>${matrix.rows.map(row=>`<tr><td>${esc(row.after_step_id||'Initial state')}</td>${row.scores.map(score=>`<td class="numeric">${number(score)}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p class="info-note">Previous targets and preservation examples are used for repeated checks. Final audit data is evaluated only at the end of a campaign with fixed order and settings.</p><button class="primary form-action" data-action="research-apply" ${!r.accepted||stale||r.applied?'disabled':''}>${r.applied?'Applied':reviewRequired?'Review saved inputs first':settingsChanged?'Settings changed · review measured inputs':stale?'Model changed · new experiment required':s.submittedSignatures[envelope.id]===undefined?'Apply reviewed saved proposal':'Apply the cumulative proposal once'}</button>`;
    }else if(s.kind==='replication'){
      const a=r.aggregate, interval=a?.primary_confidence_interval;
      html+=`<div class="callout ${r.status==='completed'?'neutral':'warning'}"><p>Study status: ${esc(r.status)}. All fixed cells are retained; no winning cell is selected.</p></div>`;
      if(a)html+=metricTable({fixed_cells:a.cells,unique_questions:a.unique_evaluation_examples,mean_accuracy_change:a.mean_deltas?.accuracy,confidence_lower:interval?.interval?.[0],confidence_upper:interval?.interval?.[1]});
      else html+='<p class="info-note">This incomplete study has no aggregate. Inspect the completed and interrupted phases below.</p>';
      html+=`<div class="table-wrap"><table><thead><tr><th>Cell</th><th>Status</th><th>Campaign</th><th class="numeric">Accuracy change</th></tr></thead><tbody>${(r.cells||[]).map(cell=>`<tr><td>${esc(cell.id)}</td><td>${esc(cell.status)}</td><td>${cell.campaign_result?(cell.campaign_result.accepted?'Accepted':'Baseline retained'):'Not returned'}</td><td class="numeric">${number(cell.difference?.aggregate?.metrics?.accuracy)}</td></tr>`).join('')}</tbody></table></div><p class="info-note">The paired interval resamples shared questions for the equal-weight mean of these fixed cells. It does not treat cell-question pairs as independent or estimate variation across all possible seeds and models.</p>`;
    }else if(s.kind==='semantic_validate'){
      html+=`<div class="callout warning"><p>Unverified semantic hypothesis: ${esc(r.hypothesis)}</p><p>${r.is_sae_holdout===null?'External SAE training overlap unknown.':'Exact known SAE training prompts were checked.'} Finite activation detection and local interventions do not assign a universal feature meaning.</p></div>`;
      html+=metricTable({feature_index:r.feature_index,discovery_balanced_accuracy:r.discovery?.balanced_accuracy,holdout_balanced_accuracy:r.holdout?.balanced_accuracy,holdout_examples:r.holdout?.samples,association_permutation_p:r.association_permutation?.p_value});
      html+=`<h3>Held-out intervention effects</h3><div class="table-wrap"><table><thead><tr><th>Intervention</th><th class="numeric">Target change</th><th class="numeric">Preservation change</th><th class="numeric">Maximum L2</th></tr></thead><tbody>${Object.entries(r.interventions||{}).map(([mode,value])=>`<tr><td>${esc(mode)}</td><td class="numeric">${number(value.mean_target_score_change)}</td><td class="numeric">${number(value.mean_preserve_score_change)}</td><td class="numeric">${number(value.maximum_actual_delta_l2)}</td></tr>`).join('')}</tbody></table></div><p class="caption">False positives: ${esc((r.counterexamples?.false_positive_ids||[]).join(', ')||'None in this sample')}. False negatives: ${esc((r.counterexamples?.false_negative_ids||[]).join(', ')||'None in this sample')}.</p><p class="info-note">The permutation diagnostic assumes exchangeable labels. A single norm-matched random direction is a comparison control. Continuation score changes are separate from detection accuracy.</p>`;
    }else if(s.kind==='framework_alignment'){
      html+=`<div class="callout ${r.status==='passed'?'neutral':'warning'}"><p>Numerical alignment: ${esc(r.status)} under fixed tolerances.</p><p>Original SAE training coordinates remain unverified. This result does not promote an imported artifact's binding.</p></div><div class="table-wrap"><table><thead><tr><th>Profile</th><th>Gate</th><th class="numeric">Maximum activation error</th><th class="numeric">Maximum log-probability error</th></tr></thead><tbody>${(r.profiles||[]).map(p=>`<tr><td>${esc(p.name)}</td><td>${p.passed?'Passed':'Failed'}</td><td class="numeric">${number(Math.max(...p.examples.map(e=>e.metrics.activation_max_absolute)))}</td><td class="numeric">${number(Math.max(...p.examples.map(e=>Math.max(e.metrics.log_probability_max_absolute,e.metrics.intervention_log_probability_max_absolute))))}</td></tr>`).join('')}</tbody></table></div><p class="info-note">Actual independent TransformerLens execution, exact token IDs, explicit BOS, no-op checks and one fixed coordinate intervention on supplied inputs only.</p>`;
    }else if(s.kind==='guarded_optimize'){
      const message=r.applied?'This proposal was applied. Open Export and history to see the workspace’s current changes.':r.accepted?'The proposal passed all checks on these examples. Review the measurements before applying.':`Edit proposal rejected. ${esc(r.rejection_reason||'The measured conditions did not pass.')}`;
      html+=`<div class="callout ${r.accepted?'neutral':'warning'}"><p>${message}</p></div>`;
      html+=proposalMeasurements(r);
      html+=`<button class="primary form-action" data-action="research-apply" ${!r.accepted||stale||r.applied?'disabled':''}>${r.applied?'Applied':!r.accepted?'No proposal to apply':modelStale?'Measure again at the current revision':reviewRequired?'Review saved inputs first':settingsChanged?'Use the measured settings first':s.submittedSignatures[envelope.id]===undefined?'Apply reviewed saved proposal':'Apply validated edit proposal'}</button>`;
    }else if(s.kind==='activation_patch'){
      html+=metricTable({clean_score:r.clean_score,corrupted_score:r.corrupt_score,patched_score:r.patched_score,measured_effect:r.effect,normalized_recovery:r.normalized_recovery});
      html+='<p class="info-note">A causal intervention limited to the selected patch location and inputs. Undefined recovery rates are shown as —.</p>';
    }else if(s.kind==='directional'){
      html+=metricTable({predicted_change:r.predicted_change,actual_change:r.actual_change,first_derivative:r.directional_derivative,second_derivative:r.directional_curvature,absolute_error:r.absolute_error});
      html+='<p class="info-note">A finite-step approximation from numerical differences. Predictions are withheld when dtype rounding changes the direction.</p>';
    }else if(s.kind==='certificate'){
      html+=`<div class="callout ${r.certified?'neutral':'warning'}"><p>${r.certified?'Proved exact real-arithmetic bounds for the specified linear circuit.':'Could not prove strict top-one preservation over the specified bounds.'}</p></div><p class="info-note">Fixed activation and real-valued intervals in the final linear layer only. This does not guarantee preservation for the entire floating-point model or other inputs.</p>${metricTable({minimum_margin:r.minimum_margin_approx,winner:r.winner})}<p class="caption mono">Exact rational margin: ${esc(r.minimum_margin_exact)}</p>`;
    }else if(s.kind==='profile'){
      html+=`<div class="table-wrap"><table><thead><tr><th>Feature</th><th class="numeric">Discovery mean difference</th><th class="numeric">Holdout mean difference</th><th class="numeric">Holdout ablation effect</th></tr></thead><tbody>${(r.candidates||[]).map(c=>`<tr><td>${c.feature}</td><td class="numeric">${number(c.discovery?.mean_difference)}</td><td class="numeric">${number(c.holdout?.mean_difference)}</td><td class="numeric">${number(c.zero_ablation?.holdout?.mean_score_change)}</td></tr>`).join('')}</tbody></table></div><p class="info-note">Distinguish activation differences on discovery data from measured ablation effects on holdout data. Feature meanings remain hypotheses.</p>`;
    }else if(s.kind==='sae_train'||s.kind==='sae_import'){
      const external=r.manifest?.schema==='nwl-external-sae-v1';
      html+=`<div class="callout neutral"><p>${external?'Bound the external SAE to the current model and module. Equivalence to its original training model and activations is unverified.':'Trained and evaluated a sparse autoencoder. Feature indices do not automatically acquire verified meanings.'}</p></div>${r.artifact_id?`<div class="export-actions"><a class="button-link" href="/api/sae/${esc(r.artifact_id)}/nwl_sae.json" download>Save metadata</a><a class="button-link" href="/api/sae/${esc(r.artifact_id)}/sae.safetensors" download>Save SAE weights</a>${external?`<a class="button-link" href="/api/sae/${esc(r.artifact_id)}/source_cfg.json" download>Save source configuration</a>`:''}</div>`:''}`;
      if(r.is_sae_holdout===false)html+=`<p class="info-note">${r.training_overlap_indices?.length||0} evaluation inputs overlap with SAE training inputs. This is not an independent evaluation.</p>`;
      if(external)html+='<p class="info-note">External SAE training inputs are unavailable, so overlap with evaluation inputs is unknown.</p>';
      if(r.holdout_reconstruction||r.reconstruction)html+=`<h3>${external?'Reconstruction metrics · training overlap unknown':r.is_sae_holdout===false?'Reconstruction metrics · training sample overlap':'Independent reconstruction metrics'}</h3>${metricTable(r.holdout_reconstruction||r.reconstruction)}<h3>Model behavior changes</h3>${metricTable(r.holdout_behavior||r.behavior)}`;
      else html+='<p class="caption">Measure reconstruction and feature interventions with the saved SAE on the examples below.</p>';
    }
    return html+`<button class="small form-action" type="button" data-action="research-download">Download this result as JSON</button>`+raw(r);
  }
  function formView(){
    let html='',note='';const f=s.fields;
    if(s.kind==='benchmark'){
      html=`${datasetEditor()}${evaluationUI.promptFields(evaluationUI.inputSpec(f),'single')}<div class="inline-actions"><button type="button" class="small" data-action="research-validate">Check splits and overlap</button></div><details class="settings-details" data-disclosure="generation-settings"><summary>Evaluation settings</summary><div class="form-row"><label>Evaluation split<select data-research-field="split">${['holdout','validation','edit'].map(v=>`<option ${f.split===v?'selected':''}>${v}</option>`).join('')}</select></label>${numeric('maxTokens','Maximum generated tokens',1,128,1)}</div><label>Stop generation<select data-research-field="stopMode"><option value="eos" ${f.stopMode==='eos'?'selected':''}>At the model's end-of-answer token or token limit</option><option value="newline" ${f.stopMode==='newline'?'selected':''}>Also stop at the first line break</option></select></label>${numeric('bootstrap','Paired bootstrap samples',100,5000,1)}</details>`;
      if(s.validation)html+=`<div class="callout neutral" data-validation-status><p>Validation complete · data SHA-256 ${esc(s.validation.dataset_sha256?.slice(0,12)||'')}</p></div>`;
      note='Compare the source checkpoint with current cumulative edits on the same data. Demo examples overlap with training prompts. Use separate holdout data for actual research.';
    }else if(s.kind==='evaluation_suite'){
      html=evaluationUI.suiteEditor(f.suite)+`<div class="inline-actions"><button type="button" class="small" data-action="research-validate">Check tasks and overlap</button></div><details class="settings-details" data-disclosure="suite-settings"><summary>Suite uncertainty settings</summary>${numeric('bootstrap','Paired bootstrap samples',100,5000,1)}</details>`;
      if(s.validation)html+=`<div class="callout neutral" data-validation-status><p>Suite validation complete · ${s.validation.counts?.tasks??s.validation.tasks?.length??0} tasks · ${s.validation.counts?.selected_examples??0} selected examples${s.validation.counts?.linked_cases!==undefined?' · '+s.validation.counts.linked_cases+' declared cases':''} · SHA-256 ${esc(s.validation.suite_sha256?.slice(0,12)||'')}</p><p>Structure and declared text separation passed. Model-specific formatting, context and token checks run before scoring.</p></div>`;
      note='Compare up to eight fixed generated-answer tasks and 256 selected examples. Every task has equal weight. The summary describes these tasks only; per-task changes and regressions stay visible. Evaluation does not apply edits.';
    }else if(s.kind==='multiple_choice'){
      html=choiceEditor()+`<div class="inline-actions"><button type="button" class="small" data-action="research-validate">Check splits and choices</button></div><details class="settings-details" data-disclosure="choice-settings"><summary>Scoring and evaluation settings</summary><div class="form-row"><label>Primary scoring method<select data-research-field="choiceNormalization">${[['sum','Summed log probability'],['char','Mean per character'],['token','Mean per token']].map(([key,label])=>`<option value="${key}" ${s.fields.choiceNormalization===key?'selected':''}>${label}</option>`).join('')}</select></label><label>Evaluation split<select data-research-field="split">${['holdout','validation','edit'].map(key=>`<option ${s.fields.split===key?'selected':''}>${key}</option>`).join('')}</select></label></div>${numeric('bootstrap','Paired bootstrap samples',100,5000,1)}</details>`;
      if(s.validation)html+=`<div class="callout neutral" data-validation-status><p>Multiple-choice validation complete · ${esc(s.validation.dataset_sha256?.slice(0,12)||'')}</p></div>`;
      note='The JSON format uses answer indices starting at 0. Choices are scored with actual concatenated tokenization. Examples are demo training prompts; public ARC files can be converted with the prepare-arc CLI and imported.';
    }else if(s.kind==='campaign'){
      html=jsonField('campaignPlan','Fixed-order edit plan · JSON')+`<div class="inline-actions"><label class="button-link">Load plan file<input type="file" id="research-campaign-file" accept=".json,application/json" hidden></label><button type="button" class="small" data-action="research-validate">Validate plan and data separation</button></div>`;
      if(s.validation)html+=`<div class="callout neutral"><p>Campaign validation complete · ${esc(s.validation.plan_sha256?.slice(0,12)||'')}</p></div>`;
      note='A two-step demo plan. Set the tensor, data, and allowed score drops for the current model. Apply temporary edits in order, check previous targets and cumulative preservation, then run one final audit. Apply an accepted complete proposal separately.';
    }else if(s.kind==='replication'){
      html=jsonField('replicationPlan','Frozen replication plan · cells and common holdout')+`<div class="inline-actions"><label class="button-link">Load plan file<input type="file" id="research-replication-file" accept=".json,application/json" hidden></label><button type="button" class="small" data-action="research-validate">Validate all cells and separation</button></div>`;
      if(s.validation)html+=`<div class="callout neutral"><p>Replication validation complete · ${esc(s.validation.plan_sha256?.slice(0,12)||'')}</p></div>`;
      note='Every campaign starts from the same current model state. All proposals are fixed before any common holdout outcome is measured. Rejected campaigns retain the baseline; failed or cancelled studies have no aggregate. Demo labels illustrate mechanics only.';
    }else if(s.kind==='semantic_validate'){
      const maxFeature=Math.max(0,(s.artifacts.find(a=>a.id===f.artifact)?.manifest?.n_features||256)-1);
      html=artifactField()+field('hypothesis','User-supplied semantic hypothesis')+numeric('feature','Fixed feature index',0,maxFeature,1)+jsonField('semanticExamples','Balanced labeled examples · discovery and holdout')+`<div class="form-row">${field('semanticThreshold','Activation threshold · blank fits discovery',{type:'number',min:0,step:'any'})}${field('semanticInjection','Added coefficient · blank uses discovery q75',{type:'number',min:0,step:'any'})}</div><div class="form-row">${numeric('maxDelta','Maximum actual intervention L2',0.000001,100)}${numeric('permutations','Label permutation samples',100,5000,1)}</div>`;
      note='Choose an artifact bound to the current model revision. Fix the feature before running. Threshold and injection are frozen using discovery data before holdout measurement. Counterexamples, exact sham, component removal/addition and norm-matched random controls remain visible. Rerunning an observed holdout does not provide fresh evidence.';
    }else if(s.kind==='framework_alignment'){
      html=jsonField('alignmentExamples','Prompt/target pairs · at most 8')+`<label>Prespecified processing profiles<select data-research-field="alignmentProfiles">${[['both','Raw and legacy centered'],['raw','Raw only'],['legacy_centered','Legacy centered only']].map(([value,label])=>`<option value="${value}" ${f.alignmentProfiles===value?'selected':''}>${label}</option>`).join('')}</select></label><p class="caption">Requires a local GPT-2 checkpoint on CPU in float32 and the optional alignment installation. Explicit BOS is enabled. No model files are downloaded.</p>`;
      note='Compare separate Hugging Face and pinned TransformerLens execution under fixed error tolerances. Limited to 160 million parameters, 64 tokens per example and 256 tokens overall. Output agreement does not identify an external SAE training coordinate system.';
    }else if(s.kind==='guarded_optimize'){
      html=selection()+examplesEditor('targets','1. Target examples','Enter prompts and the continuations you want the model to make more likely. Include a leading space when it belongs in the continuation.')+examplesEditor('preserve','2. Preservation examples','Add different prompts and continuations whose scores should stay close to their current values.')+examplesEditor('holdout','3. Held-out examples','Keep these prompts separate. The tool checks them once after choosing a proposal. Use fresh held-out examples if you adjust the edit based on these results.')+`<details class="settings-details" data-disclosure="edit-settings"><summary>Edit limits and allowed score drops</summary><div class="form-row">${numeric('step','Maximum edit step',0.000001,1)}${numeric('maxParameters','Maximum weights to change',1,4096,1)}</div><div class="form-row">${numeric('preserveDrop','Allowed score drop per preservation example',0,100)}${numeric('holdoutDrop','Allowed score drop per held-out example',0,100)}</div></details>`;
      note='Measurements use the exact text entered. Only a proposal that passes the three example checks can be applied.';
    }else if(s.kind==='activation_patch'){
      html=moduleField()+field('clean','Clean input',{rows:2})+field('corrupt','Corrupted input',{rows:2})+field('target','Target text to score')+field('features','Feature coordinates · comma-separated, blank for all');
      note='Copy clean activations to the corrupted input at the last prompt token. Target-token activations are not copied. The API supports explicit token alignment.';
    }else if(s.kind==='profile'){
      html=moduleField()+jsonField('profile','Contrastive data · label 0/1, split discovery/holdout');
      note='Select candidates on discovery data, then measure association and actual ablation effects on holdout data separately. This measures relationships with user labels and does not guarantee semantic decoding.';
    }else if(s.kind==='sae_train'){
      html=moduleField()+jsonField('saeTrain','SAE training examples · JSON')+jsonField('saeHoldout','SAE holdout examples · JSON')+`<div class="form-row">${numeric('saeFeatures','Sparse feature count',2,256,1)}${numeric('saeSteps','Training steps',1,1000,1)}</div>`;
      note='Enter at least two examples in each split. Train a small ReLU SAE on last-prompt-token activations. Measure holdout reconstruction error, sparsity, and model-output changes, and bind the artifact to the model fingerprint and revision.';
    }else if(s.kind==='sae_import'){
      html=moduleField()+field('saeSource','SAE directory inside the model folder')+field('saeSourceURL','Source HTTPS URL')+field('saeRevision','Pinned source revision · 40/64-character hash')+field('saeLicense','Source license')+field('clean','Prompt for checking module shape',{rows:2})+jsonField('saeHoldout','Evaluation examples for the imported SAE · JSON');
      note='Read local cfg.json and sae_weights.safetensors files. Supports explicit standard/ReLU settings with no normalization, and records source metadata and file hashes. External model/hook equivalence and training overlap are not verified automatically.';
    }else if(s.kind==='certificate'){
      html=`<div class="callout neutral"><p>Built-in demo head.weight only · fixed activation at the final linear layer</p></div>`+field('clean','Prompt to observe',{rows:2})+jsonField('certificateCoordinates','Editable [row, column] coordinates · JSON')+numeric('epsilon','Real-valued interval per coordinate ±ε',0,1);
      note='Fix the observed activation and bias, then use exact rational arithmetic to check top-one preservation throughout the weight intervals. This is not general model verification or a proof about floating-point execution.';
    }else if(s.kind==='directional'){
      html=selection()+jsonField('targets','Examples to measure · JSON')+field('coordinates','Coordinate/direction JSON · blank for current cell',{rows:4})+`<div class="form-row">${numeric('step','Measurement step',0.000001,1)}${numeric('probe','Finite-difference probe step',0.000001,1)}</div>`;
      note='Temporarily change selected coordinates to calculate directional sensitivity and curvature. This avoids a full-tensor gradient and rounds changed values to their original dtype.';
    }
    const blocker=blockedReason();
    return `${blocker?`<div class="callout warning" role="status"><p>${esc(blocker)} <button class="small ghost" type="button" data-action="tab" data-tab="start">Check model readiness</button></p></div>`:''}<form class="form-stack" data-research-form="run">${html}<button class="primary form-action" type="submit" ${s.pending||blocker?'disabled':''}>${s.pending?'Submitting…':s.mode==='compare'?'Compare original and edited':s.mode==='edit'?'Measure edit proposal':'Run experiment'}</button><div id="research-run-status" class="proposal-progress">${runStatus()}</div></form><p class="info-note">${note}</p>`;
  }
  function saeEvaluation(){if(!['sae_train','sae_import'].includes(s.kind)||!s.artifacts.length)return '';const maxFeature=Math.max(0,(s.artifacts.find(a=>a.id===s.fields.artifact)?.manifest?.n_features||256)-1);return `<section class="panel mt"><div class="panel-head"><h2>Intervene with a saved SAE</h2></div><div class="panel-body"><form class="form-stack" data-research-form="sae_evaluate"><label>SAE artifact<select data-research-field="artifact">${s.artifacts.map(a=>`<option value="${esc(a.id)}" ${s.fields.artifact===a.id?'selected':''}>${esc(a.id.slice(0,12))}</option>`).join('')}</select></label><div class="form-row">${numeric('feature','Feature index',0,maxFeature,1)}${numeric('featureScale','Feature scale · 0 removes the component',-10,10)}</div><p class="caption">Apply to the evaluation examples above. External SAE training overlap is unknown. Execution is rejected if the model or revision differs.</p><button type="submit" class="primary">Measure reconstruction and feature intervention</button></form></div></section>`;}
  function checkView(){
    const job=s.results.runtime_check, active=s.jobs.filter(j=>j.kind==='runtime_check'&&['queued','running'].includes(j.status));
    if(!job&&!active.length)return '';
    return `<section class="panel execution-check"><div class="panel-head"><h2>Execution check</h2></div><div class="panel-body">${active.map(j=>`<p>${statusLabel(j)} <button class="small" data-action="research-cancel" data-id="${esc(j.id)}" ${j.cancel_requested?'disabled':''}>Cancel</button></p>`).join('')}${job?`<div class="callout ${job.status==='succeeded'?'neutral':'warning'}"><p>${job.status==='succeeded'?'A bounded forward pass completed with finite outputs.':esc(job.error||'The execution check was cancelled.')} This check does not measure answer quality or validate every research operation.</p></div><p class="caption">${job.model_revision===state.server.model.revision?'Checked at':'Previous result at'} revision ${job.model_revision}.</p>${raw(job)}`:''}</div></section>`;
  }
  function view(mode='research'){
    s.mode=mode;const core=mode==='compare'||mode==='edit';
    const selector=mode==='compare'?`<div class="analysis-tabs" role="group" aria-label="Evaluation type">${[['benchmark','Single dataset'],['evaluation_suite','Task suite'],['multiple_choice','Multiple choice']].map(([key,label])=>`<button data-action="research-kind" data-kind="${key}" class="${s.kind===key?'active':''}" aria-pressed="${s.kind===key}">${label}</button>`).join('')}</div>`:mode==='edit'?'<div class="workflow-note"><strong>Define → Measure → Review → Apply</strong><p>Measuring a proposal keeps your current weights unchanged. Apply is a separate action after review.</p></div>':toolPicker();
    return `${selector}${!state.server.runtime?.demo&&!core?'<p class="info-note">Example plans and labels are templates. Review every tensor, prompt, split, and limit for your model before running.</p>':''}${!state.server.runtime?.demo&&core?`<p class="caption">${mode==='compare'?'Raw text is the default. Generated-answer evaluations offer an explicit native chat template option.':'These edit examples use raw text as entered.'} Review inputs carried from another session before running.</p>`:''}${s.error?`<div class="callout warning" role="alert" tabindex="-1" id="research-error"><p>${esc(s.error)}</p><button type="button" class="small ghost" data-action="research-dismiss-error">Dismiss</button></div>`:''}<div class="research-layout"><div><section class="panel"><div class="panel-head"><h2>${mode==='edit'?'Define your edit':labels[s.kind]}</h2><span class="badge neutral">r${state.server.model.revision}</span></div><div class="panel-body">${formView()}</div></section>${saeEvaluation()}${!core?`<details class="panel mt" data-disclosure="resources"><summary class="research-pad">Modules and resource estimates</summary><div class="panel-body"><button class="small" data-action="research-load">Refresh modules and resources</button>${s.resource?raw(s.resource):'<p class="caption">Load details only when needed for this experiment.</p>'}</div></details>`:''}</div><div class="research-results"><section class="panel"><div class="panel-head"><h2 id="research-result-heading" tabindex="-1">Measured results</h2></div><div class="panel-body" id="research-result">${resultView()}</div></section><section class="panel mt"><div class="panel-head"><h2>Jobs</h2><span class="caption">Runs one at a time</span></div><div class="panel-body" id="research-jobs" tabindex="-1">${jobsView()}</div></section></div></div>`;
  }
  let pollRequest=null;
  function schedulePoll(delay){clearTimeout(s.timer);s.timer=setTimeout(poll,delay);}
  function poll() {
    clearTimeout(s.timer);
    const session=state.server.session_id;
    if(pollRequest?.session===session)return pollRequest.task;
    const task=updateJobs(session);
    pollRequest={session,task};
    return task.finally(()=>{if(pollRequest?.task===task)pollRequest=null;});
  }
  async function updateJobs(session) {
    const currentSession=()=>state.server.session_id===session;
    try{
      const response=await api('/jobs');
      if(!currentSession())return;
      s.jobs=response.jobs.filter(job=>job.session_id===session);
      paintJobs();
      const found=new Set();
      const changedResults=new Set();
      let refreshDisplay=false;
      for(const job of s.jobs){
        if(activeJob(job))continue;
        const kind=job.kind;
        if(kind==='atlas'||kind==='influence'){s.seen.add(job.id);continue;}
        if(found.has(kind)&&kind!=='sae_evaluate')continue;
        found.add(kind);
        if(s.seen.has(job.id))continue;
        let full;
        try{full=await api('/jobs/'+job.id);}
        catch(error){
          if(!currentSession())return;
          if(error.status!==404)throw error;
          s.seen.add(job.id);
          s.jobs=s.jobs.filter(other=>other.id!==job.id);
          continue;
        }
        if(!currentSession())return;
        const key=resultKey(full),existing=s.results[key];
        s.seen.add(job.id);
        if(!s.openedResults[key]&&(!existing||existing.created_at<=job.created_at)){
          s.results[key]=full;
          changedResults.add(key);
        }
        if(kind==='runtime_check'){refreshDisplay ||= state.tab==='start';if(job.status==='succeeded')s.refreshPending=true;}
        if(job.status==='succeeded'&&['sae_train','sae_import'].includes(kind)){
          s.fields.artifact=full.result.artifact_id;
          s.artifactsPending=true;
        }
        if(key===s.kind&&Object.hasOwn(s.submittedSignatures,job.id))toast(`${jobName(job)} ${statusLabel(job).toLowerCase()}.`);
      }
      if(!response.busy&&!state.busy&&(s.refreshPending||s.artifactsPending)){
        try{
          if(s.refreshPending){
            await refreshState();
            if(!currentSession())return;
            s.refreshPending=false;
            refreshDisplay ||= state.tab==='start';
          }
          if(s.artifactsPending){
            const {artifacts}=await api('/sae');
            if(!currentSession())return;
            s.artifacts=artifacts;
            s.artifactsPending=false;
            refreshDisplay ||= ['sae_train','sae_import','semantic_validate'].includes(s.kind);
          }
        }catch(error){if(error.status!==409)throw error;}
      }
      const container=document.querySelector('#research-result');
      if(refreshDisplay&&visible())render();
      else if(changedResults.has(s.kind)&&container)container.innerHTML=resultView();
      s.pollFailures=0;
      paintJobs();
      if(response.busy||s.jobs.some(activeJob)||s.refreshPending||s.artifactsPending)schedulePoll(350);
    }catch(error){
      if(!currentSession())return;
      s.pollFailures+=1;
      paintJobs();
      if(s.pollFailures<=5){
        if(s.pollFailures===1)toast('Job status connection was interrupted; checking again. '+error.message,true);
        schedulePoll(Math.min(500*2**s.pollFailures,10000));
      }
    }
  }
  async function load(force=false){
    const jobs=await api('/jobs');s.jobs=jobs.jobs.filter(j=>j.session_id===state.server.session_id);
    if(!jobs.busy){
      const needsModules=['activation_patch','profile','sae_train','sae_import'].includes(s.kind);
      const routes=[];
      if((needsModules&&!s.modules.length)||force)routes.push('/modules');
      if(force)routes.push('/resources');
      if(['sae_train','sae_import','semantic_validate'].includes(s.kind)||force)routes.push('/sae');
      for(const route of routes){
        try{const result=await api(route);if(route==='/modules'){s.modules=result.modules;if(!s.modules.some(m=>m.name===s.fields.module))s.fields.module=s.modules.find(m=>m.type==='Linear')?.name||s.modules[0]?.name||'';}
          if(route==='/resources')s.resource=result;
          if(route==='/sae'){s.artifacts=result.artifacts;if(!s.fields.artifact)s.fields.artifact=s.artifacts[0]?.id||'';}}
        catch(error){s.error=error.message;}
      }
    }
    if(jobs.busy||s.jobs.some(j=>!s.seen.has(j.id)))schedulePoll(100);
  }
  async function submit(kind='run'){
    if(s.pending)return;const reason=blockedReason(kind==='runtime_check'?kind:s.kind);if(reason){s.error=reason;render();return;}s.pending=true;s.error='';
    const session=state.server.session_id;
    try{
      const f=s.fields;let payload,jobKind=['sae_evaluate','runtime_check'].includes(kind)?kind:s.kind;
      if(jobKind==='runtime_check')payload={};
      if(jobKind==='multiple_choice')payload={dataset:f.choiceDataset,split:f.split,normalization:f.choiceNormalization,bootstrap_samples:Number(f.bootstrap),seed:1729};
      if(jobKind==='campaign')payload={plan:f.campaignPlan};
      if(jobKind==='replication')payload={plan:f.replicationPlan};
      if(jobKind==='semantic_validate')payload={artifact_id:f.artifact,examples:parsed('semanticExamples'),feature_index:Number(f.feature),hypothesis:f.hypothesis,threshold:f.semanticThreshold.trim()?Number(f.semanticThreshold):null,injection:f.semanticInjection.trim()?Number(f.semanticInjection):null,max_delta_l2:Number(f.maxDelta),permutation_samples:Number(f.permutations),seed:1729};
      if(jobKind==='framework_alignment')payload={examples:parsed('alignmentExamples'),profiles:f.alignmentProfiles==='both'?['raw','legacy_centered']:[f.alignmentProfiles],prepend_bos:true};
      if(jobKind==='sae_import')payload={source_path:f.saeSource,module:f.module,source_url:f.saeSourceURL,source_revision:f.saeRevision,license_id:f.saeLicense,probe_prompt:f.clean};
      if(jobKind==='benchmark')payload={dataset:f.dataset,split:f.split,max_new_tokens:Number(f.maxTokens),stop:f.stopMode==='newline'?['\n']:[],prompt_format:evaluationUI.inputSpec(f),bootstrap_samples:Number(f.bootstrap),seed:1729};
      if(jobKind==='evaluation_suite')payload={suite:f.suite,bootstrap_samples:Number(f.bootstrap),seed:1729};
      if(jobKind==='guarded_optimize'){payload=proposalPayload();proposalInputCheck(payload);}
      if(jobKind==='activation_patch')payload={clean_prompt:f.clean,corrupted_prompt:f.corrupt,target:f.target,module:f.module,features:f.features.trim()?arrayNumbers(f.features):null};
      if(jobKind==='profile')payload={module:f.module,examples:parsed('profile'),top_k:6};
      if(jobKind==='sae_train')payload={module:f.module,train_examples:parsed('saeTrain'),holdout_examples:parsed('saeHoldout'),n_features:Number(f.saeFeatures),steps:Number(f.saeSteps),l1:0.01,seed:1729};
      if(jobKind==='sae_evaluate')payload={artifact_id:f.artifact,examples:parsed('saeHoldout'),feature_index:Number(f.feature),feature_scale:Number(f.featureScale)};
      if(jobKind==='certificate')payload={prompt:f.clean,coordinates:parsed('certificateCoordinates'),epsilon:Number(f.epsilon)};
      if(jobKind==='directional'){if(!state.selection&&!f.coordinates.trim())throw new Error('Select a weight coordinate.');payload={examples:parsed('targets'),tensor:state.tensor,coordinates:f.coordinates.trim()?parsed('coordinates'):[{indices:state.selection.indices,direction:1}],step_size:Number(f.step),probe_size:Number(f.probe)};}
      const signature=formSignature(jobKind);
      const draft=jobKind==='guarded_optimize'?Object.fromEntries(proposalFields.map(key=>[key,f[key]])):null;
      const revision=state.server.model.revision;
      const submitButton=document.querySelector('[data-research-form="run"] button[type=submit]');
      if(kind==='run'&&submitButton){submitButton.disabled=true;submitButton.textContent='Submitting…';}
      const job=await api('/jobs',{kind:jobKind,payload,session_id:session,revision});
      if(state.server.session_id!==session)return;
      if(signature!==undefined)s.submittedSignatures[job.id]=signature;
      if(draft)s.submittedDrafts[job.id]={tensor:payload.tensor,fields:draft};
      const key=jobKind==='sae_evaluate'?(s.artifacts.find(a=>a.id===payload.artifact_id)?.manifest?.schema==='nwl-external-sae-v1'?'sae_import':'sae_train'):jobKind;
      delete s.openedResults[key];
      s.jobs.unshift(job);
      toast('Added the experiment to the job queue.');
      schedulePoll(100);
    }catch(error){
      if(state.server.session_id===session){s.error=error.message;toast(error.message,true);}
    }finally{
      s.pending=false;
      if(visible()){
        render();
        if(s.error)document.querySelector('#research-error')?.focus();
      }
    }
  }
  async function handleAction(button){
    try{
      const action=button.dataset.action;
      if(state.busy&&action!=='research-cancel')return;
      if(action==='research-kind'){s.kind=button.dataset.kind;if(['benchmark','evaluation_suite','multiple_choice'].includes(s.kind))s.compareKind=s.kind;s.validation=null;s.error='';render();await runAction('Preparing the selected tool…',async()=>{if(s.kind==='guarded_optimize')await prepareTensor();await load();render();});}
      if(action==='research-check-runtime')await submit('runtime_check');
      if(action==='research-dismiss-error'){s.error='';render();}
      if(action==='research-review-inputs')await runAction('Reading the recorded experiment inputs…',async()=>{
        const envelope=s.results[s.kind],id=envelope?.result?.experiment_id;
        const unavailable='The recorded inputs are unavailable in this workspace. This page cannot review or apply this saved proposal.';
        if(!/^[a-f0-9]{32}$/.test(id))throw new Error(unavailable);
        const record=await api('/experiments/'+id);
        if(record.id!==id||record.session_id!==envelope.session_id||record.model_revision!==envelope.model_revision||
           record.kind!==envelope.kind||envelope.session_id!==state.server.session_id)throw new Error(unavailable);
        s.savedInputs[envelope.id]=record.inputs;render();
      });
      if(action==='research-acknowledge-proposal'){const envelope=s.results[s.kind];if(!s.savedInputs[envelope?.id])throw new Error('Load and review the saved inputs first.');s.reviewedJobs[envelope.id]=formSignature(envelope.kind);render();}
      if(action==='research-add-example'||action==='research-remove-example'){
        const key=button.dataset.set,rows=parsed(key);
        const adding=action==='research-add-example';
        const index=adding?rows.length:Number(button.dataset.index);
        if(adding)rows.push(sample('','',key));else rows.splice(index,1);
        s.fields[key]=encode(rows);
        render();
        document.querySelector(`[data-example-set="${key}"][data-example-index="${Math.min(index,rows.length-1)}"][data-example-field="prompt"]`)?.focus();
      }
      if(action.startsWith('research-suite-')){s.fields.suite=evaluationUI.editSuite(s.fields.suite,action,button.dataset);s.validation=null;render();}
      if(action.startsWith('research-choice-')){const rows=readRows('choiceDataset').rows,index=Number(button.dataset.index);if(action==='research-choice-add-question'){let id=rows.length+1;while(rows.some(row=>row.id==='question-'+id))id++;rows.push({id:'question-'+id,prompt:'',choices:['',''],answer:null,split:'holdout'});}if(action==='research-choice-remove-question')rows.splice(index,1);if(action==='research-choice-add-option'&&rows[index].choices.length<8)rows[index].choices.push('');if(action==='research-choice-remove-option'&&rows[index].choices.length>2){rows[index].choices.pop();if(rows[index].answer>=rows[index].choices.length)rows[index].answer=null;}writeRows('choiceDataset',rows);s.validation=null;render();}
      if(action==='research-add-dataset'||action==='research-remove-dataset'){const rows=readRows('dataset').rows;if(action==='research-add-dataset'){let id=rows.length+1;while(rows.some(row=>row.id==='example-'+id))id++;rows.push({id:'example-'+id,prompt:'',target:'',split:'holdout'});}else rows.splice(Number(button.dataset.index),1);writeRows('dataset',rows);s.validation=null;render();}
      if(action==='research-load')await runAction('Reading module and resource information…',async()=>{await load(true);render();});
      if(action==='research-validate'){const request=validationRequest(),signature=encode(request),checked=await api(request.route,request.body);if(signature!==encode(validationRequest()))return;s.validation=checked;render();toast('Data split and overlap checks passed.');}
      if(action==='research-toggle-jobs'){s.showAllJobs=!s.showAllJobs;paintJobs();}
      if(action==='research-refresh-jobs'){s.pollFailures=0;await poll();}
      if(action==='research-cancel'){
        const id=button.dataset.id;
        if(s.cancelling.has(id))return;
        s.cancelling.add(id);
        button.disabled=true;
        button.textContent='Requesting…';
        paintJobs();
        try{
          const job=await api('/jobs/'+id+'/cancel',{});
          if(job.session_id!==state.server.session_id)return;
          s.jobs=s.jobs.map(other=>other.id===id?job:other);
          if(state.tab==='start')render();
          paintJobs();
          toast(job.status==='cancelled'?'Removed the job from the queue.':job.status==='running'?'Cancellation requested. Waiting for temporary changes to be restored.':'The job has already finished.');
          schedulePoll(100);
        }finally{s.cancelling.delete(id);paintJobs();}
      }
      if(action==='research-result'){
        const session=state.server.session_id;
        const job=await api('/jobs/'+button.dataset.id);
        if(job.session_id!==session||state.server.session_id!==session)return;
        if(job.kind==='atlas'){await openAtlas(job);return;}
        if(job.kind==='influence'){openInfluence(job);return;}
        s.kind=resultKey(job);
        s.results[s.kind]=job;
        s.openedResults[s.kind]=job.id;
        s.error='';
        if(job.kind==='runtime_check')state.tab='start';
        else if(s.kind==='guarded_optimize')state.tab='edit';
        else if(['benchmark','evaluation_suite','multiple_choice'].includes(s.kind)){state.tab='compare';s.compareKind=s.kind;}
        else state.tab='research';
        render();
        const heading=document.querySelector('#research-result-heading, .execution-check h2');
        heading?.focus({preventScroll:true});
        heading?.scrollIntoView?.({block:'start'});
      }
      if(action==='research-restore-settings'){
        const envelope=s.results[s.kind];
        if(!envelope||staleModel(envelope)||envelope.result?.applied)return;
        if(s.kind==='campaign')s.fields.campaignPlan=s.submittedSignatures[envelope.id];
        else{
          const draft=s.submittedDrafts[envelope.id];
          if(!draft)return;
          if(draft.tensor!==state.tensor)throw new Error(`Select the measured tensor ${draft.tensor} before restoring these examples and limits.`);
          Object.assign(s.fields,draft.fields);
        }
        render();
        document.querySelector('#research-result-heading')?.focus({preventScroll:true});
        toast('Restored the measured inputs.');
      }
      if(action==='research-download-suite'){
        const blob=new Blob([s.fields.suite+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');
        link.href=url;link.download='nwl-task-suite.json';document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
      }
      if(action==='research-download'){
        const evidence=s.results[s.kind];if(!evidence)throw new Error('No job details are available.');
        const blob=new Blob([encode(evidence)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');
        link.href=url;link.download=`nwl-${s.kind}-${evidence.id}.json`;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
      }
      if(action==='research-apply')await runAction('Applying the validated proposal…',async()=>{const r=s.results[s.kind]?.result;if(!r?.accepted)throw new Error('No validated edit proposal is available.');if(needsSavedReview())throw new Error('Review the recorded inputs before applying this saved proposal.');if(changedSettings())throw new Error('The form differs from the measured proposal. Restore the measured settings or run a new experiment.');const outcome=await api('/proposals/apply',{experiment_id:r.experiment_id});r.applied=true;state.server.model=outcome.model;toast(outcome.journal_warning?'The edit was applied, but experiment journal persistence could not be confirmed. Export the patch to keep a copy.':'Applied the validated proposal. Evaluate cumulative effects on independent data.',Boolean(outcome.journal_warning));try{await refreshAfterEdit();}catch(error){render();throw new Error('The edit was applied, but the display could not be refreshed. Reconnect. '+error.message);}});
    }catch(error){s.error=error.message;render();toast(error.message,true);}
  }
  function validationRequest(){const route=s.kind==='replication'?'/replications/validate':s.kind==='campaign'?'/campaigns/validate':s.kind==='evaluation_suite'?'/evaluation-suite/validate':s.kind==='multiple_choice'?'/datasets/validate-choices':'/datasets/validate';const body=s.kind==='replication'?{plan:s.fields.replicationPlan}:s.kind==='campaign'?{plan:s.fields.campaignPlan}:s.kind==='evaluation_suite'?{suite:s.fields.suite}:{dataset:s.kind==='multiple_choice'?s.fields.choiceDataset:s.fields.dataset};return {route,body};}
  function input(event){
    const el=event.target;
    try{
    if(el.dataset.researchField){s.fields[el.dataset.researchField]=el.value;if(['dataset','suite','choiceDataset','campaignPlan','replicationPlan'].includes(el.dataset.researchField))s.validation=null;if(el.dataset.researchField==='promptMode'&&el.value==='raw'){s.fields.promptSystem='';s.fields.promptTemplate='';s.fields.promptThinking='';}}
    if(el.dataset.exampleSet){const key=el.dataset.exampleSet,rows=parsed(key);rows[Number(el.dataset.exampleIndex)][el.dataset.exampleField]=el.value;s.fields[key]=encode(rows);const rawField=document.querySelector(`[data-research-field="${key}"]`);if(rawField)rawField.value=s.fields[key];}
    if(el.dataset.datasetField){const rows=readRows('dataset').rows;const row=rows[Number(el.dataset.datasetIndex)],field=el.dataset.datasetField;if(field==='answer')evaluationUI.updateAnswer(row,Number(el.dataset.datasetAnswerIndex),el.value);else row[field]=el.value;writeRows('dataset',rows);s.validation=null;const rawField=document.querySelector('[data-research-field="dataset"]');if(rawField)rawField.value=s.fields.dataset;}
    if(el.dataset.choiceField){const rows=readRows('choiceDataset').rows,row=rows[Number(el.dataset.choiceIndex)],field=el.dataset.choiceField;if(field==='choice')row.choices[Number(el.dataset.choiceOption)]=el.value;else row[field]=field==='answer'?(el.value===''?null:Number(el.value)):el.value;writeRows('choiceDataset',rows);s.validation=null;const rawField=document.querySelector('[data-research-field=choiceDataset]');if(rawField)rawField.value=s.fields.choiceDataset;}
    if(el.dataset.suiteField||el.dataset.suiteFormat||el.dataset.suiteExample||el.dataset.suiteCase||el.dataset.suiteSampling){s.fields.suite=evaluationUI.changeSuite(s.fields.suite,el);s.validation=null;s.error='';const rawField=document.querySelector('[data-research-field=suite]');if(rawField)rawField.value=s.fields.suite;}
    if(!s.validation)document.querySelector('[data-validation-status]')?.remove();
    refreshProposalState();
    }catch(error){s.error=error.message||'The JSON editor contains invalid data. Correct it before editing individual examples.';if(el.dataset.suiteField||el.dataset.suiteFormat||el.dataset.suiteExample||el.dataset.suiteCase||el.dataset.suiteSampling)render();}
  }
  async function change(event){input(event);if(['dataset','suite','choiceDataset','targets','preserve','holdout','promptMode'].includes(event.target.dataset.researchField)||event.target.dataset.suiteFormat==='mode'||event.target.dataset.suiteField||event.target.dataset.suiteExample==='split'||event.target.dataset.suiteExample==='id'||event.target.dataset.suiteCase||event.target.dataset.suiteSampling){render();return;}const key={'research-suite-file':'suite','research-dataset-file':'dataset','research-choice-file':'choiceDataset','research-campaign-file':'campaignPlan','research-replication-file':'replicationPlan'}[event.target.id];if(!key)return;const file=event.target.files?.[0];if(!file)return;try{const limit=key==='campaignPlan'?262144:2*1024*1024;if(file.size>limit)throw new Error(key==='campaignPlan'?'Plan files must be at most 256 KiB.':'Input files must be at most 2 MiB.');s.fields[key]=await file.text();s.validation=null;render();}catch(error){toast(error.message,true);}}
  function reset(){clearTimeout(s.timer);s.error='';s.kind='benchmark';s.compareKind='benchmark';s.refreshPending=false;s.artifactsPending=false;s.submittedSignatures={};s.submittedDrafts={};s.reviewedJobs={};s.savedInputs={};configureModel();s.pollFailures=0;s.showAllJobs=false;s.openedResults={};s.results={};s.jobs=[];s.modules=[];s.artifacts=[];s.resource=null;s.fields.artifact='';s.seen.clear();s.cancelling.clear();}
  function select(kind){s.kind=kind;if(['benchmark','evaluation_suite','multiple_choice'].includes(kind))s.compareKind=kind;s.error='';s.validation=null;}
  function selectCompare(){select(s.compareKind);}
  window.addEventListener('pagehide',()=>clearTimeout(s.timer));
  async function traceInfluence(kind,report,index) {
    const candidate=report.discovery.candidates[index];
    const examples=report.examples.map((row,i)=>sample(report.prompt_manifest.examples[i].rendered_prompt,row.target,row.group));
    const target=report.discovery_example_indices[candidate.example_index];
    return traceExamples(kind,candidate.module,examples,target,report.examples);
  }
  async function traceExamples(kind,module,examples,target,splits=null) {
    select(kind==='patch'?'activation_patch':'sae_train');
    await load();
    if(!s.modules.some(m=>m.name===module)) throw new Error('This module is unavailable for activation analysis.');
    s.fields.module=module;
    if(kind==='patch') {
      s.fields.clean=examples[target].prompt;
      s.fields.corrupt=examples.find((_,i)=>i!==target)?.prompt||'';
      s.fields.target=examples[target].target;
      s.fields.features='';
    }else{
      s.fields.saeTrain=encode(examples.filter((_,i)=>!splits||splits[i].split==='discover'));
      s.fields.saeHoldout=encode(examples.filter((_,i)=>splits?.[i].split==='holdout'));
    }
  }
  return {traceInfluence,traceExamples,view,load,submit,handleAction,input,change,reset,select,selectCompare,checkView,configureModel};
};
