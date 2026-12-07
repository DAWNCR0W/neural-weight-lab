/* Research protocols use real asynchronous jobs; the original editor stays usable. */
window.NWLResearch = function ({api, state, esc, number, toast, render, refreshAfterEdit, runAction}) {
  const encode = value => JSON.stringify(value, null, 2);
  const sample = (prompt, target, group = 'sample') => ({prompt, target, group});
  const labels = {benchmark:'Independent evaluation',guarded_optimize:'Validated editing',activation_patch:'Activation patching',profile:'Contrastive profile',sae_train:'Sparse features · SAE',directional:'Directional sensitivity',certificate:'Linear circuit bounds'};
  const s = {kind:'benchmark',jobs:[],results:{},modules:[],artifacts:[],resource:null,validation:null,pending:false,timer:null,pollFailures:0,seen:new Set(),
    fields:{dataset:[{id:'edit-1',...sample('hello',' world'),split:'edit'},{id:'validation-1',...sample('good',' morning'),split:'validation'},
      {id:'holdout-1',...sample('the sky is',' blue'),split:'holdout'},{id:'holdout-2',...sample('welcome',' friend'),split:'holdout'}].map(row=>JSON.stringify(row)).join('\n'),
      split:'holdout',maxTokens:'16',bootstrap:'1000',module:'mlp',clean:'hello',corrupt:'jello',target:' world',features:'',
      targets:encode([sample('hello',' world','target')]),preserve:encode([sample('good',' morning','preserve')]),holdout:encode([sample('the sky is',' blue','holdout')]),
      step:'0.01',probe:'0.005',maxParameters:'256',preserveDrop:'0.001',holdoutDrop:'0.001',
      profile:encode([{...sample('hello',' world'),label:1,split:'discovery'},{...sample('1 + 1 =',' 2'),label:0,split:'discovery'},
        {...sample('good',' morning'),label:1,split:'holdout'},{...sample('2 + 2 =',' 4'),label:0,split:'holdout'}]),
      saeTrain:encode([sample('hello',' world'),sample('good',' morning'),sample('1 + 1 =',' 2'),sample('2 + 2 =',' 4')]),
      saeHoldout:encode([sample('the sky is',' blue'),sample('welcome',' friend')]),saeFeatures:'32',saeSteps:'100',artifact:'',feature:'0',featureScale:'0',coordinates:'',certificateCoordinates:'[[0,0],[0,1]]',epsilon:'0.01'}};
  const field = (name,label,{rows,type='text',value,min,max,step}={}) => `<label>${label}${rows?`<textarea data-research-field="${name}" rows="${rows}">${esc(value??s.fields[name])}</textarea>`:`<input data-research-field="${name}" type="${type}" value="${esc(value??s.fields[name])}" ${min!==undefined?`min="${min}"`:''} ${max!==undefined?`max="${max}"`:''} ${step?`step="${step}"`:''}>`}</label>`;
  const jsonField = (name,label) => field(name,label,{rows:7});
  const numeric = (name,label,min=0,max=10000,step='any') => field(name,label,{type:'number',min,max,step});
  const parsed = name => {try{return JSON.parse(s.fields[name]);}catch{throw new Error(`${name}: Enter valid JSON.`);}};
  const arrayNumbers = value => value.trim()?value.split(',').map(x=>{const n=Number(x.trim());if(!Number.isInteger(n)||n<0)throw new Error('Feature index must be a nonnegative integer.');return n;}):null;
  const moduleField = () => `<label>Module to intervene on<select data-research-field="module">${s.modules.map(m=>`<option value="${esc(m.name)}" ${m.name===s.fields.module?'selected':''}>${esc(m.name)} · ${esc(m.type)}</option>`).join('')}</select></label>`;
  const selection = () => `<div class="research-selection"><span>Selected tensor</span><code>${esc(state.tensor||'None')}</code><span>Coordinates</span><code>[${esc(state.selection?.indices?.join(', ')||'')}]</code></div>`;
  const statusLabel = j => ({queued:'Queued',running:j.cancel_requested?'Cancellation requested · waiting for restoration':'Running',succeeded:'Completed',cancelled:'Cancelled',failed:'Failed'})[j.status];
  function jobsView(){return s.jobs.slice(0,8).map(j=>`<div class="research-job" data-job="${esc(j.id)}"><span class="badge ${j.status==='failed'?'warning':j.status==='succeeded'?'accent':'neutral'}">${statusLabel(j)}</span><span>${esc(labels[j.kind]||j.kind)} <small>r${j.model_revision}</small></span>${['queued','running'].includes(j.status)?`<button class="small ghost" data-action="research-cancel" data-id="${esc(j.id)}" ${j.cancel_requested?'disabled':''}>Cancel</button>`:`<button class="small ghost" data-action="research-result" data-id="${esc(j.id)}">Results</button>`}</div>`).join('')||'<p class="caption">Run an experiment to see job status here.</p>';}
  const raw = result => `<details class="json-details"><summary>Full measurements · protocol · scope</summary><pre>${esc(encode(result))}</pre></details>`;
  function metricTable(metrics){return `<div class="table-wrap"><table><thead><tr><th>Metric</th><th class="numeric">Value</th></tr></thead><tbody>${Object.entries(metrics||{}).filter(([,v])=>typeof v==='number'||v===null).map(([k,v])=>`<tr><td>${esc(k)}</td><td class="numeric">${number(v)}</td></tr>`).join('')}</tbody></table></div>`;}
  function resultView(){
    const envelope=s.results[s.kind];if(!envelope)return '<div class="result-placeholder"><h3>Measurements will appear here.</h3><p>Jobs are bound to the current model session and revision.</p></div>';
    if(envelope.error)return `<div class="callout warning"><p>${esc(envelope.error)}</p></div>`;
    const r=envelope.result,stale=envelope.session_id!==state.server.session_id||envelope.model_revision!==state.server.model.revision;
    let html=`<p class="caption">${stale?'Results from an earlier model state · current weights differ.':'Measured on the current model state'} · r${envelope.model_revision}</p>`;
    if(r.warnings?.length)html+=`<div class="callout warning"><div>${r.warnings.map(w=>`<p>${esc(w)}</p>`).join('')}</div></div>`;
    if(r.known_demo_training_overlap?.length)html+=`<p class="info-note">Of the selected examples, ${r.known_demo_training_overlap.length} overlap with training prompts in the demo corpus. These results do not establish independent capability improvement.</p>`;
    if(s.kind==='benchmark'){
      const before=r.baseline?.aggregate||{},after=r.current?.aggregate||{},diff=r.difference?.aggregate||{};
      html+=`<div class="table-wrap"><table><thead><tr><th>Metric</th><th class="numeric">Original</th><th class="numeric">Current</th><th class="numeric">Change</th></tr></thead><tbody>${['exact_match','normalized_exact_match','token_f1','mean_target_logprob'].map(k=>`<tr><td>${esc(k)}</td><td class="numeric">${number(before[k])}</td><td class="numeric">${number(after[k])}</td><td class="numeric">${number(typeof diff[k]==='number'?diff[k]:diff[k]?.mean_delta)}</td></tr>`).join('')}</tbody></table></div><p class="info-note">Accuracy and F1 range from 0 to 1. Log-probability gains and accuracy gains are separate metrics. Full measurements include confidence intervals, changes by group, and regressions.</p>`;
    }else if(s.kind==='guarded_optimize'){
      html+=`<div class="callout ${r.accepted?'neutral':'warning'}"><p>${r.accepted?'The specified target, preservation, and independent validation conditions passed.':`Edit proposal rejected. ${esc(r.rejection_reason||'Preservation conditions did not pass.')}`}</p></div>`;
      html+=metricTable({changed_parameters:r.changes?.length??0,target_gain:r.target_report?.change,worst_preserve_change:r.preserve_report?.worst_example_change,worst_holdout_change:r.holdout_report?.worst_example_change});
      html+=`<button class="primary form-action" data-action="research-apply" ${!r.accepted||stale||r.applied?'disabled':''}>${r.applied?'Applied':stale?'Model changed · new experiment required':'Apply validated edit proposal'}</button>`;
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
    }else if(s.kind==='sae_train'){
      html+=`<div class="callout neutral"><p>Trained and evaluated a sparse autoencoder. Feature indices do not automatically acquire verified meanings.</p></div>${r.artifact_id?`<div class="export-actions"><a class="button-link" href="/api/sae/${esc(r.artifact_id)}/nwl_sae.json" download>Save metadata</a><a class="button-link" href="/api/sae/${esc(r.artifact_id)}/sae.safetensors" download>Save SAE weights</a></div>`:''}`;
      if(r.is_sae_holdout===false)html+=`<p class="info-note">${r.training_overlap_indices?.length||0} evaluation inputs overlap with SAE training inputs. This is not an independent evaluation.</p>`;
      html+=`<h3>${r.is_sae_holdout===false?'Reconstruction metrics · training sample overlap':'Independent reconstruction metrics'}</h3>${metricTable(r.holdout_reconstruction||r.reconstruction)}<h3>Model behavior changes</h3>${metricTable(r.holdout_behavior||r.behavior)}`;
    }
    return html+raw(r);
  }
  function formView(){
    let html='',note='';const f=s.fields;
    if(s.kind==='benchmark'){
      html=`${jsonField('dataset','Dataset · JSON array or JSONL')}<div class="inline-actions"><label class="button-link">Load file<input type="file" id="research-dataset-file" accept=".json,.jsonl,application/json" hidden></label><button type="button" class="small" data-action="research-validate">Check splits and overlap</button></div><div class="form-row"><label>Evaluation split<select data-research-field="split">${['holdout','validation','edit'].map(v=>`<option ${f.split===v?'selected':''}>${v}</option>`).join('')}</select></label>${numeric('maxTokens','Maximum generated tokens',1,128,1)}</div>${numeric('bootstrap','Paired bootstrap samples',100,5000,1)}`;
      if(s.validation)html+=`<div class="callout neutral"><p>Validation complete · data SHA-256 ${esc(s.validation.dataset_sha256?.slice(0,12)||'')}</p></div>`;
      note='Compare the source checkpoint with current cumulative edits on the same data. Demo examples overlap with training prompts. Use separate holdout data for actual research.';
    }else if(s.kind==='guarded_optimize'){
      html=selection()+jsonField('targets','Target examples · JSON')+jsonField('preserve','Preservation examples · JSON')+jsonField('holdout','Holdout examples · JSON')+`<div class="form-row">${numeric('step','Maximum edit step',0.000001,1)}${numeric('maxParameters','Edit coordinate limit',1,4096,1)}</div><div class="form-row">${numeric('preserveDrop','Allowed drop per preservation example',0,100)}${numeric('holdoutDrop','Allowed drop per holdout example',0,100)}</div>`;
      note='Select a candidate by backtracking on preservation examples, then evaluate the holdout once. Repeatedly tuning settings against the same holdout removes its independence. Only passing proposals can be applied.';
    }else if(s.kind==='activation_patch'){
      html=moduleField()+field('clean','Clean input',{rows:2})+field('corrupt','Corrupted input',{rows:2})+field('target','Target text to score')+field('features','Feature coordinates · comma-separated, blank for all');
      note='Copy clean activations to the corrupted input at the last prompt token. Target-token activations are not copied. The API supports explicit token alignment.';
    }else if(s.kind==='profile'){
      html=moduleField()+jsonField('profile','Contrastive data · label 0/1, split discovery/holdout');
      note='Select candidates on discovery data, then measure association and actual ablation effects on holdout data separately. This measures relationships with user labels and does not guarantee semantic decoding.';
    }else if(s.kind==='sae_train'){
      html=moduleField()+jsonField('saeTrain','SAE training examples · JSON')+jsonField('saeHoldout','SAE holdout examples · JSON')+`<div class="form-row">${numeric('saeFeatures','Sparse feature count',2,256,1)}${numeric('saeSteps','Training steps',1,1000,1)}</div>`;
      note='Train a small ReLU SAE on last-prompt-token activations. Measure holdout reconstruction error, sparsity, and model-output changes, and bind the artifact to the model fingerprint and revision.';
    }else if(s.kind==='certificate'){
      html=`<div class="callout neutral"><p>Built-in demo head.weight only · fixed activation at the final linear layer</p></div>`+field('clean','Prompt to observe',{rows:2})+jsonField('certificateCoordinates','Editable [row, column] coordinates · JSON')+numeric('epsilon','Real-valued interval per coordinate ±ε',0,1);
      note='Fix the observed activation and bias, then use exact rational arithmetic to check top-one preservation throughout the weight intervals. This is not general model verification or a proof about floating-point execution.';
    }else if(s.kind==='directional'){
      html=selection()+jsonField('targets','Examples to measure · JSON')+field('coordinates','Coordinate/direction JSON · blank for current cell',{rows:4})+`<div class="form-row">${numeric('step','Measurement step',0.000001,1)}${numeric('probe','Finite-difference probe step',0.000001,1)}</div>`;
      note='Temporarily change selected coordinates to calculate directional sensitivity and curvature. This avoids a full-tensor gradient and rounds changed values to their original dtype.';
    }
    return `<form class="form-stack" data-research-form="run">${html}<button class="primary form-action" type="submit" ${s.pending?'disabled':''}>${s.pending?'Submitting…':'Run experiment'}</button></form><p class="info-note">${note}</p>`;
  }
  function saeEvaluation(){if(s.kind!=='sae_train'||!s.artifacts.length)return '';return `<section class="panel mt"><div class="panel-head"><h2>Intervene with a saved SAE</h2></div><div class="panel-body"><form class="form-stack" data-research-form="sae_evaluate"><label>SAE artifact<select data-research-field="artifact">${s.artifacts.map(a=>`<option value="${esc(a.id)}" ${s.fields.artifact===a.id?'selected':''}>${esc(a.id.slice(0,12))}</option>`).join('')}</select></label><div class="form-row">${numeric('feature','Feature index',0,255,1)}${numeric('featureScale','Feature scale · 0 removes the component',-10,10)}</div><p class="caption">Apply to the holdout examples above. Execution is rejected if the model or revision differs.</p><button type="submit" class="primary">Measure reconstruction and feature intervention</button></form></div></section>`;}
  function view(){return `<div class="research-intro"><span class="badge accent">RESEARCH v0.2</span><p>Use reproducible protocols for data separation and causal interventions.</p><button class="small" data-action="research-load">Refresh modules and resources</button></div><div class="research-tabs" role="tablist" aria-label="Research protocols">${Object.entries(labels).map(([key,label])=>`<button role="tab" aria-selected="${s.kind===key}" class="${s.kind===key?'active':''}" data-action="research-kind" data-kind="${key}">${label}</button>`).join('')}</div><div class="research-layout"><div><section class="panel"><div class="panel-head"><h2>${labels[s.kind]}</h2><span class="badge neutral">r${state.server.model.revision}</span></div><div class="panel-body">${formView()}</div></section>${saeEvaluation()}</div><div class="research-results"><section class="panel"><div class="panel-head"><h2>Experiment jobs</h2><span class="caption">Sequential execution · cancellable</span></div><div class="panel-body" id="research-jobs">${jobsView()}</div><p class="caption research-pad">Cancellation completes after the current operation finishes and temporary changes are restored.</p></section><section class="panel mt"><div class="panel-head"><h2>Measured results</h2></div><div class="panel-body" id="research-result">${resultView()}</div></section>${s.resource?`<details class="panel mt"><summary class="research-pad">Execution resource estimate · memory budget</summary><div class="panel-body">${raw(s.resource)}</div></details>`:''}</div></div>`;}
  async function poll(){
    clearTimeout(s.timer);
    try{
      const response=await api('/jobs');s.jobs=response.jobs.filter(j=>j.session_id===state.server.session_id);
      for(const j of s.jobs){
        if(!['queued','running'].includes(j.status)&&!s.seen.has(j.id)){
          const key=j.kind==='sae_evaluate'?'sae_train':j.kind;
          const existing=s.results[key];
          if(existing?.id===j.id){s.seen.add(j.id);continue;}
          let full;
          try{full=await api('/jobs/'+j.id);}
          catch(error){
            if(error.status!==404)throw error;
            s.seen.add(j.id);s.jobs=s.jobs.filter(job=>job.id!==j.id);continue;
          }
          if(j.status==='succeeded'&&j.kind==='sae_train'){
            s.artifacts=(await api('/sae')).artifacts;s.fields.artifact=full.result.artifact_id;
          }
          if(!existing||existing.created_at<=j.created_at)s.results[key]=full;
          s.seen.add(j.id);
          if(state.tab==='research')render();
        }
      }
      const container=document.querySelector('#research-jobs');if(container)container.innerHTML=jobsView();
      s.pollFailures=0;
      if(response.busy)s.timer=setTimeout(poll,700);
    }catch(error){
      s.pollFailures+=1;
      if(s.pollFailures<=5){
        if(s.pollFailures===1)toast('Job status connection was interrupted; checking again. '+error.message,true);
        s.timer=setTimeout(poll,Math.min(500*2**s.pollFailures,10000));
      }else toast('Could not refresh job status. Check the connection and refresh the page. '+error.message,true);
    }
  }
  async function load(){
    const jobs=await api('/jobs');s.jobs=jobs.jobs.filter(j=>j.session_id===state.server.session_id);
    if(!jobs.busy){
      // Model metadata endpoints share the non-blocking runtime lock. Request
      // them in order so loading this page cannot conflict with itself.
      const results=[];
      for(const route of ['/modules','/resources','/sae']){
        try{results.push({status:'fulfilled',value:await api(route)});}
        catch(reason){results.push({status:'rejected',reason});}
      }
      if(results[0].status==='fulfilled'){s.modules=results[0].value.modules;if(!s.modules.some(m=>m.name===s.fields.module))s.fields.module=s.modules.find(m=>m.type==='Linear')?.name||s.modules[0]?.name||'';}
      if(results[1].status==='fulfilled')s.resource=results[1].value;
      if(results[2].status==='fulfilled'){s.artifacts=results[2].value.artifacts;if(!s.fields.artifact)s.fields.artifact=s.artifacts[0]?.id||'';}
      if(results[0].status==='rejected')toast(results[0].reason.message,true);
    }
    if(jobs.busy)s.timer=setTimeout(poll,300);
  }
  async function submit(kind='run'){
    if(s.pending)return;s.pending=true;
    try{
      const f=s.fields;let payload,jobKind=kind==='sae_evaluate'?kind:s.kind;
      if(jobKind==='benchmark')payload={dataset:f.dataset,split:f.split,max_new_tokens:Number(f.maxTokens),bootstrap_samples:Number(f.bootstrap),seed:1729};
      if(jobKind==='guarded_optimize')payload={target_examples:parsed('targets'),preserve_examples:parsed('preserve'),holdout_examples:parsed('holdout'),tensor:state.tensor,step_size:Number(f.step),max_parameters:Number(f.maxParameters),max_preserve_drop:Number(f.preserveDrop),max_holdout_drop:Number(f.holdoutDrop)};
      if(jobKind==='activation_patch')payload={clean_prompt:f.clean,corrupted_prompt:f.corrupt,target:f.target,module:f.module,features:arrayNumbers(f.features)};
      if(jobKind==='profile')payload={module:f.module,examples:parsed('profile'),top_k:6};
      if(jobKind==='sae_train')payload={module:f.module,train_examples:parsed('saeTrain'),holdout_examples:parsed('saeHoldout'),n_features:Number(f.saeFeatures),steps:Number(f.saeSteps),l1:0.01,seed:1729};
      if(jobKind==='sae_evaluate')payload={artifact_id:f.artifact,examples:parsed('saeHoldout'),feature_index:Number(f.feature),feature_scale:Number(f.featureScale)};
      if(jobKind==='certificate')payload={prompt:f.clean,coordinates:parsed('certificateCoordinates'),epsilon:Number(f.epsilon)};
      if(jobKind==='directional'){if(!state.selection&&!f.coordinates.trim())throw new Error('Select a weight coordinate.');payload={examples:parsed('targets'),tensor:state.tensor,coordinates:f.coordinates.trim()?parsed('coordinates'):[{indices:state.selection.indices,direction:1}],step_size:Number(f.step),probe_size:Number(f.probe)};}
      const job=await api('/jobs',{kind:jobKind,payload,session_id:state.server.session_id,revision:state.server.model.revision});
      s.jobs.unshift(job);render();toast('Added the experiment to the job queue.');s.timer=setTimeout(poll,200);
    }catch(error){toast(error.message,true);}finally{s.pending=false;if(state.tab==='research')render();}
  }
  async function handleAction(button){
    try{
      const action=button.dataset.action;
      if(action==='research-kind'){s.kind=button.dataset.kind;render();}
      if(action==='research-load')await runAction('Reading module and resource information…',async()=>{await load();render();});
      if(action==='research-validate'){s.validation=await api('/datasets/validate',{dataset:s.fields.dataset});render();toast('Data split and overlap checks passed.');}
      if(action==='research-cancel'){await api('/jobs/'+button.dataset.id+'/cancel',{});await poll();}
      if(action==='research-result'){const j=await api('/jobs/'+button.dataset.id);s.kind=j.kind==='sae_evaluate'?'sae_train':j.kind;s.results[s.kind]=j;render();}
      if(action==='research-apply')await runAction('Applying the validated proposal…',async()=>{const r=s.results.guarded_optimize?.result;if(!r?.accepted)throw new Error('No validated edit proposal is available.');const outcome=await api('/proposals/apply',{experiment_id:r.experiment_id});r.applied=true;state.server.model=outcome.model;toast(outcome.journal_warning?'The edit was applied, but experiment journal persistence could not be confirmed. Export the patch to keep a copy.':'Applied the validated proposal. Evaluate cumulative effects on independent data.',Boolean(outcome.journal_warning));try{await refreshAfterEdit();}catch(error){render();throw new Error('The edit was applied, but the display could not be refreshed. Reconnect. '+error.message);}});
    }catch(error){toast(error.message,true);}
  }
  function input(event){const el=event.target;if(el.dataset.researchField){s.fields[el.dataset.researchField]=el.value;if(el.dataset.researchField==='dataset')s.validation=null;}}
  async function change(event){input(event);if(event.target.id!=='research-dataset-file')return;const file=event.target.files?.[0];if(!file)return;try{if(file.size>2*1024*1024)throw new Error('Dataset files must be at most 2 MiB.');s.fields.dataset=await file.text();s.validation=null;render();}catch(error){toast(error.message,true);}}
  function reset(){clearTimeout(s.timer);s.pollFailures=0;s.results={};s.jobs=[];s.modules=[];s.artifacts=[];s.resource=null;s.fields.artifact='';s.seen.clear();}
  return {view,load,submit,handleAction,input,change,reset};
};
