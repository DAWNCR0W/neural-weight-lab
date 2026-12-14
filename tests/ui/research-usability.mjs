/** Research controls keep the draft through outages and use the measured inputs on request. */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {Window} from 'happy-dom';

const window=new Window();
const {document}=window;
for(const filename of ['workflows.js','research-examples.js','evaluation-ui.js','research.js']){
  const url=new URL(`../../neural_weight_lab/static/${filename}`,import.meta.url);
  window.eval(await fs.readFile(url,'utf8'));
}

const state={
  tab:'edit',
  server:{session_id:'session',model:{revision:3},runtime:{available:true,demo:true}},
  compatibility:{resources:{limits:{gradient_tensor_elements:100}}},
  tensor:'head.weight',
  tensors:[{name:'head.weight',editable:true,count:64}]
};
const esc=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const select=selector=>document.querySelector(selector);
const targetInput='[data-example-set=targets][data-example-field=prompt]';
const activeJob={kind:'guarded_optimize',id:'proposal',session_id:'session',model_revision:3,
  status:'queued',created_at:'2026-12-14T10:00:00Z'};
const result={
  tensor:'head.weight',accepted:true,applied:false,changes:[{indices:[0,0],old_value:1,new_value:1.01}],
  target_report:{change:0.002},
  preserve_report:{worst_example_change:-0.0002,worst_group_change:0.0001},
  holdout_report:{worst_example_change:-0.0003,worst_group_change:-0.0002},holdout_evaluated:true,
  thresholds:{min_target_gain:0,max_preserve_drop:0.001,max_holdout_drop:0.001}
};
let job=activeJob;
let offline=true;
let payload;
const api=async(path,body)=>{
  if(path==='/jobs'&&body){payload=body.payload;return job;}
  if(path==='/jobs'){
    if(offline)throw new Error('Connection interrupted');
    return {jobs:[job],busy:job.status==='queued'};
  }
  if(path==='/jobs/proposal')return {...job,result};
  throw new Error(`Unexpected request ${path}`);
};
const render=()=>{document.body.innerHTML=research.view(state.tab);};
const research=window.NWLResearch({api,state,esc,number:String,toast(){},render,
  tensorChoices:()=>({items:state.tensors}),tensorSearchControl:()=>'',tensorChoiceSummary:()=>''});
const input=(selector,value)=>{
  const target=select(selector);
  target.value=value;
  research.input({target});
};
const click=selector=>{
  const control=select(selector);
  assert.ok(control,`Missing control ${selector}`);
  return research.handleAction(control);
};
const waitFor=async(selector)=>{
  for(let attempt=0;attempt<100;attempt++){
    if(select(selector))return;
    await new Promise(resolve=>setTimeout(resolve,10));
  }
  assert.fail(`Timed out waiting for ${selector}`);
};

try{
  research.select('guarded_optimize');
  render();
  input(targetInput,'good');
  await research.submit();
  assert.equal(payload,undefined);
  assert.match(select('#research-error').textContent,/repeats the prompt from/);
  assert.equal(document.activeElement.id,'research-error');
  input(targetInput,'Measured prompt');
  await research.submit();
  assert.equal(payload.target_examples[0].target,' world');
  await waitFor('[data-action=research-refresh-jobs]');
  input(targetInput,'Draft after submission');
  const draft=select(targetInput);
  draft.focus();
  offline=false;
  job={...job,status:'succeeded'};
  await click('[data-action=research-refresh-jobs]');
  assert.equal(document.activeElement,draft);
  assert.equal(draft.value,'Draft after submission');
  assert.equal(select('[data-action=research-refresh-jobs]'),null);
  assert.ok(select('.proposal-measurements'));
  assert.equal(select('[data-action=research-apply]').disabled,true);
  await click('#research-run-status [data-action=research-result]');
  assert.equal(state.tab,'edit');
  assert.equal(document.activeElement.id,'research-result-heading');
  await click('[data-action=research-restore-settings]');
  assert.equal(select(targetInput).value,'Measured prompt');
  assert.equal(select('[data-action=research-apply]').disabled,false);
  console.log('Research draft recovery, focused result navigation, and measured inputs passed.');
}finally{
  window.dispatchEvent(new window.Event('pagehide'));
  await window.happyDOM.close();
}
