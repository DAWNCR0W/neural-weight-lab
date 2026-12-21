import {loadLocales} from './i18n-loader.mjs';
/** Expert selection and reviewed manual changes against the actual local server. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import fs from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Window } from 'happy-dom';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const temporary = await fs.mkdtemp(path.join(os.tmpdir(), 'nwl-manual-ui-'));
const models = path.join(temporary, 'models');
const python = process.env.NWL_TEST_PYTHON || 'python';
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
let server, window, logs = '', spawnError;
const checks = [], requests = [], previews = [], applies = [], confirmations = [], errors = [], expectedFailures = [], pageErrors = [];
let deferPreview = false, releasePreview, deferApply = false, releaseApply;

async function runPython(args) {
  const child = spawn(python, args, {cwd:root, env:process.env, stdio:['ignore','pipe','pipe']});
  let output = '';
  child.stdout.on('data', bytes => { output += bytes; });
  child.stderr.on('data', bytes => { output += bytes; });
  const [code] = await once(child, 'exit');
  assert.equal(code, 0, output);
}
async function hashes(directory) {
  const result = {};
  for (const entry of await fs.readdir(directory, {withFileTypes:true})) {
    const filename = path.join(directory, entry.name);
    if (entry.isDirectory()) Object.assign(result, await hashes(filename));
    else result[filename] = createHash('sha256').update(await fs.readFile(filename)).digest('hex');
  }
  return result;
}
async function waitUntil(predicate, label, timeout = 90000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (spawnError) throw spawnError;
    assert.equal(errors.length, 0, errors.join('\n'));
    if (await predicate()) return;
    if (server?.exitCode !== null && server?.exitCode !== undefined) throw new Error(logs);
    await delay(20);
  }
  throw new Error(`Timed out: ${label}\n${logs}\n${window?.document.body.textContent}`);
}
const $ = selector => window.document.querySelector(selector);
function click(selector) {
  const element = $(selector);assert.ok(element, `Missing ${selector}`);assert.notEqual(element.disabled, true);
  for (let details = element.closest('details'); details; details = details.parentElement?.closest('details')) details.open = true;
  element.click();
}
function input(selector, value) {
  const element = $(selector);assert.ok(element, `Missing ${selector}`);
  element.value = String(value);element.dispatchEvent(new window.Event('input', {bubbles:true}));
}
function change(selector, value) {
  const element = $(selector);assert.ok(element, `Missing ${selector}`);
  element.value = String(value);element.dispatchEvent(new window.Event('change', {bubbles:true}));
}
const idle = () => waitUntil(() => $('#busy-overlay')?.hidden === true, 'UI action');
async function submit(selector) {
  $(selector).dispatchEvent(new window.Event('submit', {bubbles:true,cancelable:true}));
  await idle();
}
function dismissErrors() {
  if ($('[data-action="dismiss-error"]')) click('[data-action="dismiss-error"]');
  for (const button of window.document.querySelectorAll('[aria-label="Dismiss notification"]')) button.click();
}

try {
  await fs.mkdir(models, {recursive:true});
  await runPython([path.join(root, 'tests/ui/make_expert_model.py'), path.join(models, 'native-qwen3')]);
  await runPython(['-c', `
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
sys.path.insert(0, 'tests')
from expert_fixtures import write_expert_checkpoint
base = Path(sys.argv[1])
write_expert_checkpoint(base / 'shared-qwen2', family='qwen2_moe')
write_expert_checkpoint(base / 'fused-qwen3', family='qwen3_moe', fused=True)
empty = base / 'empty-tensor'
empty.mkdir()
save_file({'empty.weight':np.empty((0,4),dtype=np.float32)},str(empty/'model.safetensors'))
indexed = base / 'indexed-tensor'
indexed.mkdir()
values = np.arange(3*7*20,dtype=np.float64).reshape(3,7,20) / 137
save_file({'coordinates.weight':values},str(indexed/'model.safetensors'))
many = base / 'many-tensors'
many.mkdir()
save_file({f'blocks.{index:03d}.weight':np.full((2,2),index+1,dtype=np.float32) for index in range(450)},str(many/'model.safetensors'))
p = base / 'large-expert'
p.mkdir()
h, width = 2048, 2049
config = dict(model_type='mixtral',hidden_size=h,intermediate_size=width,num_hidden_layers=2,num_local_experts=1,num_experts_per_tok=1,num_attention_heads=2,num_key_value_heads=1,vocab_size=8,max_position_embeddings=64)
(p / 'config.json').write_text(json.dumps(config))
up = np.ones((width,h),dtype=np.float32)
down = np.ones((h,width),dtype=np.float32)
tensors = {'model.norm.weight':np.ones(h,dtype=np.float32)}
for layer in range(2):
    prefix = f'model.layers.{layer}.block_sparse_moe'
    tensors.update({prefix+'.gate.weight':np.ones((1,h),dtype=np.float32),prefix+'.experts.0.w1.weight':up,prefix+'.experts.0.w3.weight':up,prefix+'.experts.0.w2.weight':down})
save_file(tensors,str(p/'model.safetensors'))
`, models]);
  const probe = net.createServer();probe.listen(0, '127.0.0.1');await once(probe, 'listening');
  const port = probe.address().port;await new Promise(resolve => probe.close(resolve));
  const origin = `http://127.0.0.1:${port}`;
  const summaryFailure=path.join(temporary,'fail-next-summary');
  // A one-shot filesystem marker faults an actual backend summary read, never an HTTP response.
  const serveWithSummaryFault=`
import sys
from pathlib import Path
from neural_weight_lab.cli import main
from neural_weight_lab.tensors import TensorWorkspace
marker = Path(sys.argv.pop(1))
original_summary = TensorWorkspace.summary
def summary(workspace):
    if marker.exists():
        marker.unlink()
        raise ValueError('Injected one-shot summary read failure.')
    return original_summary(workspace)
TensorWorkspace.summary = summary
main()
`;
  server = spawn(python, ['-c',serveWithSummaryFault,summaryFailure,'serve','--models-dir',models,'--workspace',path.join(temporary,'workspace'),'--port',String(port),'--demo'], {cwd:root,env:process.env,stdio:['ignore','pipe','pipe']});
  server.stdout.on('data', bytes => { logs = (logs + bytes).slice(-14000); });
  server.stderr.on('data', bytes => { logs = (logs + bytes).slice(-14000); });
  server.on('error', error => { spawnError = error; });
  await waitUntil(async () => {try{return (await fetch(origin+'/api/state')).ok;}catch{return false;}}, 'server startup');
  const api = async (route, data) => {
    const options = data === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json','X-NWL-Token':(await (await fetch(origin+'/api/state')).json()).token},body:JSON.stringify(data)};
    const response = await fetch(origin+'/api'+route, options);assert.ok(response.ok, await response.clone().text());return response.json();
  };
  const originalHashes = await hashes(models);
  window = new Window({url:origin,settings:{disableCSSFileLoading:true,disableJavaScriptFileLoading:true}});
  window.addEventListener('error', event => pageErrors.push(event.message));
  window.confirm = message => {confirmations.push(message);return true;};
  window.fetch = async (url, options={}) => {
    const endpoint = new URL(url, origin);
    const request = {method:options.method||'GET',path:endpoint.pathname,query:endpoint.search,payload:options.body?JSON.parse(options.body):null};
    requests.push(request);
    const response = await fetch(endpoint, options);
    if (!response.ok) {
      const key = `${request.method} ${request.path} ${response.status}`;
      const index = expectedFailures.indexOf(key);
      if (index >= 0) expectedFailures.splice(index,1);else errors.push(`${key}: ${await response.clone().text()}`);
    }
    if (response.ok && endpoint.pathname === '/api/weight-preview') previews.push(await response.clone().json());
    if (response.ok && endpoint.pathname === '/api/weight-apply') applies.push(await response.clone().json());
    // Delay delivery of a real response to verify that changed drafts cannot receive an old preview.
    if (deferPreview && endpoint.pathname === '/api/weight-preview') {deferPreview=false;await new Promise(resolve => {releasePreview=resolve;});}
    // The server has applied the edit; another tab may reopen the checkpoint before this tab refreshes.
    if (deferApply && endpoint.pathname === '/api/weight-apply') {deferApply=false;await new Promise(resolve => {releaseApply=resolve;});}
    return response;
  };
  window.document.write((await fs.readFile(path.join(root,'neural_weight_lab/static/index.html'),'utf8')).replace(/<script[^>]*>[\s\S]*?<\/script>/g,''));
  await loadLocales(window, path.join(root, 'neural_weight_lab/static'));
  for (const filename of ['workflows.js','research-examples.js','evaluation-ui.js','research.js','influence.js','atlas-analysis.js','atlas.js','studio-trials.js','studio.js','library.js','convert.js','assistant.js','routes.js','finder.js','app.js']) window.eval(await fs.readFile(path.join(root,'neural_weight_lab/static',filename),'utf8'));
  await waitUntil(() => $('.task-grid'), 'workspace');
  click('[data-tab="explorer"]');await idle();
  assert.equal($('#expert-layer'),null);
  assert.match($('#expert-browser').textContent,/dense|no.*expert/i);
  assert.ok($('[data-tensor-picker]'));
  assert.equal($('[data-disclosure="advanced-weight-tools"]').open,false);
  assert.ok($('.manual-matrix').compareDocumentPosition($('.manual-controls')) & window.Node.DOCUMENT_POSITION_FOLLOWING);
  assert.match($('.compare-scope-note').textContent,/all current edits/);
  checks.push('dense checkpoint allows matrix inspection before the scoped controls');

  const initial = await api('/state');
  await submit('[data-form="weight-preview"]');
  const firstPreview = previews.at(-1);
  assert.ok(firstPreview.count < firstPreview.component_values);
  assert.equal(firstPreview.request.operation,'scale');assert.equal(firstPreview.request.value,1.05);
  assert.equal((await api('/state')).model.revision,initial.model.revision);
  assert.equal((await api('/patch')).edits.length,0);
  assert.equal($('.preview-table tbody tr').children[2].textContent,String(firstPreview.samples[0].after));
  assert.match($('.weight-preview').textContent,new RegExp(`${firstPreview.changed} of ${firstPreview.count}`));
  click('[data-mode="numeric"]');
  assert.ok($('.weight-preview'),'Display changes preserve a still-current preview');
  input('[data-manual-field="percent"]','10');
  assert.equal($('[data-action="weight-apply"]'),null);
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('real storage-rounded preview preserves weights and invalidates immediately when its draft changes');

  click('[data-action="manual-percent"][data-percent="-10"]');
  await submit('[data-form="weight-preview"]');
  click('[data-action="cell"][data-row="0"][data-col="1"]');
  assert.equal($('[data-manual-field="percent"]').value,'-10','Inspecting a cell must preserve the chosen window change');
  assert.equal($('[data-scope="window"]').getAttribute('aria-pressed'),'true');
  assert.ok(!$('.weight-preview'));
  await submit('[data-form="weight-preview"]');
  assert.equal(previews.at(-1).request.value,0.9);
  checks.push('selecting a cell preserves the chosen window percentage and scope while invalidating its preview');

  click('[data-action="manual-scope"][data-scope="cell"]');
  input('[data-manual-field="cellValue"]','0.123456789123');
  await submit('[data-form="weight-preview"]');
  click('[data-action="cell"][data-row="0"][data-col="2"]');
  const nextCell=await api('/tensor?'+new URLSearchParams({name:firstPreview.tensor,row:0,col:2,rows:1,cols:1}));
  assert.equal($('[data-scope="cell"]').getAttribute('aria-pressed'),'true');
  assert.equal($('[data-manual-field="cellValue"]').value,String(nextCell.values[0][0]));
  assert.ok(!$('.weight-preview'));
  await submit('[data-form="weight-preview"]');
  assert.deepEqual(previews.at(-1).request.indices,[0,2]);
  assert.equal(previews.at(-1).request.value,nextCell.values[0][0]);
  click('[data-action="manual-scope"][data-scope="window"]');
  assert.equal($('[data-manual-field="percent"]').value,'-10');
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('selecting another weight keeps cell scope but replaces its requested value and target without mutating weights');

  deferPreview=true;
  $('[data-form="weight-preview"]').dispatchEvent(new window.Event('submit',{bubbles:true,cancelable:true}));
  await waitUntil(() => releasePreview, 'deferred actual preview');
  input('[data-manual-field="percent"]','-5');releasePreview();releasePreview=null;await idle();
  assert.equal($('.weight-preview'),null);
  assert.equal((await api('/state')).model.revision,initial.model.revision);
  checks.push('a late actual preview response cannot attach to a newer draft');

  click('[data-action="cell"][data-row="0"][data-col="1"]');
  click('[data-action="manual-scope"][data-scope="cell"]');
  input('[data-manual-field="cellValue"]','0.123456789123');
  await submit('[data-form="weight-preview"]');
  const cellPreview=previews.at(-1);
  assert.equal(cellPreview.scope,'cell');assert.equal(cellPreview.count,1);
  assert.notEqual(cellPreview.samples[0].requested,cellPreview.samples[0].after);
  click('[data-action="weight-apply"]');await idle();
  const appliedRequest=requests.findLast(request=>request.path==='/api/weight-apply').payload;
  assert.deepEqual(appliedRequest,{...cellPreview.request,preview_id:cellPreview.preview_id});
  const stored=await api('/tensor?'+new URLSearchParams({name:cellPreview.tensor,row:0,col:1,rows:1,cols:1}));
  assert.equal(stored.values[0][0],cellPreview.samples[0].after);
  assert.equal((await api('/patch')).edits.length,1);
  assert.match($('.manual-applied').textContent,/Applied 1 stored value changes/);
  click('.manual-applied [data-action="undo"]');await idle();
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('reviewed single-cell request applies its exact previewed stored value and undo restores the overlay');

  async function openCheckpoint(name) {
    click('[data-tab="start"]');await idle();input('[data-field="relativePath"]',name);await submit('[data-form="open-path"]');
    click('[data-tab="explorer"]');await idle();
  }

  await openCheckpoint('native-qwen3');
  await submit('[data-form="weight-preview"]');
  const summaryPreview=previews.at(-1),summaryStart=requests.length;
  await fs.writeFile(summaryFailure,'fail once');
  click('[data-action="weight-apply"]');await idle();
  const summaryApply=applies.at(-1);
  assert.equal(summaryApply.state_refresh_required,true);assert.equal(summaryApply.model,null);
  assert.equal(summaryApply.session_id,summaryPreview.session_id);
  assert.equal(summaryApply.revision,summaryPreview.revision+1);
  assert.equal($('.manual-applied').dataset.sessionId,summaryApply.session_id);
  assert.equal($('.manual-applied').dataset.revision,String(summaryApply.revision));
  assert.match($('.manual-applied').textContent,/Change applied/);
  assert.ok($('.manual-applied').textContent.includes(summaryApply.warning));
  assert.ok(!$('.workspace-error'));assert.ok(!$('[data-action="weight-apply"]'));
  assert.ok(!$('[data-action="refresh-manual-applied"]'));
  assert.equal($('.head-actions [data-action="undo"]').disabled,true);
  assert.equal(requests.slice(summaryStart).filter(request=>request.path==='/api/weight-apply').length,1);
  assert.equal(requests.slice(summaryStart).filter(request=>request.path==='/api/state').length,0);
  assert.equal((await api('/patch')).edits.length,summaryApply.changes);
  checks.push('a real post-commit summary failure retains the successful Apply acknowledgment and reopen warning without retrying');

  await openCheckpoint('native-qwen3');
  assert.match(confirmations.at(-1),/discards the applied changes/);
  await submit('[data-form="weight-preview"]');
  const refreshPreview=previews.at(-1),refreshStart=requests.length;
  deferApply=true;click('[data-action="weight-apply"]');
  await waitUntil(() => releaseApply,'successful apply before a failed state refresh');
  await fs.writeFile(summaryFailure,'fail once');
  expectedFailures.push('GET /api/state 400');
  releaseApply();releaseApply=null;await idle();
  const refreshApply=applies.at(-1);
  assert.equal(refreshApply.state_refresh_required,undefined);assert.ok(refreshApply.model);
  assert.equal($('.manual-applied').dataset.sessionId,refreshPreview.session_id);
  assert.equal($('.manual-applied').dataset.revision,String(refreshApply.revision));
  assert.match($('.manual-applied').textContent,/Change applied.*current weights could not be read/s);
  assert.ok(!$('.workspace-error'));assert.ok(!$('[data-action="weight-apply"]'));
  const acknowledgedPatch=await api('/patch');
  click('[data-action="refresh-manual-applied"]');await idle();
  assert.match($('.manual-applied').textContent,new RegExp(`Applied ${refreshApply.changes} stored value changes`));
  assert.equal($('.head-actions [data-action="undo"]').disabled,false);
  assert.equal(requests.slice(refreshStart).filter(request=>request.path==='/api/weight-apply').length,1);
  const afterReadRetry=await api('/patch');
  assert.equal(afterReadRetry.revision,acknowledgedPatch.revision);
  assert.deepEqual(afterReadRetry.edits,acknowledgedPatch.edits);
  checks.push('a failed follow-up read cannot turn successful Apply into failure, and read retry never repeats the mutation');

  await openCheckpoint('native-qwen3');
  dismissErrors();await submit('[data-form="weight-preview"]');
  const delayedApply=previews.at(-1);
  assert.equal(delayedApply.revision,0);
  deferApply=true;click('[data-action="weight-apply"]');
  await waitUntil(() => releaseApply,'deferred actual apply response');
  const appliedBeforeRefresh=await api('/state');
  assert.equal(appliedBeforeRefresh.session_id,delayedApply.session_id);
  assert.equal(appliedBeforeRefresh.model.revision,1);
  const reopened=await api('/open',{path:'native-qwen3'});
  assert.notEqual(reopened.session_id,delayedApply.session_id);
  await api('/edit',{tensor:delayedApply.tensor,indices:[0,0],value:0.75,revision:reopened.model.revision});
  const replacementPatch=await api('/patch');
  assert.equal((await api('/state')).model.revision,1,'The new session deliberately has the same revision as the completed apply');
  releaseApply();releaseApply=null;await idle();
  assert.ok(!$('.manual-applied'),'An old apply cannot offer Undo for a different session with the same revision');
  assert.doesNotMatch($('#toast-region').textContent,/Undo is available/);
  const replacementAfterRefresh=await api('/patch');
  assert.equal(replacementAfterRefresh.revision,replacementPatch.revision);
  assert.deepEqual(replacementAfterRefresh.edits,replacementPatch.edits);
  checks.push('an actual apply followed by same-checkpoint reopening cannot label the new session’s revision as its own change');

  await openCheckpoint('native-qwen3');
  await submit('[data-form="weight-preview"]');
  const undoPreview=previews.at(-1);
  click('[data-action="weight-apply"]');await idle();
  assert.ok($('.manual-applied [data-action="undo"]'));
  const nextSession=await api('/open',{path:'native-qwen3'});
  await api('/edit',{tensor:undoPreview.tensor,indices:[0,0],value:0.625,revision:nextSession.model.revision});
  const beforeStaleSessionUndo=await api('/patch');
  assert.equal(beforeStaleSessionUndo.revision,1);
  expectedFailures.push('POST /api/undo 409');
  click('.manual-applied [data-action="undo"]');await idle();
  assert.deepEqual(requests.findLast(request=>request.path==='/api/undo').payload,{session_id:undoPreview.session_id,revision:1});
  const afterStaleSessionUndo=await api('/patch');
  assert.equal(afterStaleSessionUndo.revision,beforeStaleSessionUndo.revision);
  assert.deepEqual(afterStaleSessionUndo.edits,beforeStaleSessionUndo.edits);
  assert.ok(!$('.manual-applied'));assert.ok($('.workspace-error'));
  dismissErrors();
  assert.equal($('#expert-choice').value,'routed:0','Rejected Undo refreshes the current session’s catalog');
  checks.push('Undo this change sends the original session and refuses to undo an equal revision in a reopened checkpoint');

  await submit('[data-form="weight-preview"]');
  const laterPreview=previews.at(-1);
  click('[data-action="weight-apply"]');await idle();
  const beforeLaterEdit=await api('/state');
  assert.equal(beforeLaterEdit.session_id,laterPreview.session_id);
  await api('/edit',{tensor:laterPreview.tensor,indices:[0,1],value:0.875,revision:beforeLaterEdit.model.revision});
  const beforeStaleRevisionUndo=await api('/patch');
  expectedFailures.push('POST /api/undo 409');
  click('.manual-applied [data-action="undo"]');await idle();
  assert.deepEqual(requests.findLast(request=>request.path==='/api/undo').payload,{session_id:laterPreview.session_id,revision:beforeLaterEdit.model.revision});
  const afterStaleRevisionUndo=await api('/patch');
  assert.equal(afterStaleRevisionUndo.revision,beforeStaleRevisionUndo.revision);
  assert.deepEqual(afterStaleRevisionUndo.edits,beforeStaleRevisionUndo.edits);
  assert.ok(!$('.manual-applied'));assert.ok($('.workspace-error'));dismissErrors();
  click('.head-actions [data-action="undo"]');await idle();
  assert.deepEqual(requests.findLast(request=>request.path==='/api/undo').payload,{session_id:laterPreview.session_id,revision:beforeStaleRevisionUndo.revision});
  const beforeRedo=await api('/state');
  click('.head-actions [data-action="redo"]');await idle();
  assert.deepEqual(requests.findLast(request=>request.path==='/api/redo').payload,{session_id:laterPreview.session_id,revision:beforeRedo.model.revision});
  assert.deepEqual((await api('/patch')).edits,beforeStaleRevisionUndo.edits);
  checks.push('stale Undo cannot remove a later edit in the same session; refreshed general Undo and Redo use current guards');

  await openCheckpoint('native-qwen3');
  assert.equal($('#expert-layer').value,'0');assert.equal($('#expert-choice').value,'routed:0');assert.equal($('#expert-component').value,'down',JSON.stringify({target:$('.manual-target').textContent,tensor:$('[data-tensor-picker]').value,options:[...$('#expert-component').options].map(option=>({value:option.value,selected:option.selected}))}));
  change('#expert-layer','1');await idle();change('#expert-choice','routed:3');await idle();change('#expert-component','up');await idle();
  assert.ok(requests.some(request=>request.path==='/api/experts'&&request.query==='?layer=1'));
  assert.match($('.manual-target').textContent,/Layer 1.*Expert 3.*Input expansion/s);
  await submit('[data-form="weight-preview"]');
  const expertPreview=previews.at(-1);
  assert.equal(expertPreview.tensor,'model.layers.1.mlp.experts.3.up_proj.weight');
  assert.equal(expertPreview.count,256);assert.equal(expertPreview.component_values,1024);
  const otherTensor='model.layers.1.mlp.experts.2.up_proj.weight';
  const otherBefore=await api('/tensor?'+new URLSearchParams({name:otherTensor}));
  click('[data-action="weight-apply"]');await idle();
  const expertPatch=await api('/patch');
  assert.ok(expertPatch.edits.length>0);
  assert.ok(expertPatch.edits.every(edit=>edit.tensor===expertPreview.tensor&&edit.indices[0]<16&&edit.indices[1]<16));
  assert.deepEqual((await api('/tensor?'+new URLSearchParams({name:otherTensor}))).values,otherBefore.values);
  click('[data-action="undo"]');await idle();
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('native Qwen3 layer, expert and component selection changes only the reviewed 256-value window');

  await submit('[data-form="weight-preview"]');
  const layerSelect=$('#expert-layer'),badLayer=window.document.createElement('option');badLayer.value='999';layerSelect.append(badLayer);
  expectedFailures.push('GET /api/experts 400');change('#expert-layer','999');
  assert.equal($('#expert-layer').value,'1','A requested layer is not shown as selected before successful reads');
  await idle();
  assert.equal($('#expert-layer').value,'1');assert.equal($('#expert-choice').value,'routed:3');assert.equal($('#expert-component').value,'up');
  assert.match($('.manual-target').textContent,/Layer 1.*Expert 3.*Input expansion/s);
  assert.equal($('.weight-preview'),null);assert.ok($('.workspace-error'));dismissErrors();
  checks.push('failed real lazy-layer lookup preserves the old catalog, displayed tensor and explicit target');

  await submit('[data-form="weight-preview"]');
  const oldTensor=previews.at(-1).tensor;
  const picker=$('[data-tensor-picker]');const badOption=window.document.createElement('option');badOption.value='missing.weight';picker.append(badOption);
  expectedFailures.push('GET /api/tensor 400');change('[data-tensor-picker]','missing.weight');await idle();
  assert.equal($('#expert-layer').value,'1');assert.equal($('#expert-choice').value,'routed:3');assert.equal($('#expert-component').value,'up');
  assert.match($('.manual-target').textContent,/Layer 1.*Expert 3.*Input expansion/s);
  assert.equal($('.weight-preview'),null);assert.ok($('.workspace-error'));
  dismissErrors();await submit('[data-form="weight-preview"]');assert.equal(previews.at(-1).tensor,oldTensor);
  checks.push('failed actual tensor read keeps the expert selection and mutation target aligned');

  const stale=previews.at(-1);
  await api('/edit',{tensor:stale.tensor,indices:[0,0],value:0.25,revision:stale.revision});
  expectedFailures.push('POST /api/weight-apply 400');click('[data-action="weight-apply"]');await idle();
  assert.equal($('.weight-preview'),null);assert.ok($('.workspace-error'));
  assert.equal((await api('/patch')).edits.length,1);
  dismissErrors();await submit('[data-form="weight-preview"]');
  assert.equal(previews.at(-1).revision,(await api('/state')).model.revision);
  click('[data-action="undo"]');await idle();
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('stale apply is rejected without hidden changes and refreshes the revision for a new preview');

  await submit('[data-form="weight-preview"]');
  await api('/open',{path:'shared-qwen2'});
  expectedFailures.push('POST /api/weight-apply 400');click('[data-action="weight-apply"]');await idle();
  assert.equal($('.weight-preview'),null);assert.ok($('.workspace-error'));
  assert.equal($('#expert-layer').value,'0');assert.equal($('#expert-component').value,'down');
  dismissErrors();change('#expert-choice','shared');await idle();
  assert.match($('.manual-target').textContent,/Shared expert.*Output weights/s);
  await submit('[data-form="weight-preview"]');
  assert.equal(previews.at(-1).tensor,'model.layers.0.mlp.shared_expert.down_proj.weight');
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('session rejection replaces the old target with the current catalog and shared experts map to their own output tensor');

  await openCheckpoint('fused-qwen3');
  assert.equal($('#expert-layer'),null);assert.ok($('[data-tensor-picker]'));
  assert.match($('#expert-browser').textContent,/unsupported|fused|stacked/i);
  assert.equal($('.weight-preview'),null);
  checks.push('unsupported fused storage has no guessed expert selectors or carried preview');

  await openCheckpoint('empty-tensor');
  assert.ok($('.empty-weight-view'));assert.equal($('.manual-controls'),null);assert.equal($('[data-action="manual-scope"]'),null);
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('actual empty tensors keep browsing available without invalid edit or cell controls');

  const largeStart=requests.length;
  await openCheckpoint('large-expert');
  const largeTensor=$('[data-tensor-picker]').value;
  assert.match(largeTensor,/experts\.0\.w2\.weight/);
  click('[data-tab="edit"]');await idle();
  assert.equal($('[data-edit-tensor]').value,largeTensor);
  assert.match($('.research-selection').textContent,/Keeping Layer 0.*Expert 0.*Output weights/s);
  assert.match($('.research-selection').textContent,/exceeds.*gradient limit/s);
  assert.equal($('[data-research-form="run"] button[type="submit"]').disabled,true);
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('oversized expert selection remains explicit and cannot silently jump to a smaller norm tensor');

  click('[data-tab="explorer"]');await idle();
  const uncachedTensor='model.layers.1.block_sparse_moe.experts.0.w2.weight';
  change('[data-tensor-picker]',uncachedTensor);await idle();
  assert.equal($('#expert-layer').value,'','Raw tensors from an uncached layer remain generic');
  assert.equal(requests.slice(largeStart).some(request=>request.path==='/api/experts'&&request.query==='?layer=1'),false);
  click('[data-tab="edit"]');await idle();
  assert.equal($('[data-edit-tensor]').value,uncachedTensor);
  assert.match($('.research-selection').textContent,/Keeping model\.layers\.1\.block_sparse_moe\.experts\.0\.w2\.weight/);
  assert.equal($('[data-research-form="run"] button[type="submit"]').disabled,true);
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('a raw oversized expert from an uncached layer stays selected instead of switching to a small norm');

  await openCheckpoint('many-tensors');
  click('[data-action="manual-percent"][data-percent="-10"]');
  deferPreview=true;
  $('[data-form="weight-preview"]').dispatchEvent(new window.Event('submit',{bubbles:true,cancelable:true}));
  await waitUntil(() => releasePreview,'deferred preview before selecting an equal-valued cell');
  click('[data-action="cell"][data-row="0"][data-col="1"]');
  assert.equal($('[data-manual-field="percent"]').value,'-10');
  releasePreview();releasePreview=null;await idle();
  assert.ok(!$('.weight-preview'));
  checks.push('a late window preview stays invalid after selecting another coordinate with the same stored value');

  assert.equal($('[data-disclosure="sidebar-tensors"]').open,false);
  assert.equal(window.document.querySelectorAll('.tensor-item').length,200);
  assert.equal($('[data-tensor-picker]').options.length,200);
  assert.match($('#expert-browser .tensor-match-count').textContent,/Showing 200 of 450 tensors/);
  const initialRaw=$('[data-tensor-picker]').value;
  $('[data-tensor-query="weights"]').focus();
  input('[data-tensor-query="weights"]','blocks.449');
  assert.equal(window.document.activeElement.id,'weights-tensor-search');
  assert.equal($('[data-tensor-picker]').value,initialRaw,'Searching does not change the selected tensor');
  assert.ok([...$('[data-tensor-picker]').options].some(option=>option.value==='blocks.449.weight'));
  assert.match($('#expert-browser .tensor-match-count').textContent,/1 of 1 matches in 450 tensors/);
  change('[data-tensor-picker]','blocks.449.weight');await idle();
  input('[data-tensor-query="weights"]','');
  assert.equal($('[data-tensor-picker]').value,'blocks.449.weight');
  assert.equal($('[data-tensor-picker]').options.length,200);
  click('[data-mode="heatmap"]');
  assert.equal($('.tensor-item.selected').dataset.name,'blocks.449.weight');
  assert.equal(window.document.querySelectorAll('.tensor-item').length,200);
  await submit('[data-form="weight-preview"]');
  assert.equal(previews.at(-1).tensor,'blocks.449.weight');
  click('[data-action="weight-apply"]');await idle();
  const rawPatch=await api('/patch');assert.equal(rawPatch.edits.length,4);
  assert.ok(rawPatch.edits.every(edit=>edit.tensor==='blocks.449.weight'));
  click('[data-action="undo"]');await idle();assert.equal((await api('/patch')).edits.length,0);
  checks.push('450 real tensors render at most 200 choices while main-page search finds and edits a hidden target');

  click('[data-tab="edit"]');await idle();
  assert.equal($('[data-edit-tensor]').options.length,200);
  assert.equal($('[data-edit-tensor]').value,'blocks.449.weight');
  $('[data-tensor-query="edit"]').focus();input('[data-tensor-query="edit"]','blocks.398');
  assert.equal(window.document.activeElement.id,'edit-tensor-search');
  assert.equal($('[data-edit-tensor]').value,'blocks.449.weight');
  assert.ok([...$('[data-edit-tensor]').options].some(option=>option.value==='blocks.398.weight'));
  change('[data-edit-tensor]','blocks.398.weight');await idle();
  input('[data-tensor-query="edit"]','no-such-tensor');
  assert.equal($('[data-edit-tensor]').value,'blocks.398.weight');
  assert.equal($('[data-edit-tensor]').options.length,1);
  assert.match($('.research-selection .tensor-match-count').textContent,/0 of 0 matches in 450 tensors.*Current selection/s);
  input('[data-tensor-query="edit"]','');
  assert.equal($('[data-edit-tensor]').options.length,200);
  assert.equal($('[data-edit-tensor]').value,'blocks.398.weight');
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('Guided edit uses the same bounded full-metadata search and keeps its explicit target through empty results');

  await openCheckpoint('indexed-tensor');
  const addressForm = '[data-weight-coordinate]';
  const address = '#weight-coordinate';
  const weightReads = () => requests.filter(request => request.path === '/api/tensor').length;
  const beforeInvalidAddress = weightReads();
  input(address,'3, 3, 18');
  await submit(addressForm);
  assert.equal($(address).getAttribute('aria-invalid'),'true');
  assert.match($('#weight-coordinate-error').textContent,/Index 1 must be between 0 and 2/);
  assert.equal(weightReads(),beforeInvalidAddress);
  click('[data-mode="numeric"]');
  assert.equal($(address).value,'3, 3, 18');
  assert.equal($(address).getAttribute('aria-invalid'),'true');
  input(address,'W[2, 3, 18]');
  await submit(addressForm);
  let selected = $('.cell.selected');
  assert.equal(window.document.activeElement,selected);
  assert.equal(window.document.querySelectorAll('.cell[tabindex="0"]').length,1);
  const grid = $('.matrix[role="grid"]');
  assert.equal(grid.getAttribute('aria-rowcount'),'22');
  assert.equal(grid.getAttribute('aria-colcount'),'21');
  assert.equal(selected.closest('[role="row"]').getAttribute('aria-rowindex'),'19');
  assert.equal(selected.closest('[role="gridcell"]').getAttribute('aria-colindex'),'20');
  const selectedValue = (await api('/tensor?'+new URLSearchParams({
    name:'coordinates.weight',row:'17',col:'18',rows:'1',cols:'1'
  }))).values[0][0];
  assert.match($('.selected-weight-summary').textContent,/W\[2, 3, 18\]/);
  assert.ok($('.selected-weight-summary').textContent.includes(String(selectedValue)));
  assert.equal(selected.getAttribute('aria-label'),`Weight 2, 3, 18: ${selectedValue}`);
  const pressWeightKey = async (key,modifiers={}) => {
    $('.cell.selected').dispatchEvent(new window.KeyboardEvent('keydown',{key,bubbles:true,cancelable:true,...modifiers}));
    await idle();
    return $('.cell.selected');
  };
  selected = await pressWeightKey('End');
  assert.match(selected.getAttribute('aria-label'),/^Weight 2, 3, 19:/);
  selected = await pressWeightKey('Home');
  assert.match(selected.getAttribute('aria-label'),/^Weight 2, 3, 0:/);
  assert.equal(window.document.activeElement,selected);
  selected = await pressWeightKey('PageUp');
  assert.match(selected.getAttribute('aria-label'),/^Weight 0, 1, 0:/);
  selected = await pressWeightKey('End',{ctrlKey:true});
  assert.match(selected.getAttribute('aria-label'),/^Weight 2, 6, 19:/);
  selected = await pressWeightKey('Home',{metaKey:true});
  assert.match(selected.getAttribute('aria-label'),/^Weight 0, 0, 0:/);
  selected = await pressWeightKey('ArrowRight');
  assert.match(selected.getAttribute('aria-label'),/^Weight 0, 0, 1:/);
  input(address,'0, 0, 15');
  await submit(addressForm);
  selected = await pressWeightKey('ArrowRight');
  assert.match(selected.getAttribute('aria-label'),/^Weight 0, 0, 16:/);
  assert.equal(window.document.activeElement,selected);
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('native rank-three coordinates validate inline, preserve exact values, and support keyboard navigation across real matrix windows');

  assert.equal($('[data-scope="cell"]').getAttribute('aria-pressed'),'true',
    'A direct lookup keeps single-value editing across matrix windows');
  click('[data-action="manual-scope"][data-scope="window"]');
  // A file selection is reversible even before the server receives the patch.
  await submit('[data-form="weight-preview"]');
  click('[data-action="weight-apply"]');await idle();
  const exportedPatch=await api('/patch');
  assert.ok(exportedPatch.edits.length>0);
  click('[data-tab="history"]');await idle();
  assert.match($('.save-state').textContent,/unexported/);
  input('[data-field="exportName"]','reviewed-checkpoint');
  await submit('[data-form="export"]');
  assert.ok($('.export-path')?.textContent.includes('reviewed-checkpoint'));
  assert.match($('.save-state').textContent,/Exported/);
  click('[data-action="undo"]');await idle();
  assert.equal((await api('/patch')).edits.length,0);
  const choosePatch=async()=>{
    const file=$('#patch-file');
    Object.defineProperty(file,'files',{configurable:true,value:[new window.File(
      [JSON.stringify(exportedPatch)],'reviewed.json',{type:'application/json'})]});
    file.dispatchEvent(new window.Event('change',{bubbles:true}));
    await idle();
    assert.ok($('.patch-review')?.textContent.includes('reviewed.json'));
  };
  await choosePatch();
  click('[data-action="cancel-patch"]');
  assert.equal((await api('/patch')).edits.length,0);
  await choosePatch();
  click('[data-action="apply-patch"]');await idle();
  assert.deepEqual((await api('/patch')).edits,exportedPatch.edits);
  assert.match($('.save-state').textContent,/unexported/);
  const beforeStaleExport=await api('/state');
  await api('/undo',{session_id:beforeStaleExport.session_id,revision:beforeStaleExport.model.revision});
  expectedFailures.push('POST /api/export 409');
  input('[data-field="exportName"]','stale-checkpoint');
  await submit('[data-form="export"]');
  assert.ok($('[data-action="reload-workspace"]'));
  assert.ok(!$('.export-path').textContent.includes('stale-checkpoint'));
  assert.equal((await api('/patch')).edits.length,0);
  checks.push('checkpoint export, cancelable patch import, revision badges and stale-tab rejection use the actual server');

  assert.deepEqual(await hashes(models),originalHashes);
  assert.equal(expectedFailures.length,0);assert.equal(errors.length,0);assert.equal(pageErrors.length,0,pageErrors.join('\n'));
  checks.push('all authored and native checkpoint bytes remain identical with no JavaScript errors');
  console.log(JSON.stringify({status:'PASS',checks,pageErrors,scope:'DOM with actual local HTTP responses and SafeTensors edits; no visual or semantic ability claim'},null,2));
} catch(error) {
  console.error(error.stack||error);console.error('Server log tail:\n'+logs);process.exitCode=1;
} finally {
  if(window)await window.happyDOM.close();
  if(server?.exitCode===null){server.kill('SIGTERM');await Promise.race([once(server,'exit'),delay(5000)]);if(server.exitCode===null)server.kill('SIGKILL');}
  await fs.rm(temporary,{recursive:true,force:true});
}
