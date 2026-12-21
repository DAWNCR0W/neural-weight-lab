import {loadLocales} from './i18n-loader.mjs';
/**
 * DOM integration test against the actual FastAPI + PyTorch implementation.
 * Starts a temporary local server and trains its deterministic offline demo.
 * Does not mock API responses, compare screenshots, or claim browser rendering QA.
 */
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
import { checkAtlas, checkPreciseAtlas } from './atlas-smoke.mjs';
import { checkExact } from './exact-smoke.mjs';
import { checkAssistant } from './assistant-smoke.mjs';
import { checkStudio } from './studio-smoke.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const staticRoot = path.join(repoRoot, 'neural_weight_lab/static');
const temporaryRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'nwl-ui-'));
const modelsRoot = path.join(temporaryRoot, 'models');
const workspaceRoot = path.join(temporaryRoot, 'workspace');
const python = process.env.NWL_TEST_PYTHON || 'python';
const portProbe = net.createServer();
portProbe.listen(0, '127.0.0.1');
await once(portProbe, 'listening');
const port = portProbe.address().port;
await new Promise(resolve => portProbe.close(resolve));
const origin = `http://127.0.0.1:${port}`;
const server = spawn(python, ['-m', 'neural_weight_lab', 'serve', '--models-dir', modelsRoot,
  '--workspace', workspaceRoot, '--port', String(port), '--demo'], {
  cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'], env: process.env,
});
let logs = '';
let spawnError;
server.stdout.on('data', bytes => { logs = (logs + bytes).slice(-12000); });
server.stderr.on('data', bytes => { logs = (logs + bytes).slice(-12000); });
server.on('error', error => { spawnError = error; logs += `\n${error.message}`; });
let window;
const checks = [];
const uiHttpErrors = [];
const expectedHttpFailures=[];
const observedExpectedFailures=[];
const uiRequests = [];
const jobSnapshots=[];
const pollingMetadataConflicts=[];
const directMetadataConflicts=[];
const atlasReadConflicts=new Set();
const studioResponses = [];
let pollingStateRefreshes=0;
let deferModelCheck=false,releaseModelCheckResponse;
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function waitUntil(predicate, label, timeout = 90000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (spawnError) throw new Error(`Could not start ${python}: ${spawnError.message}`);
    if (uiHttpErrors.length) throw new Error('UI HTTP failure: ' + uiHttpErrors.join('\n'));
    if (await predicate()) return;
    if (server.exitCode !== null) throw new Error(`Server exited (${server.exitCode}):\n${logs}`);
    await delay(25);
  }
  throw new Error(`Timed out: ${label}\n${logs}\n${window?.document.querySelector('#toast-region')?.textContent || ''}`);
}
async function api(route) {
  // Direct test observations can race the product's real metadata refresh.
  // Retry only this documented read lock, never an arbitrary 409 or a write.
  const retryableRead=route==='/state'||route==='/sae'||route==='/atlas'||route.startsWith('/atlas/'),deadline=Date.now()+5000;
  let conflict=null;
  for(let attempt=1;attempt<=101;attempt++) {
    const response=await fetch(origin+'/api'+route);
    if(response.ok) {
      const result=await response.json();
      if(conflict) {
        const session=route==='/state'?result.session_id:(await api('/session')).session_id;
        assert.equal(session,conflict.session_id,'A retried read must resolve in the same model session');
        conflict.resolvedAtAttempt=attempt;
        if(route==='/state')conflict.resolvedRevision=result.model?.revision??null;
      }
      return result;
    }
    const body=await response.text();
    let detail;try{detail=JSON.parse(body).detail;}catch{}
    const locked=retryableRead&&response.status===409&&detail==='An experiment is using the model. Job status and cancellation remain available.';
    assert.ok(locked&&Date.now()<deadline&&attempt<101,`HTTP ${response.status}: ${route}; ${locked?'read lock did not resolve within the 5-second retry budget':body}`);
    if(!conflict) {
      conflict={route,session_id:(await api('/session')).session_id,attempts:0,resolvedAtAttempt:null};
      directMetadataConflicts.push(conflict);
    }
    conflict.attempts++;
    await delay(50);
  }
  assert.fail('Read-only metadata retry budget exhausted');
}
async function sourceHashes(directory) {
  const result = {};
  for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
    const absolute = path.join(directory, entry.name);
    if (entry.isDirectory()) Object.assign(result, await sourceHashes(absolute));
    else if (entry.name.endsWith('.safetensors')) result[absolute] = createHash('sha256').update(await fs.readFile(absolute)).digest('hex');
  }
  return result;
}
const $ = selector => window.document.querySelector(selector);
function click(selector) {
  const element = $(selector);
  assert.ok(element, `Missing UI element: ${selector}`);
  assert.notEqual(element.disabled, true, `Disabled UI action: ${selector}`);
  let disclosure=element.closest('details');while(disclosure){disclosure.open=true;disclosure=disclosure.parentElement?.closest('details');}
  element.click();
}
function input(selector, value) {
  const element = $(selector); assert.ok(element, `Missing input: ${selector}`);
  element.value = String(value);
  element.dispatchEvent(new window.Event('input', { bubbles: true }));
}
const idle = () => waitUntil(() => $('#busy-overlay')?.hidden === true, 'UI action completion');
async function submit(selector) {
  assert.ok($(selector), `Missing form: ${selector}`);
  $(selector).dispatchEvent(new window.Event('submit', { bubbles: true, cancelable: true }));
  await idle();
  assert.equal(window.document.querySelectorAll('.toast.error').length, 0,
    'UI action failed: ' + $('#toast-region').textContent);
}
async function latest(kind) {
  const records = (await api('/experiments')).experiments;
  const matching = records.filter(record => record.kind === kind)
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
  assert.ok(matching.length, `No persisted ${kind} experiment`);
  return matching[0];
}
try {
  await waitUntil(async () => {
    try { return (await fetch(origin + '/api/state')).ok; } catch { return false; }
  }, 'server startup');
  const initial = await api('/state');
  assert.equal(initial.model.revision, 0);
  assert.equal(initial.runtime.available, true);
  const originals = await sourceHashes(modelsRoot);
  assert.ok(Object.keys(originals).length, 'No actual SafeTensors model found');
  const originalPatch = await api('/patch');
  assert.equal(originalPatch.edits.length, 0);

  window = new Window({ url: origin, settings: {
    disableCSSFileLoading: true, disableJavaScriptFileLoading: true,
  } });
  const pageErrors = [];
  window.addEventListener('error', event => pageErrors.push(event.message));
  // Only adapt relative URLs to Node fetch. Every response comes from the real server.
  window.fetch = async (url, options = {}) => {
    const endpoint = new URL(url, origin);
    uiRequests.push({ method: options.method || 'GET', path: endpoint.pathname,
      ...(endpoint.pathname.endsWith('/validations') ? { query: Object.fromEntries(endpoint.searchParams) } : {}),
      ...(endpoint.pathname==='/api/transform'?{payload:JSON.parse(options.body)}:{}) });
    const response = await fetch(endpoint, options);
    if (response.ok && endpoint.pathname.startsWith('/api/studio/')) {
      const result=endpoint.pathname==='/api/studio/sweep'
        ?(await response.clone().text()).trim().split('\n').map(line=>JSON.parse(line))
        :await response.clone().json();
      studioResponses.push({ path: endpoint.pathname, result });
    }
    if (response.ok && (!options.method || options.method === 'GET')) atlasReadConflicts.delete(endpoint.pathname + endpoint.search);
    if(response.ok&&endpoint.pathname==='/api/jobs'&&(!options.method||options.method==='GET'))jobSnapshots.push(await response.clone().json());
    if(response.ok&&endpoint.pathname==='/api/state'&&pollingStateRefreshes>0)for(const conflict of pollingMetadataConflicts)if(conflict.resolvedAtRequest===null)conflict.resolvedAtRequest=uiRequests.length;
    if (!response.ok){
      const key=`${options.method||'GET'} ${endpoint.pathname} ${response.status}`,index=expectedHttpFailures.indexOf(key);
      const body=await response.clone().text();
      if(index>=0){expectedHttpFailures.splice(index,1);observedExpectedFailures.push(key);}
      else if(response.status===409&&endpoint.pathname==='/api/state'&&pollingStateRefreshes>0&&body.includes('An experiment is using the model.'))pollingMetadataConflicts.push({request:uiRequests.length,path:endpoint.pathname,status:409,resolvedAtRequest:null});
      else if (response.status === 409 && (!options.method || options.method === 'GET')
          && /^\/api\/(?:atlas|exact)(?:\/|$)/.test(endpoint.pathname)
          && body.includes('An experiment is using the model. Job status and cancellation remain available.')) {
        atlasReadConflicts.add(endpoint.pathname + endpoint.search);
      }
      else uiHttpErrors.push(`${options.method || 'GET'} ${url}: ${response.status} ${body}`);
    }
    if(deferModelCheck&&endpoint.pathname==='/api/models/check'){deferModelCheck=false;await new Promise(resolve=>{releaseModelCheckResponse=resolve;});}
    return response;
  };
  const downloads = [];
  window.URL.createObjectURL = blob => { downloads.push({ blob }); return `${origin}/test-download/${downloads.length}`; };
  window.URL.revokeObjectURL = () => {};
  window.HTMLAnchorElement.prototype.click = function () {
    if (this.download) downloads.at(-1).filename = this.download;
  };
  const html = (await fs.readFile(path.join(staticRoot, 'index.html'), 'utf8'))
    .replace(/<script[^>]*>[\s\S]*?<\/script>/g, '');
  window.document.write(html);
  await loadLocales(window, staticRoot);
  window.eval(await fs.readFile(path.join(staticRoot, 'workflows.js'), 'utf8'));
  const eligibility=window.NWLWorkflow;
  const metadata=[{name:'token_embedding',count:136000000,editable:true},{name:'output_norm',count:896,editable:true},{name:'mask',count:1,editable:false}];
  assert.equal(eligibility.chooseGradientTensor(metadata,'token_embedding',4194304).name,'output_norm');
  assert.equal(eligibility.gradientEligibility(metadata[0],4194304).eligible,false);
  assert.equal(eligibility.gradientEligibility(metadata[2],4194304).eligible,false);
  assert.equal(eligibility.chooseGradientTensor(metadata,'token_embedding',10),null);
  checks.push('metadata-only tensor selection excludes oversized and read-only tensors without model allocation');
  window.eval(await fs.readFile(path.join(staticRoot, 'research-examples.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'evaluation-ui.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'research.js'), 'utf8'));
  // Trace the actual polling refresh callback without changing request or response content.
  const researchFactory=window.NWLResearch;
  window.NWLResearch=options=>researchFactory({...options,refreshState:async()=>{
    pollingStateRefreshes++;
    try{return await options.refreshState();}finally{pollingStateRefreshes--;}
  }});
  window.eval(await fs.readFile(path.join(staticRoot, 'influence.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'atlas-analysis.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'exact.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'atlas.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'studio-trials.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'studio.js'), 'utf8'));
  for (const script of ['library.js','convert.js','assistant.js','routes.js','finder.js','app.js']) window.eval(await fs.readFile(path.join(staticRoot, script), 'utf8'));
  await waitUntil(() => $('.task-grid'), 'task-oriented workspace start');
  assert.ok($('.readiness-card'));
  assert.equal(window.document.querySelectorAll('.task-card').length,4);
  assert.equal($('.tensor-navigation').classList.contains('collapsed'),true);
  assert.equal($('.tool-picker'),null);
  checks.push('task-oriented start, model readiness, and progressively disclosed controls');
  click('[data-action=research-check-runtime]');
  let executionJob;
  await waitUntil(async()=>{const jobs=(await api('/jobs')).jobs.filter(job=>job.kind==='runtime_check');if(!jobs.length)return false;executionJob=jobs[0];if(executionJob.status==='failed')throw new Error(executionJob.error);return executionJob.status==='succeeded';},'actual execution check');
  const execution=(await api('/jobs/'+executionJob.id)).result;
  assert.equal(execution.execution_check.status,'passed');
  assert.equal(execution.execution_check.finite_logits,true);
  await waitUntil(()=>$('.execution-check')?.textContent.includes('finite outputs'),'execution check result scope');
  assert.equal((await api('/state')).model.revision,0);
  checks.push('asynchronous exact model load and finite forward check with honest scope');
  click('[data-tab=explorer]');await idle();
  await waitUntil(() => $('.matrix'), 'actual tensor rendering');
  assert.ok($('.model-summary'));
  const tensor = $('.tensor-item.selected').dataset.name;
  const viewRoute = '/tensor?' + new URLSearchParams({ name: tensor, row: 0, col: 0, rows: 16, cols: 16 });
  const original = Number($('[data-form=edit] input').value);
  assert.equal(original, (await api(viewRoute)).values[0][0]);
  assert.equal($('.cell.selected').getAttribute('aria-pressed'), 'true');
  $('.cell.selected').focus();
  $('.cell.selected').dispatchEvent(new window.KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));
  assert.equal($('.cell.selected').dataset.col,'1');
  assert.equal(window.document.activeElement,$('.cell.selected'));
  $('.cell.selected').dispatchEvent(new window.KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true}));
  assert.equal($('.cell.selected').dataset.col,'0');
  assert.equal(window.document.querySelectorAll('.cell[tabindex="0"]').length,1);
  checks.push('keyboard weight selection uses one tab stop and preserves focused coordinates');
  assert.ok($('[data-mode=heatmap]').getAttribute('aria-label'));
  checks.push('renders real weights, selected state, accessible controls');

  input('[data-form=window] [name=row]','999999');
  expectedHttpFailures.push('GET /api/tensor 400');
  $('[data-form=window]').dispatchEvent(new window.Event('submit',{bubbles:true,cancelable:true}));
  await idle();
  assert.ok($('.workspace-error').textContent.includes('outside the tensor'));
  assert.equal($('.cell.selected').getAttribute('aria-label'),`Weight 0, 0: ${original}`);
  assert.equal($('.tensor-item.selected').dataset.name,tensor);
  assert.equal(Number($('[data-form=edit] input').value),original);
  assert.equal($('[data-form=window] [name=row]').value,'999999','Keep the invalid draft editable without relabeling the displayed window');
  for(const toast of window.document.querySelectorAll('.toast.error'))toast.remove();
  click('[data-action=dismiss-error]');
  input('[data-form=transform] input',1);
  await submit('[data-form=transform]');
  const afterFailedWindow=uiRequests.findLast(request=>request.path==='/api/transform').payload;
  assert.equal(afterFailedWindow.row,0);
  assert.equal(afterFailedWindow.col,0);
  assert.equal(afterFailedWindow.tensor,tensor);
  assert.equal((await api('/state')).model.revision,0,'A scale-one check must not add an edit');
  assert.equal($('[data-form=window] [name=row]').value,'0');
  const missingTensorButton=window.document.querySelector('.tensor-item:not(.selected)');
  missingTensorButton.dataset.name='missing-ui-test-tensor';
  expectedHttpFailures.push('GET /api/tensor 400');
  missingTensorButton.click();await idle();
  assert.ok($('.workspace-error').textContent.includes('Unknown tensor'));
  assert.equal($('.tensor-item.selected').dataset.name,tensor);
  assert.equal(Number($('[data-form=edit] input').value),original);
  for(const toast of window.document.querySelectorAll('.toast.error'))toast.remove();
  click('[data-action=dismiss-error]');
  checks.push('failed real tensor reads keep visible coordinates and later transform targets aligned without hidden mutations');

  input('[data-form=edit] input', '1.234');
  input('[data-form=window] [name=row]', '1');
  input('[data-form=window] [name=col]', '2');
  const transformOperation=$('[data-form=transform] select');
  transformOperation.value='add';transformOperation.dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-form=transform] input', '0.25');
  $('[data-form=transform] input').focus();
  click('[data-mode=numeric]');
  assert.equal($('[data-form=edit] input').value,'1.234');
  assert.equal($('[data-form=window] [name=row]').value,'1');
  assert.equal($('[data-form=window] [name=col]').value,'2');
  assert.equal($('[data-form=transform] select').value,'add');
  assert.equal($('[data-form=transform] input').value,'0.25');
  assert.equal(window.document.activeElement,$('[data-form=transform] input'),'Same-named edit and transform inputs must keep separate focus identities');
  input('[data-form=edit] input','');
  click('[data-mode=heatmap]');
  assert.equal($('[data-form=edit] input').value,'','An empty in-progress draft must not silently become the stored value');
  assert.equal((await api('/state')).model.revision,0,'Drafts do not change checkpoint values');
  checks.push('weight, window and transform drafts survive display redraws with distinct focus and no applied edits');

  input('[data-form=edit] input','1.234');
  click('[data-action=cell][data-row="0"][data-col="1"]');
  assert.equal(Number($('[data-form=edit] input').value),(await api(viewRoute)).values[0][1]);
  click('[data-action=cell][data-row="0"][data-col="0"]');
  assert.equal(Number($('[data-form=edit] input').value),original,'A draft must not follow a different selected coordinate');
  const nextTensor=window.document.querySelector('.tensor-item:not(.selected)').dataset.name;
  click(`[data-action=tensor][data-name="${nextTensor}"]`);await idle();
  assert.equal($('[data-form=window] [name=row]').value,'0');
  assert.equal($('[data-form=transform] select').value,'scale');
  assert.equal($('[data-form=transform] input').value,'1.1');
  click(`[data-action=tensor][data-name="${tensor}"]`);await idle();
  assert.equal(Number($('[data-form=edit] input').value),original);
  checks.push('drafts reset when a coordinate or tensor changes and never transfer to another edit target');

  input('[data-form=edit] input', original + 0.1);
  await submit('[data-form=edit]');
  const editedValue = Number($('[data-form=edit] input').value);
  assert.equal(editedValue, Math.fround(original + 0.1));
  assert.equal((await api(viewRoute)).values[0][0], editedValue);
  assert.equal((await api('/state')).model.revision, 1);
  assert.equal((await api('/patch')).edits.length, 1);
  assert.ok($('.cell.changed'));
  assert.equal($('[data-form=transform] select').value,'scale');
  assert.equal($('[data-form=window] [name=row]').value,'0');
  click('[data-action=undo]'); await idle();
  assert.equal((await api('/state')).model.revision, 2);
  assert.equal((await api(viewRoute)).values[0][0], original);
  assert.equal((await api('/patch')).edits.length, 0);
  click('[data-action=redo]'); await idle();
  assert.equal((await api('/state')).model.revision, 3);
  assert.equal((await api(viewRoute)).values[0][0], editedValue);
  checks.push('exact dtype-rounded edit, backend revision, undo/redo, patch overlay');

  click('[data-action=analyze-selection]'); await idle();
  const analysisPrompt=$('[data-field=prompt]');
  analysisPrompt.focus();analysisPrompt.setSelectionRange(1,3);
  click('[data-action=analysis-tab][data-kind=sensitivity]');
  assert.equal(window.document.activeElement,$('[data-field=prompt]'));
  assert.equal(window.document.activeElement.selectionStart,1);
  assert.equal(window.document.activeElement.selectionEnd,3);
  checks.push('ordinary model input fields preserve focus and cursor selection across redraws');
  await submit('[data-form=analysis]');
  const sensitivity = (await latest('sensitivity')).result;
  assert.ok(Number.isFinite(sensitivity.gradient));
  assert.ok(Math.abs(sensitivity.predicted_change - sensitivity.gradient * sensitivity.effective_delta) < 1e-10);
  assert.ok(Math.abs(sensitivity.actual_change - (sensitivity.edited_score - sensitivity.baseline_score)) < 1e-10);
  assert.equal((await api('/state')).model.revision, 3, 'Analysis must not commit edits');
  assert.equal((await api(viewRoute)).values[0][0], editedValue, 'Temporary intervention not restored');
  assert.ok($('.comparison-chart'));
  checks.push('real autograd/finite intervention and automatic restoration');

  click('[data-kind=evaluate]'); await submit('[data-form=analysis]');
  const evaluation = (await latest('evaluate')).result;
  assert.ok(Number.isFinite(evaluation.mean_score));
  assert.equal(evaluation.examples.length, 2);
  assert.equal(evaluation.groups.sample.examples, 2);
  assert.equal($('.analysis-result table tbody').children.length, 1);
  checks.push('real teacher-forced grouped evaluation');

  click('[data-kind=rank]'); await submit('[data-form=analysis]');
  const rank = (await latest('rank')).result;
  assert.equal(rank.candidates.length, 12);
  assert.ok(rank.candidates.every(candidate => candidate.indices.length > 0 && Number.isFinite(candidate.gradient)));
  const selectedIndices = JSON.parse($('[data-action=candidate]').dataset.indices);
  click('[data-action=candidate]'); await idle();
  assert.equal($('.analysis-tabs .active').dataset.kind, 'sensitivity');
  assert.ok($('.selection-index').textContent.includes(`W[${selectedIndices.join(', ')}]`));
  checks.push('gradient candidate ranking and exact coordinate navigation');

  click('[data-kind=ablate]'); await submit('[data-form=analysis]');
  const ablation = (await latest('ablate')).result;
  assert.ok(Math.abs(ablation.difference - (ablation.modified.mean_score - ablation.baseline.mean_score)) < 1e-10);
  assert.equal((await api('/state')).model.revision, 3);
  click('[data-kind=decompose]'); await submit('[data-form=analysis]');
  const svd = (await latest('decompose')).result;
  assert.equal(svd.singular_values.length, 6);
  assert.ok(svd.explained_energy >= 0 && svd.explained_energy <= 1);
  click('[data-kind=activations]'); await submit('[data-form=analysis]');
  const activations = (await latest('activations')).result.activations;
  assert.ok(activations.length > 0);
  assert.ok(activations.every(activation => Number.isFinite(activation.mean) && activation.sampled_elements > 0));
  checks.push('temporary ablation, numeric SVD, measured activation hooks');

  click('[data-kind=optimize]'); await submit('[data-form=analysis]');
  const proposal = (await latest('optimize')).result;
  assert.equal(proposal.applied, false);
  assert.ok(proposal.changes.length > 0 && proposal.changes.length <= 4096);
  assert.ok(Number.isFinite(proposal.target_change));
  assert.ok(Number.isFinite(proposal.preserve_change));
  assert.equal((await api('/state')).model.revision, 3);
  click('[data-action=apply-proposal]'); await idle();
  assert.equal((await api('/state')).model.revision, 4);
  assert.equal($('[data-action=apply-proposal]').disabled, true);
  assert.ok((await api('/patch')).edits.length > 1);
  checks.push('measured constrained proposal and atomic revision-guarded application');

  click('[data-tab=history]'); await idle();
  assert.ok($('.history-row'));
  assert.equal((await api('/history')).history.length, 2);
  click('[data-action=download-patch]'); await idle();
  assert.ok(downloads.at(-1).filename.endsWith('.patch.json'));
  const downloadedPatch = JSON.parse(await downloads.at(-1).blob.text());
  assert.deepEqual(downloadedPatch.base, originalPatch.base);
  assert.ok(downloadedPatch.edits.length > 1);
  click('[data-tab=experiments]'); await idle();
  assert.ok($('.experiment-card'));
  const snapshotButton = $('[data-action=download-snapshot]');
  assert.ok(snapshotButton, 'Missing reproducible weight snapshot link');
  const snapshotId = snapshotButton.dataset.snapshot;
  assert.match(snapshotId, /^[a-f0-9]{64}$/);
  click('[data-action=download-snapshot]'); await idle();
  assert.equal(downloads.at(-1).filename, `weight-state-${snapshotId.slice(0, 12)}.json`);
  const downloadedSnapshot = JSON.parse(await downloads.at(-1).blob.text());
  assert.deepEqual(downloadedSnapshot, await api('/snapshots/' + snapshotId));
  assert.deepEqual(downloadedSnapshot.base, originalPatch.base);
  checks.push('persisted history, patch download, exact experiment snapshot download');
  assert.match($('#journal-status').textContent,/matching records/);
  assert.equal($('#journal-list .json-block'),null);
  input('#journal-search','missing-checkpoint-5e88b7');
  assert.equal($('#journal-empty').hidden,false);
  assert.equal($('.experiment-card'),null);
  click('#journal-clear');
  assert.equal(window.document.activeElement,$('#journal-search'));
  const details=$('.experiment-record');
  details.open=true;
  details.dispatchEvent(new window.Event('toggle'));
  await waitUntil(()=>details.querySelector('.json-block'),'fetch a single saved experiment');
  assert.equal(JSON.parse(details.querySelector('.json-block').textContent).id,details.dataset.journalRecord);
  assert.ok($('[data-journal-download]').href.endsWith(`/api/experiments/${details.dataset.journalRecord}?download=true`));
  checks.push('search and clear the saved list, load the original JSON only on demand');

  async function researchRun(kind, beforeCount = 0, form = 'run') {
    let completedId;
    await submit('[data-research-form=' + form + ']');
    await waitUntil(async () => {
      const jobs = (await api('/jobs')).jobs.filter(job => job.kind === kind);
      if (jobs.length <= beforeCount) return false;
      const latestJob = jobs[0];
      if (latestJob.status === 'failed') throw new Error(latestJob.error);
      if (latestJob.status !== 'succeeded') return false;
      completedId = latestJob.id;
      return true;
    }, `${kind} asynchronous measurement`);
    const full = await api('/jobs/' + completedId);
    assert.ok(full.result.experiment_id);
    await waitUntil(() => $('#research-result .json-details')?.textContent.includes(full.result.experiment_id),
      `${kind} exact experiment rendered evidence`);
    return full.result;
  }
  click('[data-tab=compare]'); await idle();
  assert.ok($('.research-layout'));
  assert.ok($('[data-dataset-index="2"][data-dataset-field=prompt]'));
  assert.equal($('[data-disclosure=json-dataset]').open,false);
  input('[data-dataset-index="2"][data-dataset-field=prompt]','the sky is');
  assert.equal(JSON.parse($('[data-research-field=dataset]').value)[2].prompt,'the sky is');
  checks.push('structured comparison data editor synchronizes the actual submitted dataset');
  const originalDatasetText=$('[data-research-field=dataset]').value;
  const wrappedDataset={name:'Authored comparison metadata',description:'Keep  leading spaces and line breaks.\nNo automatic rewriting.',examples:JSON.parse(originalDatasetText)};
  wrappedDataset.examples[2].answers=[' blue',' azure\n'];
  input('[data-research-field=dataset]',JSON.stringify(wrappedDataset));
  $('[data-research-field=dataset]').dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-dataset-index="2"][data-dataset-field=answer][data-dataset-answer-index="0"]',' blue\n');
  input('[data-dataset-index="2"][data-dataset-field=answer][data-dataset-answer-index="1"]',' azure\n  ');
  const editedDataset=JSON.parse($('[data-research-field=dataset]').value);
  assert.equal(editedDataset.name,wrappedDataset.name);
  assert.equal(editedDataset.description,wrappedDataset.description);
  assert.equal(editedDataset.examples[2].target,' blue\n');
  assert.deepEqual(editedDataset.examples[2].answers,[' blue\n',' azure\n  ']);
  const focusedAlias=$('[data-dataset-index="2"][data-dataset-field=answer][data-dataset-answer-index="1"]');
  focusedAlias.focus();focusedAlias.setSelectionRange(2,4);
  $('[data-research-field=dataset]').dispatchEvent(new window.Event('change',{bubbles:true}));
  assert.equal(window.document.activeElement.dataset.datasetAnswerIndex,'1');
  assert.equal(window.document.activeElement.selectionStart,2);
  checks.push('accepted-answer edits preserve wrappers, whitespace, the scored target and focused alias');
  assert.equal($('[data-disclosure=prompt-format-single]').open,false);
  assert.equal($('[data-research-field=promptMode]').value,'raw');
  click('[data-action=research-validate]');
  await waitUntil(() => $('.research-layout .callout')?.textContent.includes('Validation complete'), 'split validation');
  const benchmark = await researchRun('benchmark');
  assert.equal(benchmark.split, 'holdout');
  assert.equal(benchmark.baseline.examples.length, 2);
  assert.ok(Number.isFinite(benchmark.current.aggregate.exact_match));
  assert.ok(benchmark.known_demo_training_overlap.length > 0);
  assert.ok($('#research-result').textContent.includes('overlap with training prompts'));
  checks.push('queued paired holdout metrics, split validation, visible training contamination');
  assert.equal(benchmark.dataset_name,wrappedDataset.name);
  assert.equal(benchmark.current.examples.find(row=>row.id==='holdout-1').target,' blue\n');
  assert.equal(benchmark.prompt_manifest.prompt_format.mode,'raw');
  assert.equal(benchmark.prompt_manifest.template_sha256,null);
  assert.equal(benchmark.prompt_manifest.source_dataset_sha256,benchmark.source_dataset_sha256);
  assert.equal(benchmark.prompt_manifest.examples.find(row=>row.id==='holdout-1').rendered_prompt,'the sky is');
  assert.ok($('#research-result .generation-diagnostics'));
  assert.ok($('#research-result .answer-review'));
  assert.equal(window.document.querySelectorAll('#research-result .answer-example').length,benchmark.baseline.examples.length);
  assert.equal(window.document.querySelectorAll('#research-result .answer-stop').length,benchmark.baseline.examples.length+benchmark.current.examples.length);
  assert.equal(window.document.querySelectorAll('#research-result .answer-token-count').length,benchmark.baseline.examples.length+benchmark.current.examples.length);
  for(const row of [...benchmark.baseline.examples,...benchmark.current.examples])assert.ok($('#research-result .answer-review').textContent.includes(row.id));
  checks.push('single-dataset results expose exact measured answers and recorded termination details outside raw JSON');
  assert.ok($('#research-result .prompt-evidence').textContent.includes('Measured prompt format · raw'));
  checks.push('single-dataset raw formatting is explicit and bound to measured input identities');
  input('[data-research-field=dataset]',originalDatasetText);
  $('[data-research-field=dataset]').dispatchEvent(new window.Event('change',{bubbles:true}));

  click('[data-action=research-kind][data-kind=evaluation_suite]');await idle();
  const originalSuiteText=$('[data-research-field=suite]').value;
  assert.equal($('[data-disclosure=json-suite]').open,false);
  assert.equal(window.document.querySelectorAll('[data-suite-card]').length,2);
  const importedSuite=JSON.parse(originalSuiteText);
  importedSuite.name='Imported fixed tasks';
  importedSuite.tasks[0].dataset.name='Exact authored greeting data';
  importedSuite.tasks[0].dataset.description='Preserve this dataset wrapper.\nAnd its line breaks.';
  importedSuite.tasks[0].dataset.examples[0].answers=[' world',' Earth\n'];
  importedSuite.tasks[0].dataset.examples[0].group='authored group';
  importedSuite.tasks[1].dataset=JSON.stringify(importedSuite.tasks[1].dataset);
  const suiteFile=new window.File([JSON.stringify(importedSuite)],'fixed-tasks.json',{type:'application/json'});
  const transferredFile=new window.DataTransfer();transferredFile.items.add(suiteFile);
  $('#research-suite-file').files=transferredFile.files;
  $('#research-suite-file').dispatchEvent(new window.Event('change',{bubbles:true}));
  await waitUntil(()=>$('[data-suite-field=name]:not([data-suite-task])')?.value==='Imported fixed tasks','suite file imported into structured tasks');
  input('[data-suite-task="0"][data-suite-row="0"][data-suite-example=answer][data-suite-answer="0"]',' world\n');
  input('[data-suite-task="0"][data-suite-row="0"][data-suite-example=answer][data-suite-answer="1"]',' Earth\n  ');
  let editedSuite=JSON.parse($('[data-research-field=suite]').value);
  assert.equal(editedSuite.tasks[0].dataset.description,importedSuite.tasks[0].dataset.description);
  assert.equal(editedSuite.tasks[0].dataset.name,importedSuite.tasks[0].dataset.name);
  assert.equal(editedSuite.tasks[0].dataset.examples[0].target,' world\n');
  assert.deepEqual(editedSuite.tasks[0].dataset.examples[0].answers,[' world\n',' Earth\n  ']);
  assert.equal(editedSuite.tasks[0].dataset.examples[0].group,'authored group');
  click('[data-action=research-suite-add-example][data-suite-task="1"]');
  input('[data-suite-task="1"][data-suite-row="2"][data-suite-example=prompt]','3 + 3 =');
  input('[data-suite-task="1"][data-suite-row="2"][data-suite-example=answer]',' 6');
  editedSuite=JSON.parse($('[data-research-field=suite]').value);
  assert.equal(typeof editedSuite.tasks[1].dataset,'string');
  assert.equal(JSON.parse(editedSuite.tasks[1].dataset).examples[2].target,' 6');
  assert.equal(JSON.parse(editedSuite.tasks[1].dataset).name,'Arithmetic examples');
  click('[data-action=research-suite-add-task]');
  assert.equal(window.document.querySelectorAll('[data-suite-card]').length,3);
  click('[data-action=research-suite-remove-task][data-suite-task="2"]');
  assert.equal(window.document.querySelectorAll('[data-suite-card]').length,2);
  const suiteAlias=$('[data-suite-task="0"][data-suite-row="0"][data-suite-example=answer][data-suite-answer="1"]');
  suiteAlias.focus();suiteAlias.setSelectionRange(2,5);
  $('[data-research-field=suite]').dispatchEvent(new window.Event('change',{bubbles:true}));
  assert.equal(window.document.activeElement.dataset.suiteAnswer,'1');
  assert.equal(window.document.activeElement.dataset.suiteTask,'0');
  assert.equal(window.document.activeElement.selectionStart,2);
  checks.push('task suite file import and structured edits preserve metadata, string datasets, answer aliases and focus');
  click('[data-action=research-validate]');
  await waitUntil(()=>$('[data-validation-status]')?.textContent.includes('Suite validation complete'),'actual suite validation');
  assert.ok($('[data-validation-status]').textContent.includes('5 selected examples'));
  input('[data-suite-field=name]:not([data-suite-task])','Frozen five-example comparison');
  assert.equal($('[data-validation-status]'),null);
  input('[data-research-field=bootstrap]',100);
  const completedSuite=await researchRun('evaluation_suite');
  assert.equal(completedSuite.status,'completed');
  assert.equal(completedSuite.aggregate.tasks,2);
  assert.equal(completedSuite.aggregate.examples,5);
  assert.deepEqual(completedSuite.aggregate.task_results.map(task=>task.examples),[2,3]);
  assert.deepEqual(completedSuite.aggregate.task_results.map(task=>task.weight),[0.5,0.5]);
  assert.equal(completedSuite.aggregate.current,(completedSuite.tasks[0].comparison.current.aggregate.normalized_exact_match+completedSuite.tasks[1].comparison.current.aggregate.normalized_exact_match)/2);
  assert.equal(completedSuite.aggregate.applied,false);
  assert.equal(completedSuite.aggregate.winner_selected,false);
  assert.equal(completedSuite.restoration.restored,true);
  assert.equal(completedSuite.tasks[0].prompt_manifest.prompt_format.mode,'raw');
  assert.ok($('#research-result').textContent.includes('Equal-task mean · normalized exact match'));
  assert.equal(window.document.querySelectorAll('.suite-task-results tbody tr').length,2);
  assert.equal(window.document.querySelectorAll('.task-result-details').length,2);
  assert.equal(window.document.querySelectorAll('#research-result .answer-review').length,2);
  assert.equal(window.document.querySelectorAll('#research-result .task-result-details .generation-diagnostics').length,2);
  assert.equal(window.document.querySelectorAll('#research-result .answer-stop').length,10);
  checks.push('each measured suite task retains per-answer termination and token diagnostics');
  assert.equal($('#research-result [data-action=research-apply]'),null);
  assert.equal((await api('/state')).model.revision,4);
  const completedSuiteJob=(await api('/jobs')).jobs.find(job=>job.kind==='evaluation_suite');
  click('[data-action=research-download]');
  assert.deepEqual(JSON.parse(await downloads.at(-1).blob.text()),await api('/jobs/'+completedSuiteJob.id));
  click('[data-tab=start]');await idle();click('[data-tab=compare]');await idle();
  assert.equal($('[data-kind=evaluation_suite]').getAttribute('aria-pressed'),'true');
  assert.equal($('[data-suite-field=name]:not([data-suite-task])').value,'Frozen five-example comparison');
  checks.push('actual equal-task comparison retains per-task outcomes, immutable revision, exact downloads and selected workflow');

  const failedSuite=JSON.parse(originalSuiteText);
  failedSuite.tasks[1].prompt_format={mode:'chat',system:'Answer briefly',template_name:null,enable_thinking:null};
  input('[data-research-field=suite]',JSON.stringify(failedSuite));
  $('[data-research-field=suite]').dispatchEvent(new window.Event('change',{bubbles:true}));
  assert.equal($('[data-suite-task="1"][data-suite-format=mode]').value,'chat');
  assert.equal($('[data-disclosure=prompt-format-task-1]').open,false);
  assert.ok($('.research-layout').textContent.includes('These settings apply to this evaluation only'));
  await submit('[data-research-form=run]');
  let failedSuiteJob;
  await waitUntil(async()=>{const jobs=(await api('/jobs')).jobs.filter(job=>job.kind==='evaluation_suite');if(jobs.length<2||jobs[0].status!=='failed')return false;failedSuiteJob=await api('/jobs/'+jobs[0].id);return true;},'unsupported demo chat template fails preflight');
  assert.equal(failedSuiteJob.result.aggregate,null);
  assert.equal(failedSuiteJob.result.status,'failed');
  assert.equal(failedSuiteJob.result.tasks.some(task=>task.comparison?.baseline),false);
  assert.equal(failedSuiteJob.result.restoration.restored,true);
  await waitUntil(()=>$('#research-result .json-details')?.textContent.includes(failedSuiteJob.result.experiment_id),'failed suite evidence rendered');
  assert.ok($('#research-result').textContent.includes('Overall result unavailable'));
  assert.equal($('.suite-aggregate'),null);
  assert.equal($('#research-result [data-action=research-apply]'),null);
  click('[data-action=research-download]');
  assert.deepEqual(JSON.parse(await downloads.at(-1).blob.text()),failedSuiteJob);
  checks.push('unsupported chat formatting fails before scientific scoring and exposes exact failed-suite evidence');

  const cancellationSuite=JSON.parse(originalSuiteText);
  cancellationSuite.tasks[0].dataset={examples:[{id:'quick',prompt:'good',target:' morning',split:'holdout'}]};
  cancellationSuite.tasks[0].max_new_tokens=1;
  const letters=['a','e','i','o','u','h','l','w'];
  cancellationSuite.tasks[1].dataset={examples:Array.from({length:96},(_,index)=>({id:'long-'+index,prompt:'hello '+letters[Math.floor(index/64)]+letters[Math.floor(index/8)%8]+letters[index%8],target:' world',split:'holdout'}))};
  cancellationSuite.tasks[1].max_new_tokens=128;
  input('[data-research-field=suite]',JSON.stringify(cancellationSuite));
  $('[data-research-field=suite]').dispatchEvent(new window.Event('change',{bubbles:true}));
  const patchBeforeCancellation=await api('/patch');
  await submit('[data-research-form=run]');
  let cancellingSuiteJob;
  await waitUntil(async()=>{const jobs=(await api('/jobs')).jobs.filter(job=>job.kind==='evaluation_suite');if(jobs.length<3)return false;cancellingSuiteJob=jobs[0];if(['failed','succeeded','cancelled'].includes(cancellingSuiteJob.status))throw new Error('Suite ended before its completed-task cancellation boundary: '+JSON.stringify(cancellingSuiteJob));return cancellingSuiteJob.progress?.completed_tasks===1&&Boolean($(`[data-action=research-cancel][data-id="${cancellingSuiteJob.id}"]`));},'actual first task completed before suite cancellation');
  click(`[data-action=research-cancel][data-id="${cancellingSuiteJob.id}"]`);
  let cancelledSuiteJob;
  await waitUntil(async()=>{cancelledSuiteJob=await api('/jobs/'+cancellingSuiteJob.id);return cancelledSuiteJob.status==='cancelled';},'suite cancellation unwinds and retains completed task');
  assert.equal(cancelledSuiteJob.result.aggregate,null);
  assert.equal(cancelledSuiteJob.result.status,'cancelled');
  assert.equal(cancelledSuiteJob.result.tasks[0].status,'completed');
  assert.ok(cancelledSuiteJob.result.tasks[0].comparison.current.examples.length);
  assert.equal(cancelledSuiteJob.result.tasks[1].status,'cancelled');
  assert.equal(cancelledSuiteJob.result.restoration.restored,true);
  await waitUntil(()=>$('#research-result .json-details')?.textContent.includes(cancelledSuiteJob.result.experiment_id),'cancelled partial suite rendered');
  assert.ok($('#research-result').textContent.includes('Completed measurements are retained'));
  assert.equal($('.suite-aggregate'),null);
  assert.equal(window.document.querySelectorAll('.suite-task-results tbody tr').length,2);
  assert.equal($('#research-result [data-action=research-apply]'),null);
  click('[data-action=research-download]');
  assert.deepEqual(JSON.parse(await downloads.at(-1).blob.text()),cancelledSuiteJob);
  assert.equal(downloads.at(-1).filename,`nwl-evaluation_suite-${cancelledSuiteJob.id}.json`);
  const patchAfterCancellation=await api('/patch');
  assert.deepEqual(patchAfterCancellation.edits,patchBeforeCancellation.edits);
  assert.equal((await api('/state')).model.revision,4);
  checks.push('real suite cancellation retains the completed task and exact partial download without an aggregate or mutation');
  input('[data-research-field=suite]',originalSuiteText);
  $('[data-research-field=suite]').dispatchEvent(new window.Event('change',{bubbles:true}));

  assert.equal($('[data-disclosure=suite-related-inputs]').open,false);
  assert.equal($('[data-suite-sampling=mode]').value,'independent');
  input('[data-suite-sampling=mode]','linked');
  $('[data-suite-sampling=mode]').dispatchEvent(new window.Event('change',{bubbles:true}));
  let linkedInput=JSON.parse($('[data-research-field=suite]').value);
  assert.equal(linkedInput.schema,'nwl-evaluation-suite-v2');
  assert.deepEqual(linkedInput.sampling,{unit:'linked_case',cases:[]},'Opting in must not infer case links');
  for(const task of [0,1])for(const row of [0,1])input(`[data-suite-task="${task}"][data-suite-row="${row}"][data-suite-case=id]`,'case-'+row);
  $('[data-suite-task="0"][data-suite-row="0"][data-suite-case=id]').dispatchEvent(new window.Event('change',{bubbles:true}));
  linkedInput=JSON.parse($('[data-research-field=suite]').value);
  assert.deepEqual(linkedInput.sampling.cases,[
    {id:'case-0',members:{greetings:'greetings-1',arithmetic:'arithmetic-1'}},
    {id:'case-1',members:{greetings:'greetings-2',arithmetic:'arithmetic-2'}}
  ]);
  assert.ok($('.suite-case-count').textContent.includes('2 declared cases'));
  input('[data-suite-task="0"][data-suite-row="1"][data-suite-case=id]','case-0');
  assert.deepEqual(JSON.parse($('[data-research-field=suite]').value).sampling,linkedInput.sampling);
  assert.ok($('[data-action=research-dismiss-error]').closest('[role=alert]').textContent.includes('already links another example'));
  assert.equal($('[data-suite-task="0"][data-suite-row="1"][data-suite-case=id]').value,'case-1');
  input('[data-suite-task="0"][data-suite-row="1"][data-suite-case=id]','case-1');
  $('[data-suite-task="0"][data-suite-row="1"][data-suite-case=id]').dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-suite-sampling=mode]','independent');
  assert.deepEqual(JSON.parse($('[data-research-field=suite]').value).sampling,linkedInput.sampling);
  assert.equal($('[data-suite-sampling=mode]').value,'linked');
  assert.ok($('[data-action=research-dismiss-error]').closest('[role=alert]').textContent.includes('discard them explicitly'));
  input('[data-suite-sampling=mode]','linked');
  $('[data-suite-sampling=mode]').dispatchEvent(new window.Event('change',{bubbles:true}));
  checks.push('linked task setup requires explicit case IDs and refuses ambiguous links or implicit deletion');

  input('[data-suite-task="0"][data-suite-field=id]','wording');
  $('[data-suite-task="0"][data-suite-field=id]').dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-suite-task="0"][data-suite-row="1"][data-suite-example=id]','wording-second');
  $('[data-suite-task="0"][data-suite-row="1"][data-suite-example=id]').dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-suite-task="0"][data-suite-row="0"][data-suite-example=prompt]','hello ');
  input('[data-suite-task="0"][data-suite-row="0"][data-suite-example=answer]',' world\n');
  linkedInput=JSON.parse($('[data-research-field=suite]').value);
  assert.deepEqual(linkedInput.sampling.cases[1].members,{wording:'wording-second',arithmetic:'arithmetic-2'});
  assert.equal(linkedInput.tasks[0].dataset.examples[0].prompt,'hello ');
  assert.equal(linkedInput.tasks[0].dataset.examples[0].target,' world\n');
  const linksBeforeAdding=structuredClone(linkedInput.sampling);
  click('[data-action=research-suite-add-example][data-suite-task="0"]');
  assert.deepEqual(JSON.parse($('[data-research-field=suite]').value).sampling,linksBeforeAdding);
  assert.equal($('[data-suite-task="0"][data-suite-row="2"][data-suite-case=id]').value,'');
  assert.ok($('[data-action=research-suite-remove-example][data-suite-task="0"][data-suite-row="2"]').textContent.includes('case link'));
  click('[data-action=research-suite-remove-example][data-suite-task="0"][data-suite-row="2"]');
  click('[data-action=research-suite-add-task]');
  assert.deepEqual(JSON.parse($('[data-research-field=suite]').value).sampling,linksBeforeAdding);
  click('[data-action=research-suite-remove-task][data-suite-task="2"]');
  const helper=window.NWLEvaluationUI({esc:value=>String(value),number:value=>String(value)});
  const removedRow=JSON.parse(helper.editSuite(JSON.stringify(linkedInput),'research-suite-remove-example',{suiteTask:'0',suiteRow:'1'}));
  assert.deepEqual(removedRow.sampling.cases[0],linkedInput.sampling.cases[0]);
  assert.deepEqual(removedRow.sampling.cases[1],{id:'case-1',members:{arithmetic:'arithmetic-2'}});
  const removedTask=JSON.parse(helper.editSuite(JSON.stringify(linkedInput),'research-suite-remove-task',{suiteTask:'1'}));
  assert.deepEqual(removedTask.sampling.cases.map(item=>item.members),[{wording:'greetings-1'},{wording:'wording-second'}]);
  const malformed=structuredClone(linkedInput);
  malformed.sampling.cases.push({id:'case-0',members:{arithmetic:'arithmetic-2'}});
  const changedMalformed=JSON.parse(helper.changeSuite(JSON.stringify(malformed),{dataset:{suiteTask:'0',suiteRow:'0',suiteExample:'prompt'},value:'hello  '}));
  assert.deepEqual(changedMalformed.sampling,malformed.sampling,'Ordinary edits must not silently rebuild an invalid map');
  assert.throws(()=>helper.changeSuite(JSON.stringify(malformed),{dataset:{suiteTask:'0',suiteRow:'0',suiteCase:'id'},value:'replacement'}),/Case IDs must be unique/);
  const duplicateMember=JSON.stringify(linkedInput).replace('"wording":"greetings-1"','"wording":"orphan","word\\u0069ng":"greetings-1"');
  assert.notEqual(duplicateMember,JSON.stringify(linkedInput));
  assert.throws(()=>helper.changeSuite(duplicateMember,{dataset:{suiteField:'name'},value:'Changed name'}),/Duplicate JSON key: wording/);
  assert.ok(helper.suiteEditor(duplicateMember).includes('Duplicate JSON key: wording'));
  const duplicateDataset=helper.emptySuite();
  duplicateDataset.tasks[0].dataset='{"id":"first","id":"second","prompt":"question","target":"answer","split":"holdout"}';
  assert.throws(()=>helper.changeSuite(JSON.stringify(duplicateDataset),{dataset:{suiteTask:'0',suiteRow:'0',suiteExample:'prompt'},value:'Changed question'}),/Duplicate JSON key: id/);
  for(const represent of [rows=>({examples:rows}),rows=>rows,rows=>JSON.stringify(rows),rows=>rows.map(row=>JSON.stringify(row)).join('\n'),rows=>rows[0]]) {
    const unnamed=helper.emptySuite(),row=unnamed.tasks[0].dataset.examples[0];
    delete row.id;
    unnamed.tasks[0].dataset=represent([row]);
    const enabled=helper.changeSuite(JSON.stringify(unnamed),{dataset:{suiteSampling:'mode'},value:'linked'});
    assert.deepEqual(JSON.parse(enabled).tasks,JSON.parse(JSON.stringify(unnamed.tasks)),'Linked opt-in must preserve imported rows without authored IDs');
    assert.deepEqual(JSON.parse(enabled).sampling,{unit:'linked_case',cases:[]});
    assert.ok(helper.suiteEditor(enabled).includes('IDs are never inferred from row positions'));
    assert.throws(()=>helper.changeSuite(enabled,{dataset:{suiteTask:'0',suiteRow:'0',suiteCase:'id'},value:'explicit-case'}),/unique stable ID/);
    const named=helper.changeSuite(enabled,{dataset:{suiteTask:'0',suiteRow:'0',suiteExample:'id'},value:'authored-id'});
    assert.deepEqual(JSON.parse(named).sampling.cases,[],'Authoring an example ID must not assign a case');
    const assigned=helper.changeSuite(named,{dataset:{suiteTask:'0',suiteRow:'0',suiteCase:'id'},value:'explicit-case'});
    assert.deepEqual(JSON.parse(assigned).sampling.cases,[{id:'explicit-case',members:{'task-1':'authored-id'}}]);
  }
  linkedInput.tasks.reverse();for(const task of linkedInput.tasks)task.dataset.examples.reverse();
  linkedInput.name='Explicit linked cases';
  const linkedFile=new window.File([JSON.stringify(linkedInput)],'linked-cases.json',{type:'application/json'});
  const linkedTransfer=new window.DataTransfer();linkedTransfer.items.add(linkedFile);
  $('#research-suite-file').files=linkedTransfer.files;
  $('#research-suite-file').dispatchEvent(new window.Event('change',{bubbles:true}));
  await waitUntil(()=>$('[data-suite-field=name]:not([data-suite-task])')?.value==='Explicit linked cases','linked setup imported after reordering');
  assert.equal($('[data-suite-task="0"][data-suite-row="0"][data-suite-case=id]').value,'case-1');
  assert.equal($('[data-suite-task="1"][data-suite-row="1"][data-suite-case=id]').value,'case-0');
  assert.deepEqual(JSON.parse($('[data-research-field=suite]').value).sampling,linksBeforeAdding);
  checks.push('stable task and example IDs preserve case links through edits, additions, explicit removals, malformed imports and reordered input');

  click('[data-action=research-download-suite]');
  assert.equal(downloads.at(-1).filename,'nwl-task-suite.json');
  assert.deepEqual(JSON.parse(await downloads.at(-1).blob.text()),linkedInput);
  click('[data-action=research-validate]');
  await waitUntil(()=>$('[data-validation-status]')?.textContent.includes('2 declared cases'),'actual linked case validation');
  const caseFocus=$('[data-suite-task="1"][data-suite-row="1"][data-suite-case=id]');
  caseFocus.focus();caseFocus.setSelectionRange(1,4);
  $('[data-research-field=suite]').dispatchEvent(new window.Event('change',{bubbles:true}));
  assert.equal(window.document.activeElement.dataset.suiteCase,'id');
  assert.equal(window.document.activeElement.selectionStart,1);
  assert.equal(window.document.activeElement.selectionEnd,4);
  checks.push('linked setup downloads and validates the explicit membership and preserves focused case input');

  const beforeLinkedJobs=(await api('/jobs')).jobs.filter(job=>job.kind==='evaluation_suite').length;
  const patchBeforeLinked=await api('/patch');
  const linkedResult=await researchRun('evaluation_suite',beforeLinkedJobs);
  assert.equal(linkedResult.schema,'nwl-evaluation-suite-report-v2');
  assert.deepEqual(linkedResult.sampling,linkedInput.sampling);
  assert.equal(linkedResult.aggregate.case_count,2);
  assert.equal(linkedResult.aggregate.answer_observations,4);
  assert.equal(linkedResult.aggregate.primary_confidence_interval.joint_case_resampling,true);
  assert.equal(linkedResult.aggregate.sampling_unit,'linked_case');
  assert.ok($('.linked-case-count').textContent.includes('2 declared cases'));
  assert.ok($('#research-result').textContent.includes('resamples declared cases jointly'));
  assert.equal(window.document.querySelectorAll('.linked-case-table tbody tr').length,2);
  assert.ok($('#research-result').textContent.includes('every answer is wrong'));
  assert.equal($('#research-result [data-action=research-apply]'),null);
  const linkedSaved=(await api('/experiments')).experiments.find(item=>item.id===linkedResult.experiment_id);
  assert.deepEqual(linkedSaved.result.sampling,linkedInput.sampling);
  const linkedJob=(await api('/jobs')).jobs.find(job=>job.kind==='evaluation_suite');
  click('[data-tab=start]');await idle();click('[data-tab=compare]');await idle();
  click(`[data-action=research-result][data-id="${linkedJob.id}"]`);
  await waitUntil(()=>$('#research-result .json-details')?.textContent.includes(linkedResult.experiment_id),'saved linked result reselected');
  click('[data-action=research-download]');
  assert.deepEqual(JSON.parse(await downloads.at(-1).blob.text()),await api('/jobs/'+linkedJob.id));
  assert.deepEqual((await api('/patch')).edits,patchBeforeLinked.edits);
  assert.equal((await api('/state')).model.revision,4);
  checks.push('actual linked comparison reports case-level uncertainty and preserves membership through history, downloads and restoration');
  input('[data-research-field=suite]',originalSuiteText);
  $('[data-research-field=suite]').dispatchEvent(new window.Event('change',{bubbles:true}));

  click('[data-tab=research]');await idle();
  assert.equal($('.tool-picker').open,false);
  click('[data-action=research-kind][data-kind=activation_patch]'); await idle();
  input('[data-research-field=module]', 'head');
  input('[data-research-field=target]', ' ');
  const patched = await researchRun('activation_patch');
  assert.ok(Math.abs(patched.patched_score - patched.clean_score) < 1e-6);
  assert.equal((await api('/state')).model.revision, 4);
  checks.push('prompt-only activation patching job and exact output-head recovery');

  click('[data-action=research-kind][data-kind=directional]'); await idle();
  const directional = await researchRun('directional');
  assert.equal(directional.uses_backpropagation, false);
  assert.ok(Number.isFinite(directional.actual_change));
  click('[data-action=research-kind][data-kind=profile]'); await idle();
  const profile = await researchRun('profile');
  assert.equal(profile.candidates.length, 6);
  assert.ok(profile.candidates.every(candidate => candidate.semantic_status === 'unverified_hypothesis'));
  checks.push('sparse directional probes and discovery/holdout causal feature profiles');

  click('[data-action=research-kind][data-kind=sae_train]'); await idle();
  input('[data-research-field=module]', 'mlp');
  input('[data-research-field=saeSteps]', 4);
  input('[data-research-field=saeFeatures]', 8);
  const sae = await researchRun('sae_train');
  assert.equal(sae.manifest.architecture, 'linear_relu');
  assert.match(sae.artifact_id, /^[a-f0-9]{32}$/);
  await waitUntil(() => $('[data-research-form=sae_evaluate]'), 'saved SAE intervention form');
  input('[data-research-field=featureScale]', 1);
  const saeEvaluation = await researchRun('sae_evaluate', 0, 'sae_evaluate');
  assert.equal(saeEvaluation.behavior.mean_feature_score_change, 0);
  assert.ok($('#research-result').textContent.includes('mean_feature_score_change'));
  checks.push('real SAE fitting, persisted artifact, residual-preserving feature intervention');

  click('[data-action=research-kind][data-kind=certificate]'); await idle();
  input('[data-research-field=epsilon]', 0);
  const certificate = await researchRun('certificate');
  assert.equal(certificate.scope, 'exact_real_affine_top1_with_frozen_activation');
  assert.equal(certificate.status, 'certified');
  assert.ok($('#research-result').textContent.includes('Fixed'));
  checks.push('exact rational frozen-head certificate with visible conditional scope');

  click('[data-tab=explorer]');await idle();
  click('[data-action=tensor][data-name="head.weight"]'); await idle();
  click('[data-tab=research]'); await idle();
  click('[data-tab=edit]');await idle();
  assert.ok($('[data-example-set=targets][data-example-field=prompt]'));
  assert.equal($('[data-disclosure=json-targets]').open,false);
  input('[data-example-set=targets][data-example-field=prompt]','hello');
  assert.equal(JSON.parse($('[data-research-field=targets]').value)[0].prompt,'hello');
  checks.push('guided edit uses structured goal, preservation, and held-out rows');
  input('[data-research-field=targets]', JSON.stringify([{prompt:'hello',target:' blue',group:'target'}]));
  input('[data-research-field=maxParameters]', 64);
  input('[data-research-field=preserveDrop]', 1);
  input('[data-research-field=holdoutDrop]', 1);
  const currentForSaved=await api('/state');
  const externalJobResponse=await fetch(origin+'/api/jobs',{method:'POST',headers:{'Content-Type':'application/json','X-NWL-Token':currentForSaved.token},body:JSON.stringify({kind:'guarded_optimize',session_id:currentForSaved.session_id,revision:currentForSaved.model.revision,payload:{target_examples:[{prompt:'hello',target:' blue',group:'target'}],preserve_examples:[{prompt:'good',target:' morning',group:'preserve'}],holdout_examples:[{prompt:'the sky is',target:' blue',group:'holdout'}],tensor:'head.weight',step_size:0.01,max_parameters:64,max_preserve_drop:1,max_holdout_drop:1}})});
  assert.equal(externalJobResponse.ok,true);const externalJob=await externalJobResponse.json();
  click('[data-tab=edit]');await idle();
  await waitUntil(()=>$('#research-result .json-details')?.textContent.includes(externalJob.id)||$('[data-action=research-review-inputs]'),'proposal loaded without local submission metadata');
  assert.equal($('[data-action=research-apply]').disabled,true);
  click('[data-action=research-review-inputs]');await idle();
  assert.ok($('.saved-proposal-review').textContent.includes('Recorded experiment inputs'));
  click('[data-action=research-acknowledge-proposal]');
  assert.equal($('[data-action=research-apply]').disabled,false);
  input('[data-research-field=step]','0.02');assert.equal($('[data-action=research-apply]').disabled,true);
  input('[data-research-field=step]','0.01');assert.equal($('[data-action=research-apply]').disabled,false);
  checks.push('restored proposals require review of actual recorded inputs before application');
  const guardedCount=(await api('/jobs')).jobs.filter(job=>job.kind==='guarded_optimize').length;
  const guarded = await researchRun('guarded_optimize',guardedCount);
  assert.equal(guarded.accepted, true);
  assert.ok(guarded.target_report.change > 0);
  assert.ok(guarded.holdout_report.worst_example_change >= -1);
  assert.equal((await api('/state')).model.revision, 4);
  const measuredTargets=$('[data-research-field=targets]').value;
  input('[data-research-field=targets]',JSON.stringify([{prompt:'hello changed',target:' blue',group:'target'}]));
  assert.equal($('[data-action=research-apply]').disabled,true);
  assert.equal($('#research-settings-note').hidden,false);
  input('[data-research-field=targets]',measuredTargets);
  assert.equal($('[data-action=research-apply]').disabled,false);
  assert.equal($('#research-settings-note').hidden,true);
  checks.push('changed proposal inputs disable application until the measured settings are restored');
  const beforeApplyRequests = uiRequests.length;
  click('[data-action=research-apply]');
  // Even programmatic clicks behind the busy overlay must not submit a second
  // mutation or a competing metadata request before this action completes.
  click('[data-action=research-apply]');
  click('[data-tab=start]');
  // Wait for the user's visible completion before reading model state. Polling
  // /state concurrently can legitimately race the non-blocking mutation lock.
  await waitUntil(() => $('[data-action=research-apply]')?.textContent === 'Applied', 'applied proposal control');
  assert.equal((await api('/state')).model.revision, 5);
  assert.equal($('[data-action=research-apply]').disabled, true);
  const applyRequests = uiRequests.slice(beforeApplyRequests);
  assert.equal(applyRequests.filter(request => request.path === '/api/proposals/apply' && request.method === 'POST').length, 1);
  assert.equal(applyRequests.filter(request => ['/api/modules', '/api/resources', '/api/sae'].includes(request.path)).length, 0);
  checks.push('measured guarded proposal, one-time holdout gate, atomic UI application');

  click('[data-tab=research]');await idle();
  click('[data-action=research-kind][data-kind=multiple_choice]'); await idle();
  assert.ok($('[data-choice-index="0"][data-choice-field=prompt]'));
  assert.equal($('[data-disclosure=json-choices]').open,false);
  const firstChoice=$('[data-choice-index="0"][data-choice-field=choice]').value;
  input('[data-choice-index="0"][data-choice-field=choice]',firstChoice);
  assert.equal(JSON.parse($('[data-research-field=choiceDataset]').value).examples[0].choices[0],firstChoice);
  checks.push('structured multiple-choice editor preserves choice text and answer indices');
  click('[data-action=research-validate]');
  await waitUntil(() => $('.research-layout .callout')?.textContent.includes('Multiple-choice validation complete'), 'choice validation');
  const choice = await researchRun('multiple_choice');
  assert.equal(choice.current.aggregate.examples, 3);
  assert.equal(choice.current.examples[0].scores.sum.length, 3);
  assert.ok(Number.isFinite(choice.current.aggregate.accuracy_sum));
  assert.ok($('#research-result').textContent.includes('accuracy_char'));
  assert.equal((await api('/state')).model.revision, 5);
  checks.push('choice validation, actual conditional scores, all normalization metrics and immutable revision');

  click('[data-action=research-kind][data-kind=campaign]'); await idle();
  click('[data-action=research-validate]');
  await waitUntil(() => $('.research-layout .callout')?.textContent.includes('Campaign validation complete'), 'campaign validation');
  const campaign = await researchRun('campaign');
  assert.equal(campaign.accepted, true);
  assert.equal(campaign.audit_evaluated, true);
  assert.ok(campaign.accepted_steps > 0);
  assert.equal(campaign.target_score_matrix.rows.length, campaign.accepted_steps + 1);
  assert.ok($('#research-result').textContent.includes('Previous target scores after cumulative edits'));
  assert.ok($('#research-result').textContent.includes('passed the final audit'));
  assert.equal((await api('/state')).model.revision, 5);
  const reportOnlyPlan = JSON.parse($('[data-research-field=campaignPlan]').value);
  reportOnlyPlan.max_audit_drop = null;
  input('[data-research-field=campaignPlan]', JSON.stringify(reportOnlyPlan));
  const reportOnlyCampaign = await researchRun('campaign', 1);
  assert.equal(reportOnlyCampaign.accepted, true);
  assert.equal(reportOnlyCampaign.audit_gate_enforced, false);
  assert.ok($('#research-result').textContent.includes('Final audit is recorded only'));
  assert.ok(!$('#research-result .callout').textContent.includes('passed the final audit'));
  assert.equal((await api('/state')).model.revision, 5);
  click('[data-action=research-apply]');
  await waitUntil(() => $('[data-action=research-apply]')?.textContent === 'Applied', 'applied campaign control');
  assert.equal((await api('/state')).model.revision, 6);
  assert.equal($('[data-action=research-apply]').disabled, true);
  checks.push('sequential campaign matrix, final audit, restored simulation and single proposal transaction');

  click('[data-action=research-kind][data-kind=replication]'); await idle();
  click('[data-action=research-validate]');
  await waitUntil(() => $('.research-layout .callout')?.textContent.includes('Replication validation complete'), 'replication validation');
  const replication = await researchRun('replication');
  assert.equal(replication.status, 'completed');
  assert.equal(replication.aggregate.cells, 2);
  assert.equal(replication.aggregate.unique_evaluation_examples, 2);
  assert.equal(replication.aggregate.winner_selected, false);
  assert.ok($('#research-result').textContent.includes('no winning cell is selected'));
  assert.ok($('#research-result').textContent.includes('confidence_lower'));
  assert.equal($('#research-result [data-action=research-apply]'), null);
  assert.equal((await api('/state')).model.revision, 6);
  checks.push('fixed-cell replication, common-question interval, all-cell evidence and unchanged current overlay');

  const incompletePlan = JSON.parse($('[data-research-field=replicationPlan]').value);
  incompletePlan.cells[1].campaign.steps[0].tensor = 'missing.weight';
  input('[data-research-field=replicationPlan]', JSON.stringify(incompletePlan));
  await submit('[data-research-form=run]');
  let incompleteJob;
  await waitUntil(async () => {
    const jobs = (await api('/jobs')).jobs.filter(job => job.kind === 'replication');
    if (jobs.length < 2 || jobs[0].status !== 'failed') return false;
    incompleteJob = await api('/jobs/' + jobs[0].id);
    return true;
  }, 'incomplete replication job');
  assert.equal(incompleteJob.result.aggregate, null);
  assert.equal(incompleteJob.result.journal_status, 'recorded');
  await waitUntil(() => $('#research-result .json-details')?.textContent.includes(incompleteJob.result.experiment_id), 'retained incomplete replication evidence');
  assert.ok($('#research-result').textContent.includes('This incomplete study has no aggregate'));
  click('[data-action=research-download]');
  assert.deepEqual(JSON.parse(await downloads.at(-1).blob.text()), incompleteJob);
  assert.equal(downloads.at(-1).filename, `nwl-replication-${incompleteJob.id}.json`);
  assert.equal((await api('/state')).model.revision, 6);
  checks.push('failed real replication retains and downloads exact partial evidence with visible missing aggregate');

  const externalPath = path.join(modelsRoot, 'authored-ui-sae');
  const prepare = spawn(python, [path.join(repoRoot, 'tests/ui/make_external_sae.py'), externalPath],
    { cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'], env: process.env });
  let preparationLog = '';
  prepare.stderr.on('data', data => { preparationLog += data; });
  const [preparationExit] = await once(prepare, 'exit');
  assert.equal(preparationExit, 0, preparationLog);
  const externalBefore = await sourceHashes(externalPath);
  click('[data-action=research-kind][data-kind=sae_import]'); await idle();
  input('[data-research-field=module]', 'mlp');
  input('[data-research-field=saeSource]', 'authored-ui-sae');
  input('[data-research-field=saeSourceURL]', 'https://example.org/authored-ui-fixture');
  input('[data-research-field=saeRevision]', '1'.repeat(40));
  input('[data-research-field=saeLicense]', 'LicenseRef-TestFixture');
  input('[data-research-field=clean]', 'hello');
  const imported = await researchRun('sae_import');
  assert.equal(imported.manifest.origin, 'external');
  assert.equal(imported.is_sae_holdout, null);
  await waitUntil(() => $('[data-research-form=sae_evaluate]'), 'external feature intervention form');
  input('[data-research-field=featureScale]', 1);
  const externalEvaluation = await researchRun('sae_evaluate', 1, 'sae_evaluate');
  assert.equal(externalEvaluation.is_sae_holdout, null);
  assert.equal(externalEvaluation.behavior.mean_feature_score_change, 0);
  assert.ok($('#research-result').textContent.includes('training overlap unknown'));
  assert.equal($('#research-result').textContent.includes('Independent reconstruction metrics'), false);
  assert.equal((await api('/state')).model.revision, 6);
  assert.deepEqual(await sourceHashes(externalPath), externalBefore);
  checks.push('external SAE import and intervention, visible unknown training overlap, unchanged source weights');

  click('[data-action=research-kind][data-kind=semantic_validate]'); await idle();
  input('[data-research-field=artifact]', imported.artifact_id);
  input('[data-research-field=feature]', 0);
  input('[data-research-field=permutations]', 100);
  const semantic = await researchRun('semantic_validate');
  assert.equal(semantic.semantic_status, 'unverified_hypothesis');
  assert.equal(semantic.holdout.samples, 4);
  assert.equal(semantic.is_sae_holdout, null);
  assert.equal(semantic.interventions.sham.mean_target_score_change, 0);
  assert.ok($('#research-result').textContent.includes('Unverified semantic hypothesis'));
  assert.ok($('#research-result').textContent.includes('External SAE training overlap unknown'));
  assert.ok($('#research-result').textContent.includes('random_inject'));
  assert.equal((await api('/state')).model.revision, 6);
  checks.push('semantic hypothesis, discovery calibration, held-out counterexamples and actual controlled feature interventions');

  click('[data-action=research-kind][data-kind=framework_alignment]'); await idle();
  assert.ok($('.research-layout').textContent.includes('local GPT-2 checkpoint'));
  assert.equal($('[data-research-form=run] button[type=submit]').disabled,true);
  assert.ok($('.research-layout').textContent.includes('Check model readiness'));
  assert.equal((await api('/jobs')).jobs.some(job=>job.kind==='framework_alignment'),false);
  assert.equal((await api('/state')).model.revision,6);
  checks.push('model-specific unsupported operation is explained before queue submission');

  click('[data-tab=start]');await idle();
  const checkCount=(await api('/jobs')).jobs.filter(job=>job.kind==='runtime_check').length;
  click('[data-action=research-check-runtime]');
  let concurrentCheck;
  await waitUntil(async()=>{const jobs=(await api('/jobs')).jobs.filter(job=>job.kind==='runtime_check');if(jobs.length<=checkCount)return false;concurrentCheck=jobs[0];return concurrentCheck.status==='succeeded';},'bounded execution check before queued training');
  click('[data-tab=research]');await idle();
  click('[data-action=research-kind][data-kind=sae_train]');await idle();
  input('[data-research-field=module]','mlp');
  const alphabet=['a','e','i','o','u','h','l','w'];
  input('[data-research-field=saeTrain]',JSON.stringify(Array.from({length:64},(_,i)=>({prompt:'hello '+alphabet[Math.floor(i/8)]+alphabet[i%8],target:' world'}))));
  input('[data-research-field=saeHoldout]',JSON.stringify([{prompt:'the sky is',target:' blue'},{prompt:'welcome',target:' friend'}]));
  input('[data-research-field=saeFeatures]',256);
  input('[data-research-field=saeSteps]',1000);
  const trainCount=(await api('/jobs')).jobs.filter(job=>job.kind==='sae_train').length;
  await submit('[data-research-form=run]');
  await waitUntil(async()=>(await api('/jobs')).jobs.filter(job=>job.kind==='sae_train').length>trainCount,'real long-running SAE job accepted');
  await submit('[data-research-form=run]');
  await waitUntil(async()=>(await api('/jobs')).jobs.filter(job=>job.kind==='sae_train').length>trainCount+1,'second actual SAE job queued');
  click('[data-tab=start]');await idle();
  await waitUntil(()=>$('.execution-check .json-details')?.textContent.includes(concurrentCheck.id),'completed check evidence retained while later work is queued');
  assert.ok(jobSnapshots.some(snapshot=>snapshot.busy&&snapshot.jobs.some(job=>job.id===concurrentCheck.id&&job.status==='succeeded')));
  const checksBeforeCancel=(await api('/jobs')).jobs.filter(job=>job.kind==='runtime_check').length;
  click('[data-action=research-check-runtime]');
  let queuedCheck;
  await waitUntil(async()=>{const jobs=(await api('/jobs')).jobs.filter(job=>job.kind==='runtime_check');if(jobs.length<=checksBeforeCancel)return false;queuedCheck=jobs[0];return Boolean($(`[data-action=research-cancel][data-id="${queuedCheck.id}"]`));},'queued execution check cancel control');
  click(`[data-action=research-cancel][data-id="${queuedCheck.id}"]`);
  await waitUntil(async()=>(await api('/jobs/'+queuedCheck.id)).status==='cancelled','queued execution check cancellation');
  click('[data-tab=research]');await idle();
  const outstanding=(await api('/jobs')).jobs.filter(job=>job.kind==='sae_train'&&['running','queued'].includes(job.status));
  for(const job of outstanding){const cancel=$(`[data-action=research-cancel][data-id="${job.id}"]`);if(cancel&&!cancel.disabled){click(`[data-action=research-cancel][data-id="${job.id}"]`);await waitUntil(async()=>{const latest=await api('/jobs/'+job.id);return latest.cancel_requested||!['running','queued'].includes(latest.status);},'SAE cancellation request');}}
  await waitUntil(async()=>!(await api('/jobs')).busy,'cancelled operations finish restoration');
  click('[data-tab=start]');await idle();
  await waitUntil(()=>$('.execution-check')?.textContent.includes('cancelled'),'visible cancelled execution-check status');
  assert.equal((await api('/state')).model.revision,6);
  checks.push('completed evidence survives a busy queue; actual queued-job cancellation preserves the model');

  click('[data-tab=start]');await idle();
  const beforeCheck=await api('/state');
  const inspectionFile=path.join(modelsRoot,'weights-only.safetensors');
  await fs.copyFile(Object.keys(originals)[0],inspectionFile);
  click('[data-action=refresh-models]');await idle();
  const chooseModel=value=>{const select=$('#model-select');select.value=value;select.dispatchEvent(new window.Event('change',{bubbles:true}));};
  chooseModel('weights-only.safetensors');
  click('[data-action=check-model]');await idle();
  assert.ok($('.model-switcher .readiness-card').textContent.includes('Weight inspection available'));
  const afterPreview=await api('/state');
  assert.equal(afterPreview.session_id,beforeCheck.session_id);
  assert.equal(afterPreview.model.revision,6);
  checks.push('metadata-only checkpoint preview keeps the active model and edited revision');
  deferModelCheck=true;releaseModelCheckResponse=undefined;
  click('[data-action=check-model]');
  await waitUntil(()=>typeof releaseModelCheckResponse==='function','real metadata response ready for deferred delivery');
  chooseModel('tiny-demo');
  releaseModelCheckResponse();await idle();
  assert.equal($('.model-switcher .readiness-card'),null,'Stale readiness for another selection must not reappear');
  chooseModel('weights-only.safetensors');
  checks.push('a delayed real metadata response cannot overwrite readiness for a newer selection');

  const inspectionBytes=await fs.readFile(inspectionFile);
  await fs.rm(inspectionFile);
  expectedHttpFailures.push('POST /api/models/check 404');
  click('[data-action=check-model]');await idle();
  assert.ok($('.model-switcher [role=alert]'));
  assert.ok(observedExpectedFailures.includes('POST /api/models/check 404'));
  assert.equal((await api('/state')).session_id,beforeCheck.session_id);
  await fs.writeFile(inspectionFile,inspectionBytes);
  checks.push('missing checkpoint preview gives an inline recoverable error without losing edits');

  let confirmation='';window.confirm=message=>{confirmation=message;return false;};
  const opensBefore=uiRequests.filter(request=>request.path==='/api/open').length;
  await submit('[data-form=open]');
  assert.ok(confirmation.includes('not exported'));
  assert.equal(uiRequests.filter(request=>request.path==='/api/open').length,opensBefore);
  assert.equal((await api('/state')).session_id,beforeCheck.session_id);
  checks.push('cancelling model switch preserves unexported edits and sends no open request');
  const deepRelative='nested/a/b/c/d/e/deep.safetensors';
  const deepPath=path.join(modelsRoot,deepRelative);await fs.mkdir(path.dirname(deepPath),{recursive:true});await fs.writeFile(deepPath,inspectionBytes);
  click('[data-action=refresh-models]');await idle();
  assert.equal(Array.from($('#model-select').options).some(option=>option.value===deepRelative),false);
  input('[data-field=relativePath]',deepRelative);
  $('[data-field=relativePath]').focus();$('[data-field=relativePath]').setSelectionRange(2,6);
  click('[data-action=check-model-path]');await idle();
  assert.ok($('#relative-path-preview').textContent.includes('Weight inspection available'));
  assert.equal(window.document.activeElement,$('[data-field=relativePath]'));
  assert.equal(window.document.activeElement.selectionStart,2);
  assert.equal((await api('/state')).session_id,beforeCheck.session_id);
  click('[data-tab=explorer]');await idle();
  input('[data-form=edit] input','123.456789');
  click('[data-tab=start]');await idle();
  window.confirm=()=>true;
  await submit('[data-form=open-path]');
  checks.push('a known relative path beyond bounded discovery can be checked and explicitly opened');
  await waitUntil(()=>$('.readiness-card')?.textContent.includes('Weight inspection available'),'inspection-only model opened');
  click('[data-tab=compare]');await idle();
  assert.equal($('[data-research-form=run] button[type=submit]').disabled,true);
  assert.equal($('[data-dataset-index="0"][data-dataset-field=prompt]').value,'');
  click('[data-tab=edit]');await idle();
  assert.equal($('[data-research-form=run] button[type=submit]').disabled,true);
  click('[data-tab=explorer]');await idle();
  assert.ok($('.matrix'));
  assert.notEqual($('[data-form=edit] input').value,'123.456789');
  assert.equal($('[data-form=transform] select').value,'scale');
  checks.push('opening another checkpoint clears unsubmitted numerical drafts and relative-path focus survives metadata refresh');
  checks.push('inspection-only models keep weight browsing while execution is gated and demo defaults are cleared');

  const chatModelPath=path.join(modelsRoot,'authored-chat');
  const prepareChat=spawn(python,[path.join(repoRoot,'tests/ui/make_chat_model.py'),chatModelPath],{cwd:repoRoot,stdio:['ignore','pipe','pipe'],env:process.env});
  let chatFixtureLog='';prepareChat.stdout.on('data',bytes=>{chatFixtureLog+=bytes;});prepareChat.stderr.on('data',bytes=>{chatFixtureLog+=bytes;});
  const [chatFixtureExit]=await once(prepareChat,'exit');
  assert.equal(chatFixtureExit,0,chatFixtureLog);
  const originalChatHashes=await sourceHashes(chatModelPath);
  click('[data-tab=start]');await idle();
  input('[data-field=relativePath]','authored-chat');
  await submit('[data-form=open-path]');
  click('[data-tab=compare]');await idle();
  assert.equal($('[data-research-field=promptMode]').value,'raw');
  input('[data-dataset-index="0"][data-dataset-field=prompt]','hello');
  input('[data-dataset-index="0"][data-dataset-field=answer]',' world');
  $('[data-disclosure=prompt-format-single]').open=true;
  input('[data-research-field=promptMode]','chat');
  $('[data-research-field=promptMode]').dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-research-field=promptSystem]','Answer briefly');
  input('[data-research-field=promptTemplate]','thinking');
  input('[data-research-field=promptThinking]','false');
  input('[data-research-field=maxTokens]',2);
  input('[data-research-field=bootstrap]',100);
  input('[data-research-field=stopMode]','eos');
  const beforeChatBenchmarks=(await api('/jobs')).jobs.filter(job=>job.kind==='benchmark').length;
  const chatBenchmark=await researchRun('benchmark',beforeChatBenchmarks);
  assert.deepEqual(chatBenchmark.prompt_manifest.prompt_format,{mode:'chat',system:'Answer briefly',template_name:'thinking',enable_thinking:false});
  assert.equal(chatBenchmark.prompt_manifest.resolved_template_name,'thinking');
  assert.equal(chatBenchmark.prompt_manifest.template_sha256.length,64);
  assert.equal(chatBenchmark.prompt_manifest.examples[0].rendered_prompt,'system Answer briefly user hello off assistant ');
  assert.notEqual(chatBenchmark.source_dataset_sha256,chatBenchmark.dataset_sha256);
  assert.ok(Number.isFinite(chatBenchmark.current.aggregate.mean_target_logprob));
  assert.ok($('#research-result .prompt-evidence').textContent.includes('Measured prompt format · chat'));
  assert.equal($('#research-result [data-action=research-apply]'),null);
  input('[data-research-field=promptMode]','raw');
  $('[data-research-field=promptMode]').dispatchEvent(new window.Event('change',{bubbles:true}));
  assert.equal($('[data-research-field=promptSystem]'),null);
  input('[data-research-field=promptMode]','chat');
  $('[data-research-field=promptMode]').dispatchEvent(new window.Event('change',{bubbles:true}));
  assert.equal($('[data-research-field=promptSystem]').value,'');
  assert.equal($('[data-research-field=promptTemplate]').value,'');
  assert.equal($('[data-research-field=promptThinking]').value,'');
  checks.push('native local chat evaluation binds the system message, named template and explicit thinking option to real measured prompts');

  click('[data-action=research-kind][data-kind=evaluation_suite]');await idle();
  assert.equal($('[data-suite-task="0"][data-suite-row="0"][data-suite-example=prompt]').value,'');
  input('[data-suite-task="0"][data-suite-field=name]','Native chat task');
  input('[data-suite-task="0"][data-suite-row="0"][data-suite-example=prompt]','hello');
  input('[data-suite-task="0"][data-suite-row="0"][data-suite-example=answer]',' world');
  input('[data-suite-task="0"][data-suite-field=max_new_tokens]',2);
  input('[data-suite-task="0"][data-suite-format=mode]','chat');
  $('[data-suite-task="0"][data-suite-format=mode]').dispatchEvent(new window.Event('change',{bubbles:true}));
  input('[data-suite-task="0"][data-suite-format=system]','Answer briefly');
  input('[data-suite-task="0"][data-suite-format=template_name]','thinking');
  input('[data-suite-task="0"][data-suite-format=enable_thinking]','false');
  click('[data-action=research-suite-add-task]');
  input('[data-suite-task="1"][data-suite-field=name]','Raw task');
  input('[data-suite-task="1"][data-suite-row="0"][data-suite-example=prompt]','good');
  input('[data-suite-task="1"][data-suite-row="0"][data-suite-example=answer]',' morning');
  input('[data-suite-task="1"][data-suite-field=max_new_tokens]',2);
  assert.equal($('[data-suite-task="1"][data-suite-format=mode]').value,'raw');
  assert.equal($('[data-suite-task="1"][data-suite-format=system]'),null);
  const beforeMixedSuite=(await api('/jobs')).jobs.filter(job=>job.kind==='evaluation_suite').length;
  const mixedSuite=await researchRun('evaluation_suite',beforeMixedSuite);
  assert.equal(mixedSuite.tasks[0].prompt_manifest.examples[0].rendered_prompt,'system Answer briefly user hello off assistant ');
  assert.equal(mixedSuite.tasks[1].prompt_manifest.examples[0].rendered_prompt,'good');
  assert.deepEqual(mixedSuite.tasks[1].prompt_manifest.prompt_format,{mode:'raw',system:'',template_name:null,enable_thinking:null});
  assert.equal(mixedSuite.aggregate.primary_confidence_interval.interval,null);
  assert.ok($('#research-result').textContent.includes('Not estimated'));
  assert.ok($('#research-result').textContent.includes('only one example'));
  assert.equal(mixedSuite.restoration.restored,true);
  assert.equal((await api('/state')).model.revision,0);
  assert.deepEqual(await sourceHashes(chatModelPath),originalChatHashes);
  click('[data-tab=edit]');await idle();
  assert.equal($('.prompt-format-settings'),null);
  checks.push('mixed raw and native-chat task protocols stay independent, expose insufficient uncertainty and preserve local checkpoint bytes');

  click('.side-nav [data-tab=start]');await idle();
  input('[data-field=relativePath]','tiny-demo');
  await submit('[data-form=open-path]');
  const influenceState=await api('/state');
  click('.side-nav [data-tab=influence]');await idle();
  assert.ok($('#impact-plan').textContent.includes('Which weights influence these answers?'));
  assert.match($('#impact-cost').textContent,/discovery passes with gradients/);
  const influenceCount=(await api('/jobs')).jobs.filter(job=>job.kind==='influence').length;
  const exampleRoles=Array.from(window.document.querySelectorAll('#impact-plan [data-part=split]'),
    field=>[field.dataset.row,field.value]);
  for(const [index] of exampleRoles) input(`[data-row="${index}"][data-part=split]`,'holdout');
  await submit('#impact-plan');
  assert.match($('.impact [role=alert]').textContent,/at least one discovery example/);
  assert.equal((await api('/jobs')).jobs.filter(job=>job.kind==='influence').length,influenceCount);
  for(const [index,role] of exampleRoles) input(`[data-row="${index}"][data-part=split]`,role);
  input('[data-plan=top_k]',2);
  await submit('#impact-plan');
  await waitUntil(()=>$('#impact-results'),'scoped influence map measurements');
  const found=await latest('influence');
  assert.equal(found.model_revision,influenceState.model.revision);
  assert.equal(found.result.discovery.candidates.length,2);
  assert.equal(found.result.weights.length,2);
  assert.deepEqual(found.result.pairs[0].members,[0,1]);
  assert.equal(found.result.restoration.verified_coordinates,2);
  assert.match($('[data-disclosure=impact-path] summary').textContent,/Screened .* coordinates in .* projections/);
  assert.match($('[data-disclosure=impact-pairs]').textContent,/Residual/);
  assert.ok($('.impact-comparison pre'),'Greedy continuations are shown in both columns');
  assert.equal(window.document.querySelectorAll('.impact-ranks [data-impact=select]').length,2);
  const patchesBefore=(await api('/jobs')).jobs.filter(job=>job.kind==='activation_patch').length;
  click('[data-impact=patch]');
  await waitUntil(()=>$('[data-research-field=clean]'),'candidate opens activation patching');
  assert.equal($('[data-research-field=module]').value,found.result.discovery.candidates[0].module);
  assert.equal($('[data-research-field=features]').value,'');
  const rerouted=await researchRun('activation_patch',patchesBefore);
  assert.equal(rerouted.features.length,rerouted.activation_width);
  click('.side-nav [data-tab=influence]');await idle();
  click('[data-impact=sae]');
  await waitUntil(()=>$('[data-research-field=saeTrain]'),'candidate opens SAE training');
  assert.equal(JSON.parse($('[data-research-field=saeTrain]').value).length,2);
  assert.equal(JSON.parse($('[data-research-field=saeHoldout]').value).length,2);
  click('.side-nav [data-tab=influence]');await idle();
  checks.push('influence projection reuses discovery inputs for a real activation patch and separates SAE holdout prompts');
  click('[data-impact=test][data-test=plus]');
  assert.equal($('[data-impact=test][data-test=plus]').getAttribute('aria-pressed'),'true');
  click('.impact-ranks [data-impact=select][data-i="1"]');
  const coordinate=found.result.weights[1].indices.join(', ');
  assert.equal($('#impact-coordinate').textContent,found.result.weights[1].tensor+'['+coordinate+']');
  click('[data-impact=matrix]');
  await waitUntil(()=>$('.cell.selected')&&$('.selected-weight-summary').textContent.includes('W['+coordinate+']'),'result opened at exact matrix coordinate');
  assert.equal(window.document.activeElement,$('.cell.selected'));
  click('[data-action=inspect-impact]');await idle();
  assert.match($('#impact-plan').textContent,/Measure selected weights/);
  assert.ok($('#impact-plan').textContent.includes(found.result.weights[1].tensor+'['+coordinate+']'));
  input('[data-plan=generation_tokens]',0);
  await submit('#impact-plan');
  await waitUntil(()=>$('#impact-results')?.textContent.includes('Direct measurement'),'manual influence map measurements');
  const measured=await latest('influence');
  assert.notEqual(measured.id,found.id);
  assert.equal(measured.result.discovery.coverage.method,'manual');
  assert.deepEqual(measured.result.weights[0].indices,found.result.weights[1].indices);
  assert.deepEqual((await api('/patch')).edits,[]);

  click('.side-nav [data-tab=start]');await idle();
  input('[data-field=relativePath]','tiny-demo');
  await submit('[data-form=open-path]');
  assert.notEqual((await api('/state')).session_id,influenceState.session_id);
  click('.side-nav [data-tab=influence]');await idle();
  click('[data-impact=mode][data-mode=search]');
  await waitUntil(()=>$('.impact-hit'),'saved reverse-search view');
  input('#impact-search [data-plan=query]',found.result.weights[1].tensor+'['+coordinate.replaceAll(' ','')+']');
  await submit('#impact-search');
  const expectedCoordinate=found.result.weights[1].tensor+'['+coordinate+']';
  await waitUntil(()=>$('.impact-hit strong')?.textContent===expectedCoordinate&&
    $('.impact-hit')?.textContent.includes('Historical'),'searched historical checkpoint measurements');
  click('.impact-hit');
  await waitUntil(()=>$('#impact-results')?.textContent.includes('Historical measurement'),'historical measurement opens');
  assert.equal($('#impact-coordinate').textContent,found.result.weights[1].tensor+'['+coordinate+']');
  assert.equal($('[data-impact=matrix]'),null);
  assert.equal($('[data-impact=patch]'),null);
  checks.push('influence discovery and pairs, exact matrix navigation, manual controls, saved search, and historical result boundaries');

  await checkAtlas({ $, api, click, input, submit, idle, waitUntil, latest });
  await checkPreciseAtlas({ $, api, click, input, submit, idle, waitUntil, uiRequests });
  await checkExact({ $, api, click, input, submit, idle, waitUntil });
  checks.push('Exact evidence planning, bounded runs and pause, coordinate checks, search, and resumption');
  checks.push('FP32 Atlas with controlled behavior search, multi-step measurements, and saved validation');
  checks.push('Atlas full demo coverage, behavior search, coordinate lookup, direct intervention, and persistence');
  assert.equal(atlasReadConflicts.size, 0, `Atlas read locks did not resolve: ${[...atlasReadConflicts].join(', ')}`);

  await checkStudio({ $, api, click, input, idle, waitUntil, studioResponses, window });
  await checkAssistant({ $, api, click, input, idle, waitUntil, window });
  checks.push('AI drafts and explanations require an explicit request after preview');
  checks.push('Studio links a prompt and competing tokens to a scalar, runs both model states, applies the checked value, and reverts it');

  await waitUntil(()=>pollingMetadataConflicts.every(conflict=>conflict.resolvedAtRequest!==null),'documented polling lock conflicts resolve through a successful refresh');
  const finalSources = await sourceHashes(modelsRoot);
  for (const [filename, digest] of Object.entries(originals)) assert.equal(finalSources[filename], digest, 'Original checkpoint bytes changed');
  assert.equal(expectedHttpFailures.length,0,'An expected failure did not occur');
  assert.ok(directMetadataConflicts.every(conflict=>conflict.resolvedAtAttempt!==null),'Every direct read lock conflict must resolve successfully in the same session');
  assert.equal(pageErrors.length, 0, pageErrors.join('\n'));
  assert.equal(window.document.querySelectorAll('.toast.error').length, 0);
  checks.push('immutable original checkpoint bytes and no JavaScript errors');
  console.log(JSON.stringify({ status: 'PASS', checks, pageErrors,pollingMetadataConflicts,directMetadataConflicts,
    scope: 'DOM + actual Python/PyTorch backend; no visual-browser verification' }, null, 2));
} catch (error) {
  console.error(error.stack || error);
  console.error('Server log tail:\n' + logs);
  process.exitCode = 1;
} finally {
  if (window) await window.happyDOM.close();
  if (server.exitCode === null) {
    server.kill('SIGTERM');
    await Promise.race([once(server, 'exit'), delay(5000)]);
    if (server.exitCode === null) server.kill('SIGKILL');
  }
  await fs.rm(temporaryRoot, { recursive: true, force: true });
}
