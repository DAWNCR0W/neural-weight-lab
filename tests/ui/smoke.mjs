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
const uiRequests = [];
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
  const response = await fetch(origin + '/api' + route);
  assert.equal(response.ok, true, `HTTP ${response.status}: ${route}`);
  return response.json();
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
    uiRequests.push({ method: options.method || 'GET', path: endpoint.pathname });
    const response = await fetch(endpoint, options);
    if (!response.ok) uiHttpErrors.push(`${options.method || 'GET'} ${url}: ${response.status} ${await response.clone().text()}`);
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
  window.eval(await fs.readFile(path.join(staticRoot, 'research-examples.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'research.js'), 'utf8'));
  window.eval(await fs.readFile(path.join(staticRoot, 'app.js'), 'utf8'));
  await waitUntil(() => $('.matrix'), 'actual tensor rendering');
  assert.ok($('.model-summary'));
  const tensor = $('.tensor-item.selected').dataset.name;
  const viewRoute = '/tensor?' + new URLSearchParams({ name: tensor, row: 0, col: 0, rows: 16, cols: 16 });
  const original = Number($('[data-form=edit] input').value);
  assert.equal(original, (await api(viewRoute)).values[0][0]);
  assert.equal($('.cell.selected').getAttribute('aria-pressed'), 'true');
  assert.ok($('[data-mode=heatmap]').getAttribute('aria-label'));
  checks.push('renders real weights, selected state, accessible controls');

  input('[data-form=edit] input', original + 0.1);
  await submit('[data-form=edit]');
  const editedValue = Number($('[data-form=edit] input').value);
  assert.equal(editedValue, Math.fround(original + 0.1));
  assert.equal((await api(viewRoute)).values[0][0], editedValue);
  assert.equal((await api('/state')).model.revision, 1);
  assert.equal((await api('/patch')).edits.length, 1);
  assert.ok($('.cell.changed'));
  click('[data-action=undo]'); await idle();
  assert.equal((await api('/state')).model.revision, 2);
  assert.equal((await api(viewRoute)).values[0][0], original);
  assert.equal((await api('/patch')).edits.length, 0);
  click('[data-action=redo]'); await idle();
  assert.equal((await api('/state')).model.revision, 3);
  assert.equal((await api(viewRoute)).values[0][0], editedValue);
  checks.push('exact dtype-rounded edit, backend revision, undo/redo, patch overlay');

  click('[data-action=analyze-selection]'); await idle();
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
  click('[data-tab=research]'); await idle();
  assert.ok($('.research-layout'));
  click('[data-action=research-validate]');
  await waitUntil(() => $('.research-layout .callout')?.textContent.includes('Validation complete'), 'split validation');
  const benchmark = await researchRun('benchmark');
  assert.equal(benchmark.split, 'holdout');
  assert.equal(benchmark.baseline.examples.length, 2);
  assert.ok(Number.isFinite(benchmark.current.aggregate.exact_match));
  assert.ok(benchmark.known_demo_training_overlap.length > 0);
  assert.ok($('#research-result').textContent.includes('overlap with training prompts'));
  checks.push('queued paired holdout metrics, split validation, visible training contamination');

  click('[data-action=research-kind][data-kind=activation_patch]');
  input('[data-research-field=module]', 'head');
  input('[data-research-field=target]', ' ');
  const patched = await researchRun('activation_patch');
  assert.ok(Math.abs(patched.patched_score - patched.clean_score) < 1e-6);
  assert.equal((await api('/state')).model.revision, 4);
  checks.push('prompt-only activation patching job and exact output-head recovery');

  click('[data-action=research-kind][data-kind=directional]');
  const directional = await researchRun('directional');
  assert.equal(directional.uses_backpropagation, false);
  assert.ok(Number.isFinite(directional.actual_change));
  click('[data-action=research-kind][data-kind=profile]');
  const profile = await researchRun('profile');
  assert.equal(profile.candidates.length, 6);
  assert.ok(profile.candidates.every(candidate => candidate.semantic_status === 'unverified_hypothesis'));
  checks.push('sparse directional probes and discovery/holdout causal feature profiles');

  click('[data-action=research-kind][data-kind=sae_train]');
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

  click('[data-action=research-kind][data-kind=certificate]');
  input('[data-research-field=epsilon]', 0);
  const certificate = await researchRun('certificate');
  assert.equal(certificate.scope, 'exact_real_affine_top1_with_frozen_activation');
  assert.equal(certificate.status, 'certified');
  assert.ok($('#research-result').textContent.includes('Fixed'));
  checks.push('exact rational frozen-head certificate with visible conditional scope');

  click('[data-action=tensor][data-name="head.weight"]'); await idle();
  click('[data-tab=research]'); await idle();
  click('[data-action=research-kind][data-kind=guarded_optimize]');
  input('[data-research-field=targets]', JSON.stringify([{prompt:'hello',target:' blue',group:'target'}]));
  input('[data-research-field=maxParameters]', 64);
  input('[data-research-field=preserveDrop]', 1);
  input('[data-research-field=holdoutDrop]', 1);
  const guarded = await researchRun('guarded_optimize');
  assert.equal(guarded.accepted, true);
  assert.ok(guarded.target_report.change > 0);
  assert.ok(guarded.holdout_report.worst_example_change >= -1);
  assert.equal((await api('/state')).model.revision, 4);
  const beforeApplyRequests = uiRequests.length;
  click('[data-action=research-apply]');
  // Even programmatic clicks behind the busy overlay must not submit a second
  // mutation or a competing metadata request before this action completes.
  click('[data-action=research-apply]');
  click('[data-action=research-load]');
  // Wait for the user's visible completion before reading model state. Polling
  // /state concurrently can legitimately race the non-blocking mutation lock.
  await waitUntil(() => $('[data-action=research-apply]')?.textContent === 'Applied', 'applied proposal control');
  assert.equal((await api('/state')).model.revision, 5);
  assert.equal($('[data-action=research-apply]').disabled, true);
  const applyRequests = uiRequests.slice(beforeApplyRequests);
  assert.equal(applyRequests.filter(request => request.path === '/api/proposals/apply' && request.method === 'POST').length, 1);
  assert.equal(applyRequests.filter(request => ['/api/modules', '/api/resources', '/api/sae'].includes(request.path)).length, 0);
  checks.push('measured guarded proposal, one-time holdout gate, atomic UI application');

  click('[data-action=research-kind][data-kind=multiple_choice]');
  click('[data-action=research-validate]');
  await waitUntil(() => $('.research-layout .callout')?.textContent.includes('Multiple-choice validation complete'), 'choice validation');
  const choice = await researchRun('multiple_choice');
  assert.equal(choice.current.aggregate.examples, 3);
  assert.equal(choice.current.examples[0].scores.sum.length, 3);
  assert.ok(Number.isFinite(choice.current.aggregate.accuracy_sum));
  assert.ok($('#research-result').textContent.includes('accuracy_char'));
  assert.equal((await api('/state')).model.revision, 5);
  checks.push('choice validation, actual conditional scores, all normalization metrics and immutable revision');

  click('[data-action=research-kind][data-kind=campaign]');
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

  click('[data-action=research-kind][data-kind=replication]');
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
  click('[data-action=research-kind][data-kind=sae_import]');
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

  click('[data-action=research-kind][data-kind=semantic_validate]');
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

  click('[data-action=research-kind][data-kind=framework_alignment]');
  assert.ok($('.research-layout').textContent.includes('local GPT-2 checkpoint'));
  await submit('[data-research-form=run]');
  let alignmentJob;
  await waitUntil(async () => {
    const jobs = (await api('/jobs')).jobs.filter(job => job.kind === 'framework_alignment');
    if (!jobs.length || jobs[0].status !== 'failed') return false;
    alignmentJob = jobs[0];
    return true;
  }, 'unsupported demo framework rejection');
  assert.match(alignmentJob.error, /alignment|GPT2LMHeadModel/);
  await waitUntil(() => $('#research-result').textContent.includes(alignmentJob.error), 'explicit optional framework requirement');
  assert.equal((await api('/state')).model.revision, 6);
  checks.push('optional framework requirements and honest rejection of an unsupported demo runtime');

  const finalSources = await sourceHashes(modelsRoot);
  for (const [filename, digest] of Object.entries(originals)) assert.equal(finalSources[filename], digest, 'Original checkpoint bytes changed');
  assert.equal(pageErrors.length, 0, pageErrors.join('\n'));
  assert.equal(window.document.querySelectorAll('.toast.error').length, 0);
  checks.push('immutable original checkpoint bytes and no JavaScript errors');
  console.log(JSON.stringify({ status: 'PASS', checks, pageErrors,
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
