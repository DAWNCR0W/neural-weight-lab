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
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function waitUntil(predicate, label, timeout = 90000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (spawnError) throw new Error(`Could not start ${python}: ${spawnError.message}`);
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
  window.fetch = (url, options = {}) => fetch(new URL(url, origin), options);
  const downloads = [];
  window.URL.createObjectURL = blob => { downloads.push({ blob }); return `${origin}/test-download/${downloads.length}`; };
  window.URL.revokeObjectURL = () => {};
  window.HTMLAnchorElement.prototype.click = function () {
    if (this.download) downloads.at(-1).filename = this.download;
  };
  const html = (await fs.readFile(path.join(staticRoot, 'index.html'), 'utf8'))
    .replace(/<script[^>]*>[\s\S]*?<\/script>/g, '');
  window.document.write(html);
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

  assert.deepEqual(await sourceHashes(modelsRoot), originals, 'Original checkpoint bytes changed');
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
