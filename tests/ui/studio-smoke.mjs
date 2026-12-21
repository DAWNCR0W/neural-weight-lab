import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

export async function checkStudio({ $, api, click, input, idle, waitUntil, studioResponses, window }) {
  const baseline = await api('/state');
  const initial = await api('/patch');
  assert.equal(baseline.runtime.demo, true, 'The offline checkpoint is open');

  click('.side-nav [data-tab=studio]');
  await idle();
  await waitUntil(() => $('#ws-run') && !$('#ws-run').disabled, 'Studio demo prompts are ready');
  click('#ws-run');
  await waitUntil(() => $('#ws-apply') && !$('#ws-apply').disabled && $('#ws-result'),
    'Studio analyzes the prompt and checks the proposed scalar');

  const trace = studioResponses.findLast(response => response.path === '/api/studio/trace')?.result;
  const checked = studioResponses.findLast(response => response.path === '/api/studio/check')?.result;
  assert.equal(trace.revision, baseline.model.revision);
  assert.ok(trace.options.choices.length > 1, 'The trace names competing next tokens');
  assert.equal(checked.preview.changed, 1, 'A proposal changes one stored scalar');
  assert.equal(checked.report.method, 'full_model_replay');
  assert.equal(checked.report.contexts.length, trace.prompts.length);
  assert.ok(checked.report.contexts[0].top_changed, 'The checked proposal flips the demo prediction');
  assert.deepEqual((await api('/patch')).edits, initial.edits, 'Checking the proposal leaves the patch alone');

  const other = checked.report.contexts.slice(1);
  const peak = other.reduce((a,b) => Math.abs(b.target_change) > Math.abs(a.target_change) ? b : a);
  const changed = other.filter(row => row.top_changed).length;
  const summary = $('#ws-result [data-ws=review]');
  assert.ok(summary.textContent.includes(`${changed} of ${other.length} other prompts`));
  assert.equal(summary.querySelector('strong').textContent,
    `${peak.target_change > 0 ? '+' : ''}${Number((100 * peak.target_change).toFixed(2))} pp`,
    'The largest signed change excludes the main prompt');
  assert.equal(summary.getAttribute('aria-controls'), 'ws-comparisons-report');

  const suggested = $('#ws-value').value;
  const slider = $('#ws-slider');
  assert.ok(slider, 'A scalar slider is available for the output weight');
  const endOfRange = Number(slider.value) === Number(slider.max) ? slider.min : slider.max;
  input('#ws-slider', endOfRange);
  assert.notEqual(Number($('#ws-value').value), Number(suggested), 'The slider edits the numeric draft');
  assert.notEqual($('#ws-apply')?.disabled, false, 'Changing the scalar invalidates the checked proposal');
  input('#ws-value', suggested);

  await waitUntil(() => $('#ws-generate') && !$('#ws-generate').disabled, 'The draft can be checked with generated text');
  const priorChecks = studioResponses.length;
  click('#ws-generate');
  await waitUntil(() => $('#ws-generation') && $('#ws-apply') && !$('#ws-apply').disabled
    && studioResponses.length > priorChecks, 'Studio displays the two generated continuations');
  const generated = studioResponses.findLast(response => response.path === '/api/studio/check')?.result;
  const { generation } = generated.report;
  assert.ok(generation, 'The server measured greedy continuations for both model states');
  assert.notEqual(generation.before_tokens[0], generation.after_tokens[0]);
  assert.ok($('#ws-generation').textContent.includes(generation.before));
  assert.ok($('#ws-generation').textContent.includes(generation.after));
  assert.deepEqual((await api('/patch')).edits, initial.edits, 'Generating a comparison does not apply the draft');

  const checkedCount = studioResponses.length;
  const prompt = $('#ws-prompt').value;
  for (const lang of ['ko','es','ja','zh-CN','en']) {
    const picker = $('#nwl-language');
    picker.value = lang;
    picker.dispatchEvent(new picker.ownerDocument.defaultView.Event('change', {bubbles:true}));
    assert.equal($('#ws-root').lang, lang);
    assert.equal($('#nwl-language').value, lang);
    assert.equal($('#ws-prompt').value, prompt);
    assert.ok(!$('#ws-root').textContent.includes('undefined'), 'All localized controls have translations');
    assert.ok(!$('#ws-apply').disabled, 'Measured draft is still ready');
    assert.ok($('#ws-generation').textContent.includes(generation.after));
  }
  assert.equal(studioResponses.length, checkedCount, 'Switching language does not rerun inference');
  click('#ws-probe');
  await waitUntil(() => $('.ws-probe') && !$('#ws-controls').disabled, 'New context bank rendered');
  const more = studioResponses.findLast(response => response.path === '/api/studio/check')?.result;
  assert.equal(more.report.contexts.length, 8);
  assert.deepEqual(more.report.indices, generated.report.indices);
  assert.equal(more.report.value, generated.report.value);
  assert.equal($('.ws-probe span').textContent,
    [...more.report.contexts].sort((a, b) => b.tv_distance - a.tv_distance)[0].prompt);
  click('#ws-apply');
  await waitUntil(() => $('#ws-undo') && !$('#ws-undo').disabled, 'Applying a checked change exposes undo');
  await idle();
  const applied = await api('/patch');
  const { tensor, indices, after } = { tensor: generated.preview.tensor, ...generated.preview.samples[0] };
  assert.equal(applied.revision, initial.revision + 1);
  assert.deepEqual(applied.edits, [...initial.edits, { tensor, indices, old: generated.preview.samples[0].before, new: after }]);

  click('#ws-undo');
  await idle();
  assert.equal((await api('/state')).model.revision, baseline.model.revision + 2, 'Undo creates one new revision');
  assert.deepEqual((await api('/patch')).edits, initial.edits, 'Undo restores the original overlay');

  click('#ws-run');
  await waitUntil(() => $('#ws-apply') && !$('#ws-apply').disabled && $('[data-ws=inner]'),
    'Analyzing again offers internal weights');
  click('[data-ws=inner]');
  await waitUntil(() => $('[data-ws=inner][aria-pressed=true]') &&
    $('#ws-apply') && !$('#ws-apply').disabled, 'Studio discovers and checks an internal weight');
  const internal = studioResponses.findLast(response => response.path === '/api/studio/inner')?.result;
  const internalCheck = studioResponses.findLast(response => response.path === '/api/studio/check')?.result;
  assert.equal(internal.tensor, 'mlp.weight');
  assert.equal(internal.method, 'full_model_replay');
  assert.ok(internal.tested >= internal.candidates.length && internal.candidates.length > 0);
  assert.match($('.ws-choose .ws-note').textContent, new RegExp(`\\b${internal.tested}\\b`),
    'Studio shows the number of connections it tested');
  const firstInternal = internal.candidates[0];
  assert.deepEqual(internalCheck.report.indices, firstInternal.indices);
  assert.equal(internalCheck.report.tensor, firstInternal.tensor);
  assert.ok(Math.abs(internalCheck.report.contexts[0].target_log_probability_change - firstInternal.delta_log_probability) < 1e-6,
    'The checked intervention agrees with the discovery run on the same prompt');

  click('#ws-sweep');
  await waitUntil(() => $('[data-ws=point]') && !$('#ws-controls').disabled, 'Value comparison finished');
  const measured=studioResponses.at(-1);
  assert.equal(measured.path, '/api/studio/sweep');
  assert.equal(measured.result.length,measured.result[0].total);
  assert.ok(measured.result.length>=4);
  assert.ok($('.ws-rate .ws-start'));
  const point = $('[data-ws=point]');
  const requests = studioResponses.length;
  click('[data-ws=point]');
  assert.equal(studioResponses.length, requests, 'Selecting a measured point needs no new forward pass');
  assert.equal(Number($('#ws-value').value), Number(point.title));
  assert.deepEqual((await api('/patch')).edits, initial.edits, 'The value sweep leaves the overlay untouched');

  $('[data-disclosure=studio-values]').open=true;
  input('#ws-numbers','0 nonsense 1');
  click('#ws-custom button');
  assert.equal($('#ws-numbers').getAttribute('aria-invalid'),'true');
  assert.equal(studioResponses.length,requests);
  input('#ws-numbers','0.25 -1e-1 0 0.250000000001');
  click('#ws-custom button');
  await waitUntil(()=>studioResponses.length>requests && !$('#ws-controls').disabled,'Custom measurements complete');
  const custom=studioResponses.at(-1);
  assert.equal(custom.path,'/api/studio/sweep');
  assert.deepEqual(custom.result.map(item=>item.report.value),[Math.fround(-0.1),0,0.25]);
  assert.ok(custom.result.every(item=>item.total===3));
  assert.equal($('#ws-numbers').value,'0.25 -1e-1 0 0.250000000001');
  assert.deepEqual((await api('/patch')).edits, initial.edits);

  input('#ws-prompt', 'hello ');
  assert.notEqual($('#ws-apply')?.disabled, false, 'A changed prompt cannot reuse an approved proposal');
  input('#ws-target', 'w');
  $('#ws-settings').open = true;
  input('#ws-coord', 'mlp.weight[0, 2]');
  assert.notEqual($('#ws-apply')?.disabled, false, 'Entering a coordinate requires analysis before applying');
  click('#ws-run');
  await waitUntil(() => $('#ws-apply') && !$('#ws-apply').disabled && $('#ws-result'),
    'Studio checks the manually entered internal coordinate');
  const inspected = studioResponses.findLast(response => response.path === '/api/studio/inspect')?.result;
  const manual = studioResponses.findLast(response => response.path === '/api/studio/check')?.result;
  assert.equal(inspected.tensor, 'mlp.weight');
  assert.deepEqual(inspected.indices, [0, 2]);
  assert.equal(manual.report.tensor, inspected.tensor);
  assert.deepEqual(manual.report.indices, inspected.indices);
  assert.equal(manual.report.contexts[0].prompt, 'hello ');
  assert.equal(manual.report.contexts[0].after.target.token, 'w');
  assert.deepEqual((await api('/patch')).edits, initial.edits, 'Internal and manual checks leave the overlay untouched');

  const trials=window.NWLStudioTrials;
  for(const suffix of ['', '-ko', '-es', '-ja', '-zh-CN']) {
    const file=new URL('../../docs/evidence/qwen-week'+suffix+'.json',import.meta.url);
    const sample=JSON.parse(await readFile(file,'utf8'));
    const trial=trials.parse(sample);
    assert.equal(trial.prompts[0],sample.contexts[0].prompt);
    assert.equal(trial.prompts.length,4);
    assert.equal(trial.report.target_id,23);
    assert.equal(trials.settings(trial,baseline.runtime).changed,false);
    assert.equal(trials.settings(trial,{...baseline.runtime,execution_precision:'native'}).changed,true);
    assert.equal(trials.compare(trial,sample).matching,8);
  }
  const fileData={...manual,model:'<b>older model</b>',execution_dtype:'float32',
    prompts:manual.report.contexts.map(row=>row.prompt),target:'w',session_id:'expired',trace_id:'expired'};
  const parsed=trials.parse(fileData);
  assert.equal(parsed.preview,undefined);
  assert.equal(parsed.session_id,undefined);
  assert.equal(parsed.trace_id,undefined);
  assert.equal(trials.settings(parsed,baseline.runtime).changed,false);
  assert.equal(trials.settings({...parsed,device:'mps'},baseline.runtime).changed,true);
  const metal={...baseline.runtime,compatibility:{device:'mps:0'}};
  assert.equal(trials.settings({...parsed,device:'mps'},metal).changed,false);
  assert.equal(trials.settings({...parsed,device:'cpu'},metal).changed,true);
  assert.throws(()=>trials.parse({...fileData,device:[]}));
  assert.throws(()=>trials.parse({...fileData,device:'test\nvalue'}));
  assert.equal(trials.compare(parsed,manual.report).maxDifference,0);
  for(const change of [{indices:[-1]}, {indices:[1.1]}, {value:Infinity}, {target_id:1.5},
    {contexts:[]}, {tensor:'a\nb'}, {current:null}]) {
    assert.throws(()=>trials.parse({...fileData,report:{...manual.report,...change}}));
  }
  assert.throws(()=>trials.parse({...fileData,schema:'unsupported'}));
  assert.throws(()=>trials.parse({...fileData,prompts:['different']}));
  const openFile=async (content,selector) => {
    const input=$('#ws-file');
    Object.defineProperty(input,'files',{configurable:true,value:[new window.File(
      [JSON.stringify(content)],'previous.json',{type:'application/json'})]});
    input.dispatchEvent(new window.Event('change',{bubbles:true}));
    await waitUntil(()=>$(selector),'Trial file review or validation');
  };
  const beforeOpen=studioResponses.length;
  await openFile({invalid:true},'#ws-file-error');
  await openFile(fileData,'#ws-run-file');
  assert.ok($('#ws-controls').disabled);
  assert.equal(studioResponses.length,beforeOpen,'Opening JSON never starts inference');
  assert.equal($('.ws-file-review li').textContent,'hello ');
  assert.equal($('.ws-file-review b'),null,'A saved model label is plain text');
  assert.equal($('.ws-file-review .ws-execution'),null,'v0.10 files can omit the device');
  click('[data-ws=close-file]');
  await openFile({...fileData,execution_dtype:'bfloat16',device:'mps'},'#ws-run-file');
  assert.match($('.ws-execution').textContent,/bfloat16 .* mps.*float32 .* cpu/);
  click('[data-ws=close-file]');
  assert.equal($('#ws-prompt').value,'hello ');
  assert.equal(studioResponses.length,beforeOpen);
  const mismatch=structuredClone(fileData);
  for (const row of mismatch.report.contexts) {
    row.before.target.token=row.after.target.token='different-token';
  }
  await openFile(mismatch,'#ws-run-file');
  click('#ws-run-file');
  await waitUntil(()=>$('#ws-status [role=alert]'),'A token mismatch stops replay');
  assert.equal(studioResponses.length,beforeOpen+1);
  assert.ok(!$('#ws-apply'));
  await openFile({...fileData,schema:trials.schema},'#ws-run-file');
  click('#ws-run-file');
  await waitUntil(()=>$('.ws-replay') && !$('#ws-controls').disabled,'Stored value remeasured');
  assert.ok(!$('.ws-replay .ws-warning'));
  assert.deepEqual(studioResponses.slice(-3).map(r=>r.path),['/api/studio/trace','/api/studio/inspect','/api/studio/check']);
  assert.equal(studioResponses.at(-1).result.report.contexts[0].prompt,'hello ');
  assert.equal(studioResponses.at(-1).result.report.value,manual.report.value);
  assert.deepEqual((await api('/patch')).edits, initial.edits, 'Opening and replaying a saved trial do not commit it');
}
