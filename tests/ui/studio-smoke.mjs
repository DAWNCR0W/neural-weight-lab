import assert from 'node:assert/strict';

export async function checkStudio({ $, api, click, input, idle, waitUntil, studioResponses }) {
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
}
