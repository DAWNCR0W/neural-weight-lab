import assert from 'node:assert/strict';

function choose(selector, value, $) {
  const field = $(selector);
  assert.ok(field, `Missing select: ${selector}`);
  field.value = value;
  const { Event } = field.ownerDocument.defaultView;
  field.dispatchEvent(new Event('change', { bubbles: true }));
}

export async function checkAtlas({ $, api, click, input, submit, idle, waitUntil, latest }) {
  const state = await api('/state');
  const firstSearchResult = '[data-atlas="result"][data-index="0"]';
  const openAtlas = async () => {
    click('.side-nav [data-tab=atlas]');
    await idle();
  };
  await openAtlas();
  await waitUntil(() => $('#atlas-new-scan') && !$('#atlas-new-scan').disabled, 'Weight Atlas entry point');
  click('#atlas-new-scan');
  const presetOption = '#atlas-preset option[value]:not([value=""])';
  await waitUntil(() => $(presetOption), 'Atlas scan form loads editable demo examples');
  const preset = $(presetOption);
  choose('#atlas-preset', preset.value, $);
  const name = 'Demo weight coverage';
  input('#atlas-scan-name', name);
  await submit('#atlas-plan');

  let scan;
  await waitUntil(async () => {
    const job = (await api('/jobs')).jobs.find(item => item.kind === 'atlas');
    if (job?.status === 'failed') throw new Error(job.error);
    if (job?.status !== 'succeeded') return false;
    scan = (await api('/jobs/' + job.id)).result;
    return true;
  }, 'Full demo Atlas scan');
  assert.equal(scan.name, name);
  assert.equal(scan.coordinates, state.model.parameters);
  assert.deepEqual(scan.completed, scan.examples.map((_, index) => index));
  assert.equal(scan.excluded, 0);
  assert.equal(scan.bytes_per_example, 2 * state.model.parameters);
  const route = '/atlas/' + scan.id;
  const project = await api(route);
  assert.ok(project.matrix.length > 0, 'A real layer and behavior matrix was generated');
  assert.equal(project.tensors.reduce((total, tensor) => total + tensor.count, 0), state.model.parameters);
  assert.ok(project.tensors.some(tensor => tensor.tensor === 'embed.weight'), 'Embedding weights are covered');
  assert.ok(project.tensors.some(tensor => tensor.tensor === 'head.bias'), 'Output bias weights are covered');

  await waitUntil(() => $('#atlas-query') && $('.atlas-results')?.getAttribute('aria-busy') === 'false',
    'Saved scan opens with its initial ranked weights');
  const arithmeticCell = '.atlas-map-cell[data-group=Arithmetic]';
  click(arithmeticCell);
  await waitUntil(() => $(arithmeticCell)?.getAttribute('aria-pressed') === 'true'
    && $('.atlas-results')?.getAttribute('aria-busy') === 'false', 'Selecting a map cell filters ranked weights');
  const { layer, group } = $(arithmeticCell).dataset;
  input('#atlas-query', 'arithmetic');
  await submit('#atlas-search');
  await waitUntil(() => $(firstSearchResult) && $('.atlas-results')?.getAttribute('aria-busy') === 'false',
    'Behavior search returns ranked coordinates');
  const { hits } = await api(route + '/search?' + new URLSearchParams({ query: 'arithmetic', group, layer }));
  assert.ok(hits.length > 0);
  const first = hits[0];
  assert.equal(scan.examples[first.example_index].group.toLowerCase(), 'arithmetic');
  click(firstSearchResult);
  const firstAddress = first.tensor + '[' + first.indices.join(', ') + ']';
  await waitUntil(() => $('.atlas-address')?.textContent === firstAddress,
    'Ranked result opens coordinate evidence');
  assert.match($('#atlas-detail').textContent, /Gradient estimate/);
  click('#atlas-detail [data-atlas=open-weight]');
  await waitUntil(() => $('.selected-weight-summary')?.textContent.includes('W[' + first.indices.join(', ') + ']'),
    'The estimate opens the matching cell in Weights');
  click('[data-action=atlas-coordinate]');
  await waitUntil(() => $('.atlas-address')?.textContent === firstAddress,
    'Weights can return to the selected Atlas coordinate');
  click('#atlas-detail [data-atlas=pin]');

  const tensor = 'embed.weight';
  const columns = project.tensors.find(entry => entry.tensor === tensor).shape[1];
  const indices = Array.from({ length: hits.length + 1 }, (_, flat) =>
    [Math.floor(flat / columns), flat % columns]).find(index =>
      !hits.some(hit => hit.tensor === tensor && hit.indices.join(',') === index.join(',')));
  assert.ok(indices, 'The chosen lookup coordinate is outside the ranked results');
  const address = tensor + '[' + indices.join(', ') + ']';
  const exactLookup = async () => {
    input('#atlas-tensor', tensor);
    input('#atlas-indices', indices.join(','));
    await submit('#atlas-lookup');
    await waitUntil(() => $('.atlas-address')?.textContent === address,
      'Direct lookup includes a weight outside the ranked shortlist');
  };
  await exactLookup();
  const coordinate = new URLSearchParams({ tensor, indices: indices.join(',') });
  const profile = await api(route + '/profile?' + coordinate);
  assert.deepEqual(profile.indices, indices);
  assert.equal(profile.effects.length, scan.examples.length);
  assert.ok(profile.effects.every(effect => Number.isFinite(effect.score)));
  assert.ok(profile.description.role);

  const previous = new Set((await api('/experiments')).experiments
    .filter(record => record.kind === 'influence').map(record => record.id));
  click('#atlas-detail [data-atlas=pin]');
  assert.match($('#atlas-detail [data-atlas=verify]').textContent, /joint measurement/i);
  click('#atlas-detail [data-atlas=verify]');
  await waitUntil(() => $('#impact-plan')?.textContent.includes(address),
    'The Atlas pair opens the directly measured Influence workflow');
  assert.ok($('#impact-plan').textContent.includes(firstAddress));
  assert.ok($('#impact-plan').textContent.includes(scan.examples[0].target.trim()));
  await submit('#impact-plan');
  await waitUntil(() => $('#impact-results')?.textContent.includes('Direct measurement'),
    'A separate direct intervention finishes');
  const evidence = await latest('influence');
  assert.equal(previous.has(evidence.id), false);
  assert.equal(evidence.result.weights[1].tensor, tensor);
  assert.deepEqual(evidence.result.weights[1].indices, indices);
  assert.deepEqual(evidence.result.pairs[0].members, [0, 1]);
  assert.equal(evidence.result.restoration.verified_coordinates, 2);
  assert.equal((await api('/state')).model.revision, state.model.revision);
  assert.deepEqual((await api('/patch')).edits, []);

  click('.side-nav [data-tab=start]');
  await idle();
  input('[data-field=relativePath]', 'tiny-demo');
  await submit('[data-form=open-path]');
  assert.notEqual((await api('/state')).session_id, state.session_id);
  await openAtlas();
  await waitUntil(() => $('#atlas-scan'), 'Atlas library opens for a new checkpoint session');
  assert.ok((await api('/atlas')).scans.some(saved => saved.id === scan.id));
  choose('#atlas-scan', scan.id, $);
  await waitUntil(() => $('#atlas-query') && $('.atlas-results')?.getAttribute('aria-busy') === 'false',
    'Saved scan available after closing and reopening its checkpoint');
  const restoredProfile = await api(route + '/profile?' + coordinate);
  assert.deepEqual(restoredProfile.effects, profile.effects);
  await exactLookup();
  await waitUntil(() => $('#atlas-detail .atlas-saved [data-atlas=evidence]'),
    'Atlas finds a compatible direct measurement after reopening the checkpoint');
  assert.ok((await api(route + '/evidence?' + coordinate)).hits.some(hit => hit.id === evidence.id));
  click('#atlas-detail .atlas-saved [data-atlas=evidence]');
  await waitUntil(() => $('#impact-results')?.textContent.includes('Historical measurement'),
    'Saved evidence opens the exact historical intervention');
  assert.equal($('#impact-coordinate').textContent, address);
}

export async function checkPreciseAtlas({ $, api, click, input, submit, idle, waitUntil, uiRequests }) {
  const initial = await api('/state');
  const completedJob = async (kind, action, label) => {
    const existing = new Set((await api('/jobs')).jobs.map(job => job.id));
    await action();
    let result;
    await waitUntil(async () => {
      const job = (await api('/jobs')).jobs.find(item => item.kind === kind && !existing.has(item.id));
      if (['failed', 'cancelled'].includes(job?.status)) throw new Error(job.error || label);
      if (job?.status !== 'succeeded') return false;
      result = (await api('/jobs/' + job.id)).result;
      return true;
    }, label);
    return result;
  };

  click('.side-nav [data-tab=atlas]');
  await idle();
  await waitUntil(() => $('#atlas-new-scan') && !$('#atlas-new-scan').disabled, 'Atlas library after viewing historical evidence');
  click('#atlas-new-scan');
  await waitUntil(() => $('#atlas-preset option[value]:not([value=""])'), 'Preset for a precision scan');
  choose('#atlas-preset', $('#atlas-preset option[value]:not([value=""])').value, $);
  input('#atlas-scan-name', 'Precision scan');
  choose('#atlas-method', 'hybrid', $);
  choose('#atlas-precision', 'reference', $);
  choose('#atlas-storage', 'fp32', $);
  const scan = await completedJob('atlas', () => submit('#atlas-plan'), 'FP32 hybrid scan');
  assert.equal(scan.mode, 'hybrid');
  assert.equal(scan.storage_dtype, 'fp32');
  assert.equal(scan.execution.execution_precision, 'reference');
  assert.equal(scan.execution.compute_dtype, 'float32');
  assert.ok(scan.measurements.every(row => row.head.eligible_coordinates > 0));
  assert.equal(scan.bytes_per_example, 4 * initial.model.parameters);

  await waitUntil(() => $('#atlas-scan')?.value === scan.id && $('#atlas-role-preserve'),
    'Behavior filters open for the new Atlas');
  input('#atlas-query', '');
  choose('#atlas-group', 'Arithmetic', $);
  choose('#atlas-layer', '', $);
  choose('#atlas-role-preserve', 'Greeting', $);
  input('#atlas-role-threshold', 0.1);
  input('#atlas-role-examples', 2);
  const search = await completedJob('atlas_roles', () => click('[data-atlas=role-search]'),
    'Full Atlas search with a control behavior');
  assert.equal(search.scanned, initial.model.parameters);
  assert.deepEqual(search.targets, ['Arithmetic']);
  assert.deepEqual(search.preserve, { Greeting: 0.1 });
  assert.ok(search.hits.length > 0);
  assert.ok(search.hits.every(hit => hit.groups.some(group => group.group === 'Arithmetic' && group.observed === 2)
    && hit.groups.some(group => group.group === 'Greeting' && group.peak_abs <= 0.1)));
  const top = search.hits[0];
  const address = top.tensor + '[' + top.indices.join(', ') + ']';
  await waitUntil(() => $('#atlas-hits-title')?.textContent === 'Behavior search results',
    'Full score search renders distinct results');
  assert.match($('.atlas-results [data-atlas=result]').textContent, /Arithmetic.*Greeting/s);

  const topMatches = await completedJob('atlas_dose', () => click('[data-atlas=verify-top]'),
    'One-click direct removal of the leading behavior matches');
  assert.deepEqual(topMatches.method.fractions, [1]);
  assert.deepEqual(topMatches.weights.map(({tensor, indices}) => ({tensor, indices})),
    search.hits.slice(0, 8).map(({tensor, indices}) => ({tensor, indices})));
  assert.deepEqual(topMatches.examples.map(example => example.group), ['Arithmetic', 'Arithmetic', 'Greeting']);
  assert.equal(topMatches.summary.same_execution, true);
  await waitUntil(() => $('#atlas-detail .atlas-address')?.textContent === address
    && $('#atlas-dose-weight')?.options.length === topMatches.weights.length,
    'Verify top matches opens the measured report for the leading coordinate');

  click('.atlas-results [data-atlas=result]');
  await waitUntil(() => $('#atlas-detail .atlas-address')?.textContent === address, 'Search opens weight details');

  choose('#atlas-dose-examples', 'group', $);
  choose('#atlas-dose-precision', 'native', $);
  input('#atlas-fractions', '10, 50, 100');
  const report = await completedJob('atlas_dose', () => click('[data-atlas=dose]'), 'Multi-step direct measurement');
  assert.equal(report.execution.execution_precision, 'native');
  assert.equal(report.summary.same_execution, false);
  assert.equal(report.weights[0].tensor, top.tensor);
  assert.deepEqual(report.weights[0].indices, top.indices);
  assert.deepEqual(report.examples.map(example => example.group), ['Arithmetic', 'Arithmetic']);
  assert.deepEqual(report.weights[0].curves.map(curve => curve.points.map(point => point.fraction)),
    [[0.1, 0.5, 1], [0.1, 0.5, 1]]);
  const route = '/atlas/' + scan.id;
  assert.equal((await api(route + '/validations/' + report.id)).weights[0].curves.length, 2);
  await waitUntil(() => $('#atlas-dose-example')?.options.length === 2, 'Dose chart offers both measured examples');
  assert.match($('.atlas-dose-report').textContent, /Measured response|Measured direction changed/);
  choose('#atlas-dose-example', String(report.examples[1].example_index), $);
  choose('#atlas-dose-point', '2', $);
  assert.equal($('#atlas-dose-point option[selected]').getAttribute('value'), '2');
  assert.ok($('.atlas-dose-prompt').textContent.includes(report.examples[1].prompt));
  assert.equal($('[data-disclosure=atlas-dose-values] tbody').querySelectorAll('tr').length, 4);
  const tokenCurve = report.weights[0].curves.find(curve => curve.points.some(point => point.token_changes.length));
  assert.ok(tokenCurve, 'The measured sample contains next-token effects');
  const tokenPoint = tokenCurve.points.findIndex(point => point.token_changes.length);
  const token = tokenCurve.points[tokenPoint].token_changes[0];
  choose('#atlas-dose-example', String(tokenCurve.example_index), $);
  choose('#atlas-dose-point', String(tokenPoint + 1), $);
  const tokenTable = $('[data-disclosure=atlas-dose-tokens]');
  assert.match(tokenTable.textContent, /first-token probabilities/);
  assert.match(tokenTable.textContent, /percentage points/);
  assert.equal(tokenTable.querySelector('tbody code').textContent, token.text !== null ? JSON.stringify(token.text) : String(token.id));
  assert.match(tokenTable.querySelector('tbody td').textContent, /%$/);

  choose('#atlas-validation-group', 'Arithmetic', $);
  await submit('#atlas-validation-search');
  await waitUntil(() => $('.atlas-validation-results [data-atlas=validation-hit]'),
    'Saved measurements appear under the behavior filter');
  assert.match($('.atlas-validation-results [data-atlas=validation-hit]').textContent, /Arithmetic/);
  click('.atlas-validation-results [data-atlas=validation-hit]');
  await waitUntil(() => $('#atlas-dose-example')?.options.length === 2, 'A saved measurement reopens its curve');

  input('#atlas-sample-size', 4);
  input('#atlas-sample-seed', 41);
  const sample = await completedJob('atlas_dose', () => submit('#atlas-sample'), 'Stratified sample validation');
  assert.equal(sample.sampling.seed, 41);
  assert.equal(sample.sampling.sample_size, 4);
  assert.ok(sample.weights.every(weight => weight.stratum.family && weight.stratum.magnitude));
  await waitUntil(() => $('.atlas-validation-results')?.textContent.includes('Layer sample'),
    'The saved validation index includes the layer sample');

  await waitUntil(() => $('.atlas-results [data-atlas=result][data-index="1"]'), 'Two ranked weights for a pair');
  click('.atlas-results [data-atlas=result][data-index="0"]');
  await waitUntil(() => $('#atlas-detail .atlas-address')?.textContent === address
    && $('#atlas-detail [data-atlas=pin]'), 'First weight available for pairing');
  click('#atlas-detail [data-atlas=pin]');
  click('.atlas-results [data-atlas=result][data-index="1"]');
  const second = search.hits[1];
  const secondAddress = second.tensor + '[' + second.indices.join(', ') + ']';
  await waitUntil(() => $('#atlas-detail .atlas-address')?.textContent === secondAddress
    && $('#atlas-detail [data-atlas=pin]'), 'Second weight available for pairing');
  click('#atlas-detail [data-atlas=pin]');
  choose('#atlas-dose-examples', 'selected', $);
  const pair = await completedJob('atlas_dose', () => click('[data-atlas=dose-pair]'), 'Direct pair interaction');
  assert.deepEqual(pair.pairs.map(item => item.members), [[0, 1]]);
  const { joint_delta, individual_deltas, interaction } = pair.pairs[0].observations[0];
  assert.ok(Math.abs(interaction - (joint_delta - individual_deltas[0] - individual_deltas[1])) < 1e-12);
  await waitUntil(() => $('[data-disclosure=atlas-dose-pairs]')?.textContent.includes('Interaction'),
    'Pair report shows its measured interaction');

  const searchMeasuredPhrase = async (phrase, filter, minFraction) => {
    const start = uiRequests.length;
    input('#atlas-query', phrase);
    await submit('#atlas-search');
    await waitUntil(() => uiRequests.slice(start).some(request => request.path === '/api' + route + '/validations'
      && request.query?.filter === filter && request.query.min_fraction === minFraction)
      && $('.atlas-validation-results'), 'Natural-language search returns saved ' + filter + ' evidence');
    assert.equal($('#atlas-validation-filter option[selected]').getAttribute('value'), filter);
    assert.equal(uiRequests.slice(start).some(request => request.path === '/api/jobs' && request.method === 'POST'), false);
  };
  await searchMeasuredPhrase('Show weights whose measured effects are opposite to the scan estimate', 'reverse', '0');
  await searchMeasuredPhrase('50% \uc774\uc0c1 \uac00\uc911\uce58\ub97c \uac10\uc18c\uc2dc\ucf30\uc744 \ub54c \uae09\uaca9\ud558\uac8c \ubcc0\ud558\ub294 \uac00\uc911\uce58', 'jump', '0.5');
  assert.equal($('#atlas-validation-fraction').value, '50');
  const requestCount = uiRequests.length;
  click('[data-atlas=new-prompts]');
  await waitUntil(() => $('#impact-plan')?.textContent.includes(address), 'Prepare fresh examples for top matches');
  const seenPrompts = new Set(scan.examples.map(row => row.prompt.trim()));
  const split = i => $(`#impact-plan [data-part=split][data-row="${i}"]`)?.value;
  assert.deepEqual([0,1,2,3,4].map(split), ['discover','holdout','control','discover','holdout']);
  for (const i of [1,2,4]) {
    const value = $(`#impact-plan [data-part=prompt][data-row="${i}"]`).value.trim();
    assert.ok(value && !seenPrompts.has(value));
  }
  assert.equal(uiRequests.slice(requestCount).some(r => r.path === '/api/jobs' && r.method === 'POST'), false);
  assert.equal((await api('/state')).model.revision, initial.model.revision);
  assert.deepEqual((await api('/patch')).edits, []);
}
