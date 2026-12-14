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
  await waitUntil(() => $('#atlas-new-scan'), 'Weight Atlas entry point');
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
