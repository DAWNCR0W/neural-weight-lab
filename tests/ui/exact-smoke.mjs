import assert from 'node:assert/strict';

function choose($, selector, value) {
  const field = $(selector);
  assert.ok(field, 'Missing field ' + selector);
  let disclosure = field.closest('details');
  while (disclosure) {
    disclosure.open = true;
    disclosure = disclosure.parentElement?.closest('details');
  }
  field.value = value;
  field.dispatchEvent(new field.ownerDocument.defaultView.Event('change', { bubbles: true }));
}

export async function checkExact({ $, api, click, input, submit, idle, waitUntil }) {
  async function after(kind, action, label, expected = 'succeeded') {
    const before = new Set((await api('/jobs')).jobs.filter(job => job.kind === kind).map(job => job.id));
    await action();
    let job;
    await waitUntil(async () => {
      job = (await api('/jobs')).jobs.find(item => item.kind === kind && !before.has(item.id));
      if (job?.status === 'failed') throw new Error(job.error);
      return job?.status === expected;
    }, label);
    return await api('/jobs/' + job.id);
  }

  const checkpoint = await api('/state');
  click('.side-nav [data-tab=atlas]');
  await idle();
  await waitUntil(() => $('#exact-mode') && $('#atlas-new-scan') && !$('#atlas-new-scan').disabled,
    'Exact analysis is available beside estimates');
  click('#exact-mode');
  await waitUntil(() => $('#exact-preset option[value="0"]') && $('#exact-start') && !$('#exact-start').disabled,
    'Exact form is enabled once the library and presets have loaded');
  choose($, '#exact-preset', '0');
  assert.ok($('#exact-example-0-target').value, 'Presets load editable continuations');
  input('#exact-name', 'Exact demo coverage');
  input('#exact-cases', 32);
  const advanced = $('[data-disclosure="exact-advanced-draft"]');
  advanced.open = true;
  input('#exact-tensor', 'head.weight');
  const pilot = (await after('atlas_exact', () => submit('#exact-plan'), 'A bounded pilot publishes evidence')).result;
  assert.equal(pilot.completed, 32);
  assert.equal(pilot.complete, false);
  assert.ok(pilot.pending > 0);
  const numericSources = Object.entries(pilot.counts).filter(([, value]) => value > 0);
  assert.ok(numericSources.every(([source]) => ['head', 'tail', 'full', 'batch', 'replay', 'zero'].includes(source)));
  const route = '/exact/' + pilot.id;
  const details = await api(route);
  const head = details.tensors.find(tensor => tensor.tensor === 'head.weight');
  assert.ok(head, 'The checkpoint’s output tensor is part of exact coverage');
  await waitUntil(() => $('#exact-scan')?.value === pilot.id && $('#exact-search button[type=submit]') &&
    !$('#exact-search button[type=submit]').disabled, 'Saved partial run can be searched');
  assert.match($('.exact-coverage').textContent, /Partial coverage/);

  choose($, '#exact-search-target', pilot.examples[0].group);
  assert.equal($('#exact-search-source').value, 'preferred');
  input('#exact-search-examples', '1');
  input('#exact-search-query', 'head.weight');
  const search = (await after('atlas_exact_search', () => submit('#exact-search'), 'Search saved exact effects')).result;
  assert.ok(search.searched > 0 && search.searched < search.total);
  assert.ok(search.hits.length > 0);
  assert.ok(search.hits.every(hit => hit.source !== 'pending' && hit.source !== 'linear'));
  await waitUntil(() => $('#exact-hits-heading') && $('[data-exact="open-hit"]'), 'Search results expose exact sources');
  click('[data-exact="open-hit"]');
  await waitUntil(() => $('#exact-profile-result'), 'Ranked hit links to exact per-example evidence');
  assert.match($('#exact-profile-result').textContent, /Change in mean log probability/);

  const first = search.hits[0];
  const expectedCoordinate = first.tensor + '[' + first.indices.join(', ') + ']';
  assert.ok($('[data-exact="check-coordinate"]'), 'Formula evidence can be checked with the full model');
  const checked = (await after('atlas_exact', () => click('[data-exact="check-coordinate"]'),
    'Pair with an independent full forward')).result;
  assert.ok(checked.checked_now > 0);
  await waitUntil(() => $('#exact-profile-result')?.textContent.includes('Paired full forward') &&
    !$('#exact-lookup button[type=submit]').disabled, 'Paired values appear in the same weight profile');
  assert.ok($('#exact-profile-result').textContent.includes(expectedCoordinate));

  const beyond = head.shape.map(size => size - 1);
  input('#exact-targetAddress-tensor', head.tensor);
  input('#exact-targetAddress-indices', beyond.join(','));
  await submit('#exact-lookup');
  await waitUntil(() => $('#exact-profile-result')?.textContent.includes(beyond.join(', ')) &&
    $('[data-exact="measure-coordinate"]'), 'An unobserved coordinate shows pending examples');
  assert.match($('#exact-profile-result').textContent, /Pending/);
  await after('atlas_exact', () => click('[data-exact="measure-coordinate"]'), 'Measure selected pending coordinate');
  await waitUntil(() => $('#exact-profile-result') && !$('[data-exact="measure-coordinate"]') && !$('#exact-lookup button[type=submit]').disabled,
    'Pending labels are replaced with measured evidence');

  const previous = (await api(route)).completed;
  click('#exact-continue');
  input('#exact-resume-cases', 8);
  const next = (await after('atlas_exact', () => submit('#exact-resume-plan'), 'Continue with an additional bounded run')).result;
  assert.equal(next.id, pilot.id);
  assert.equal(next.added, 8);
  assert.equal(next.completed, previous + 8);
  await waitUntil(() => $('#exact-search') && $('#exact-continue') && !$('#exact-continue').disabled,
    'Resumed results are ready to search');

  click('#exact-continue');
  choose($, '#exact-resume-scope', 'all');
  input('#exact-resume-tensor', '');
  const interrupted = await after('atlas_exact', async () => {
    await submit('#exact-resume-plan');
    await waitUntil(() => $('#exact-pause') && !$('#exact-pause').disabled, 'A run exposes pause control');
    click('#exact-pause');
  }, 'Pausing stops the run and preserves evidence', 'cancelled');
  assert.notEqual(interrupted.status, 'succeeded');
  await waitUntil(() => $('#exact-scan')?.value === pilot.id && !$('#exact-continue').disabled,
    'The paused analysis remains resumable');
  assert.ok((await api(route)).completed >= next.completed);
  assert.equal((await api('/state')).model.revision, checkpoint.model.revision);
  assert.deepEqual((await api('/patch')).edits, []);

  click('#atlas-estimate-mode');
  await waitUntil(() => $('[data-atlas="exact-results"]') && ! $('[data-atlas="exact-results"]').disabled,
    'Existing ranked results can seed a targeted exact run');
  click('[data-atlas="exact-results"]');
  await waitUntil(() => $('#exact-scope')?.value === 'priorities' && $('[data-disclosure="exact-priority"]'),
    'Top ranked coordinates prefill the selected weights without starting a run');
  click('#atlas-estimate-mode');
}
