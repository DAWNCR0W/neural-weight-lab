import assert from 'node:assert/strict';

export async function checkAssistant({ $, api, click, input, idle, waitUntil, window }) {
  if (!$('[data-ws=ai-plan]')) {
    click('.side-nav [data-tab=studio]');
    await idle();
  }
  if (!$('[data-ws=ai-explain]')) {
    await waitUntil(() => $('#ws-run') && !$('#ws-run').disabled, 'Studio demo prompt ready');
    click('#ws-run');
    await waitUntil(() => $('[data-ws=ai-explain]'), 'Studio shows a verified demo result');
  }
  const patch = await api('/patch');
  const origin = window.location.origin;
  const fetch = window.fetch;
  const requests = [];
  window.fetch = (resource, options = {}) => {
    const url = new URL(resource, origin);
    requests.push({url, headers: new window.Headers(options.headers)});
    assert.equal(url.origin, origin, 'Assistant smoke allows only the local test server');
    assert.notEqual(url.pathname, '/api/assistant/run', 'Preview must never send a provider request');
    return fetch(resource, options);
  };
  const change = element => element.dispatchEvent(new window.Event('change', { bubbles: true }));
  const chooseProvider = name => {
    const select = $('#na-provider');
    select.value = name;
    change(select);
  };
  const open = async action => {
    const control = $(`[data-ws=${action}]`);
    control.focus();
    click(`[data-ws=${action}]`);
    await waitUntil(() => $('#nwl-assistant')?.open && $('#na-provider option[value=openai]'),
      'Assistant dialog and local provider options');
    chooseProvider('openai');
    return control;
  };
  const preview = async () => {
    click('[data-na=preview]');
    await waitUntil(() => $('[data-na=request] pre'), 'Exact assistant request preview');
    return JSON.parse($('[data-na=request] pre').textContent);
  };

  try {
    const draft = await open('ai-plan');
    assert.equal($('[data-na=preview]').disabled, true, 'A draft preview requires an experiment goal');
    assert.equal($('[data-na=send]'), null, 'Sending requires reviewing a preview');
    input('#na-key', 'synthetic-preview-only-key');
    input('#na-goal', 'Check an answer with synthetic-preview-only-key');
    click('[data-na=preview]');
    assert.ok($('#na-error')?.textContent.includes('API key'));
    assert.ok(requests.every(request => request.url.pathname !== '/api/assistant/preview'),
      'A key in the form content is blocked before requesting a local preview');

    input('#na-goal', 'Check a capitals answer. Reference https://example.invalid/synthetic');
    const design = await preview();
    assert.equal(design.store, false);
    assert.deepEqual(JSON.parse(design.input[0].content), {
      goal: 'Check a capitals answer. Reference [redacted]',
    }, 'The request shown to the user already masks sensitive-looking text');
    assert.equal($('#na-key').value, 'synthetic-preview-only-key');
    assert.ok(!JSON.stringify(design).includes('synthetic-preview-only-key'));
    assert.equal(requests.findLast(request => request.url.pathname === '/api/assistant/preview')
      .headers.has('X-NWL-Assistant-Key'), false, 'The preview request carries no provider credential');

    input('#na-key', 'capitals answer');
    click('[data-na=send]');
    assert.ok($('#na-error')?.textContent.includes('API key'));
    assert.equal($('[data-na=request]'), null,
      'A key added after preview cannot be sent when it matches request content');
    assert.ok(requests.every(request => request.url.pathname !== '/api/assistant/run'));

    input('#na-key', 'synthetic-preview-only-key');
    await preview();
    chooseProvider('anthropic');
    assert.equal($('#na-key').value, '', 'Changing providers clears the credential');
    assert.equal($('[data-na=request]'), null, 'Changing providers invalidates the previous preview');
    click('[data-na=close]');
    assert.equal($('#nwl-assistant').open, false);
    assert.equal(window.document.activeElement, draft);

    const explain = await open('ai-explain');
    assert.equal($('#na-key').value, '', 'Reopening starts without the previous credential');
    assert.equal($('#na-text').checked, false);
    const numeric = JSON.parse((await preview()).input[0].content);
    assert.equal(numeric.method, 'full_model_replay');
    assert.ok(numeric.tensor && numeric.indices.length > 0);
    assert.ok(Number.isFinite(numeric.contexts[0].target_before));
    assert.ok(Number.isFinite(numeric.contexts[0].target_after));
    assert.ok(!('target' in numeric) && !('continuation' in numeric));
    assert.ok(numeric.contexts.every(row => !('prompt' in row)
      && !('before_token' in row) && !('after_token' in row)
      && !(row.most_affected && 'token' in row.most_affected)),
    'Measured evidence shares only numeric observations by default');

    $('#na-text').checked = true;
    change($('#na-text'));
    assert.equal($('[data-na=request]'), null, 'Including text requires a fresh preview');
    const withText = JSON.parse((await preview()).input[0].content);
    assert.equal(withText.contexts[0].prompt, $('#ws-prompt').value,
      'Opting in includes the exact Studio prompt');
    assert.ok('before_token' in withText.contexts[0] && 'after_token' in withText.contexts[0]);
    $('#nwl-assistant').dispatchEvent(new window.Event('cancel', { cancelable: true }));
    assert.equal($('#nwl-assistant').open, false, 'Escape cancels the dialog');
    assert.equal(window.document.activeElement, explain);

    await open('ai-plan');
    input('#na-key', 'synthetic-rerender-only-key');
    const detachedKey = $('#na-key');
    window.eval('render()');
    assert.equal($('#nwl-assistant').open, true, 'An app render preserves the open dialog');
    assert.equal(detachedKey.value, '', 'An app render clears the detached input');
    assert.equal($('#na-key').value, '', 'The rebuilt dialog starts without the old key');
    input('#na-key', 'synthetic-native-close-only-key');
    const closedKey = $('#na-key');
    $('#nwl-assistant').close();
    await waitUntil(() => !$('#na-key'), 'Native dialog close clears assistant contents');
    assert.equal(closedKey.value, '', 'Native close erases the input value');

    assert.equal(requests.filter(request => request.url.pathname === '/api/assistant/preview').length, 4);
    assert.ok(requests.every(request => request.url.pathname !== '/api/assistant/run'));
    const after = await api('/patch');
    assert.equal(after.revision, patch.revision, 'Assistant previews leave the model revision unchanged');
    assert.deepEqual(after.edits, patch.edits, 'Assistant previews leave the overlay untouched');
  } finally {
    window.fetch = fetch;
  }
}
