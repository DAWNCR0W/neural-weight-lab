/* Review the exact assistant request before sending it to a provider. */
window.NWLAssistant = function ({api, esc, icon, onPlan}) {
  const t = window.NWLI18n?.translator('assistant')
    ?? ((key, values = {}) => key.replace(/\{(\w+)\}/g, (placeholder, name) => values[name] ?? placeholder));
  const locale = () => window.NWLI18n?.locale || 'en';
  const dialogId = 'nwl-assistant';
  const dialog = () => document.getElementById(dialogId);
  const field = id => document.getElementById('na-' + id);
  const session = {draft:null, opener:null, key:''};
  let bound = null;

  function view() {
    return `<dialog id="${dialogId}" aria-labelledby="na-heading"></dialog>`;
  }

  const button = (action, label, attributes = '') =>
    `<button type="button" data-na="${action}" ${attributes}>${label}</button>`;
  const isFiniteNumber = n => typeof n === 'number' && Number.isFinite(n);
  const numeric = n => isFiniteNumber(n) ? n : undefined;
  const text = (value, size = 512) => typeof value === 'string' ? value.slice(0, size) : undefined;
  const provider = s => s.providers?.find(item => item.id === s.provider);

  function makeEvidence(source) {
    const report = source?.report || source;
    const contexts = report?.contexts;
    if (!Array.isArray(contexts) || !contexts.length) return null;
    if (!['full_model_replay', 'analytic_output'].includes(report.method)) return null;
    return {
      method:report.method,
      tensor:text(report.tensor, 512),
      indices:Array.isArray(report.indices) ? report.indices.slice(0, 32) : undefined,
      current:numeric(report.current),
      value:numeric(report.value),
      target:text(contexts[0]?.before?.target?.token),
      contexts:contexts.slice(0, 8).map(row => ({
        prompt:text(row.prompt, 8192),
        before_token:text(row.before?.top?.token),
        after_token:text(row.after?.top?.token),
        target_before:numeric(row.before?.target?.probability),
        target_after:numeric(row.after?.target?.probability),
        target_change:numeric(row.target_change),
        target_log_probability_change:numeric(row.target_log_probability_change),
        top_changed:typeof row.top_changed === 'boolean' ? row.top_changed : undefined,
        tv_distance:numeric(row.total_variation ?? row.tv_distance),
        most_affected:row.most_affected ? {
          token:text(row.most_affected.token),
          change:numeric(row.most_affected.change)
        } : undefined,
      })),
      continuation:report.generation && typeof report.generation.before === 'string'
        && typeof report.generation.after === 'string' ? {
        before:text(report.generation.before, 2048), after:text(report.generation.after, 2048)
      } : undefined,
    };
  }

  function withoutText(evidence) {
    const {method, tensor, indices, current, value} = evidence;
    return {
      method, tensor, indices, current, value,
      contexts:evidence.contexts.map(row => {
        const {target_before, target_after, target_change, target_log_probability_change, top_changed, tv_distance} = row;
        return {target_before, target_after, target_change, target_log_probability_change, top_changed, tv_distance,
          ...(row.most_affected ? {most_affected:{change:row.most_affected.change}} : {})};
      }),
    };
  }

  function providerFields(s) {
    const selected = provider(s);
    return `<div class="na-fields">
      <label for="na-provider">${t('Provider')}
        <select id="na-provider" ${s.loading || s.busy ? 'disabled' : ''}>
          <option value="">${t('Choose a provider')}</option>
          ${(s.providers || []).map(item => `<option value="${esc(item.id)}"
            ${item.id === s.provider ? 'selected' : ''} ${item.available ? '' : 'disabled'}>
            ${esc(item.available ? t(item.label) : t('{provider} (unavailable)', {provider:t(item.label)}))}
          </option>`).join('')}
        </select>
      </label>
      <label for="na-model">${t('Assistant model')}
        <input id="na-model" type="text" value="${esc(s.model)}"
          placeholder="${esc(selected?.default_model || t('Provider default'))}"
          maxlength="104" autocomplete="off" spellcheck="false" ${!selected || s.busy ? 'disabled' : ''}>
      </label>
    </div>
    ${selected?.external ? `<div class="na-credential">
      <label for="na-key">${selected.key_configured ? t('API key override (optional)') : t('Provider API key')}
        <input id="na-key" type="password" autocomplete="off" spellcheck="false"
          maxlength="1024" aria-describedby="na-key-help" ${s.busy ? 'disabled' : ''}>
      </label>
      <p id="na-key-help">${selected.key_configured ? t('A server key is already configured.') + ' ' : ''}${t('The key you enter is held in memory until you close this window or change providers.')}</p>
    </div>` : ''}
    ${selected && !selected.external ? `<p class="na-local">${t('This provider runs at the local endpoint configured on the server.')}</p>` : ''}`;
  }

  function taskFields(s) {
    if (s.mode === 'explain') {
      if (!s.evidence) return `<p class="na-notice">${t('Run a model check in Weight Studio, then open AI explanation from that result.')}</p>`;
      return `<div class="na-evidence">
        <strong>${t('Measured result')}</strong>
        <code>${esc(s.evidence.tensor || '')}${s.evidence.indices ? '[' + esc(s.evidence.indices.join(', ')) + ']' : ''}</code>
        <label class="na-check"><input type="checkbox" id="na-text" ${s.includeText ? 'checked' : ''} ${s.busy ? 'disabled' : ''}>
          ${t('Include prompt, token and continuation text')}
        </label>
        <p>${t('By default, the assistant receives the coordinate and numeric results. Preview the request to see what will be shared.')}</p>
      </div>`;
    }
    return `<label for="na-goal">${t('What behavior do you want to test?')}
      <textarea id="na-goal" rows="3" maxlength="2048"
        placeholder="${esc(t('Example: Can a single weight make London outrank Paris on a France capital prompt while preserving an unrelated answer?'))}"
        ${s.busy ? 'disabled' : ''}>${esc(s.goal)}</textarea>
    </label>`;
  }

  function requestView(s) {
    const review = s.preview;
    if (!review) return '';
    return `<section class="na-preview" data-na="request" aria-labelledby="na-review-title">
      <header class="na-review-head">
        <div><h3 id="na-review-title" tabindex="-1">${t('Review the request')}</h3>
        <div>${esc(review.model)} <span class="na-divider" aria-hidden="true">/</span>
          ${review.external ? t('External provider') : t('Local provider')}</div></div>
        ${icon(review.external ? 'arrow' : 'cpu')}
      </header>
      <p>${review.external ? t('Sending shares this payload with the provider and may use your API quota.')
        : t('Sending delivers this payload to the configured local endpoint.')}</p>
      <code class="na-endpoint">${esc(review.endpoint)}</code>
      <details open>
        <summary>${t('Exact request body')}</summary>
        <pre tabindex="0" aria-label="${esc(t('Exact request body'))}">${esc(JSON.stringify(review.request, null, 2))}</pre>
      </details>
      ${review.redactions ? `<p>${esc(t('Sensitive-looking items masked by the server: {count}', {count:review.redactions}))}</p>` : ''}
      <div class="na-actions">
        ${button('send', t(review.external ? 'Send to provider' : 'Run on local provider'),
          `class="primary" ${sendReady(s) ? '' : 'disabled'}`)}
      </div>
      ${review.external && !provider(s)?.key_configured ? `
        <p data-na="key-needed" ${session.key.trim() ? 'hidden' : ''}>${t('Enter an API key above to send this request.')}</p>` : ''}
    </section>`;
  }

  function resultView(s) {
    const reply = s.reply;
    if (!reply) return '';
    const result = reply.result;
    const list = (items, heading) => items?.length
      ? `<div><h4>${t(heading)}</h4><ul>${items.map(item => `<li>${esc(item)}</li>`).join('')}</ul></div>` : '';
    const example = (label, value) => `<div><dt>${t(label)}</dt><dd><samp>${esc(value)}</samp></dd></div>`;
    return `<section class="na-result" data-na="result">
      <h3 id="na-result-title" tabindex="-1">${t(s.mode === 'plan' ? 'Experiment draft' : 'AI explanation')}</h3>
      <p class="na-model-label">${esc(reply.model)}</p>
      ${s.mode === 'plan' ? `<dl>
          ${example('Prompt', result.prompt)}
          ${example('Target continuation', result.target)}
          ${result.comparisons?.length ? `<div><dt>${t('Comparison prompts')}</dt>
            <dd>${result.comparisons.map(item => `<samp>${esc(item)}</samp>`).join('')}</dd></div>` : ''}
        </dl>
        ${list(result.notes, 'Design notes')}
        ${button('plan', t('Review draft in Weight Studio'), `class="primary" ${s.busy ? 'disabled' : ''}`)}` :
        `<p class="na-summary">${esc(result.summary)}</p>
        ${list(result.findings, 'Findings')}
        ${list(result.limitations, 'Limits of the evidence')}`}
    </section>`;
  }

  function paint(focusId) {
    const node = dialog();
    const s = session.draft;
    if (!node || !s) return;
    const wasOpen = node.open;
    const scroll = node.querySelector('.na-body')?.scrollTop || 0;
    const heading = s.mode === 'explain' ? 'Explain this result' : 'Draft an experiment';
    const language = locale();
    if (s.sentBody && s.sentBody.language !== language) {
      s.preview = s.sentBody = null;
      s.error = 'The language changed. Preview the request again.';
    }
    node.lang = language;
    const replacedKeyInput = node.querySelector('#na-key');
    if (replacedKeyInput) replacedKeyInput.value = '';
    node.innerHTML = `<header class="na-header">
      <h2 id="na-heading" tabindex="-1">${t(heading)}</h2>
      ${button('close', icon('cross'), `class="ghost icon-button" aria-label="${esc(t('Close AI assistant'))}"`)}
    </header>
    <div class="na-body">
      ${s.loading ? `<p role="status">${t('Loading provider options\u2026')}</p>` : `
        ${s.providers ? `${taskFields(s)}${providerFields(s)}` : ''}
        ${s.error ? `<p class="na-error" id="na-error" tabindex="-1" role="alert">${esc(displayError(s.error))}</p>` : ''}
        ${!s.providers ? button('reload', t('Retry provider options')) : `
          <div class="na-actions">
            ${button('preview', t(s.preview || s.reply ? 'Review another request' : 'Preview request'),
              `class="${s.preview || s.reply ? '' : 'primary'}" ${previewReady(s) ? '' : 'disabled'}`)}
          </div>
          <p id="na-status" role="status">${s.status ? esc(t(s.status)) : ''}</p>
          ${requestView(s)}
          ${resultView(s)}`}`}
    </div>`;
    if (field('key')) field('key').value = session.key;
    if (!wasOpen) node.showModal();
    node.querySelector('.na-body').scrollTop = scroll;
    const focused = focusId ? field(focusId) : !wasOpen ? field('heading') : null;
    if (focused) focused.focus({preventScroll:!['review-title', 'result-title', 'error'].includes(focusId)});
  }

  function previewReady(s) {
    return Boolean(provider(s)?.available && !s.busy &&
      (s.mode === 'explain' ? s.evidence : s.goal.trim()));
  }

  function sendReady(s) {
    const p = provider(s);
    return Boolean(s.preview && s.sentBody?.language === locale() && !s.busy && p?.available &&
      (!p.external || p.key_configured || session.key.trim()));
  }

  function errorText(error) {
    const raw = String(error?.message || 'The assistant request failed.');
    const key = session.key.trim();
    return key ? raw.split(key).join('[redacted]') : raw;
  }

  function displayError(message) {
    const providerKey = /^Enter the (OpenAI|Anthropic|Gemini) API key or configure its workbench environment variable\.$/.exec(message);
    if (providerKey) {
      return t('Enter the {provider} API key or configure its workbench environment variable.', {provider:providerKey[1]});
    }
    const providerStatus = /^The assistant provider returned HTTP (\d+)\. Check the model and try again\.$/.exec(message);
    if (providerStatus) {
      return t('The assistant provider returned HTTP {status}. Check the model and try again.', {status:providerStatus[1]});
    }
    const unreadable = /^The server returned an unreadable response \((\d+)\)\.$/.exec(message);
    if (unreadable) {
      return t('The server returned an unreadable response ({status}).', {status:unreadable[1]});
    }
    return t(message);
  }

  function clearCredential(node = dialog()) {
    session.key = '';
    const key = node?.querySelector('#na-key');
    if (key) key.value = '';
  }

  function containsKey(value, key) {
    if (typeof value === 'string') return value.includes(key);
    return Boolean(value && typeof value === 'object' &&
      Object.values(value).some(item => containsKey(item, key)));
  }

  function guardRequestText(s, body) {
    const key = session.key.trim();
    if (!key || !containsKey([body.goal, body.model, body.evidence, s.preview?.request], key)) {
      return true;
    }
    s.preview = s.sentBody = s.reply = null;
    s.error = 'The API key also appears in the request. Remove it from the goal, model name, or shared examples and preview again.';
    paint('error');
    return false;
  }

  function invalidate(s) {
    s.preview = s.sentBody = s.reply = null;
    s.error = s.status = '';
    const node = dialog();
    node.querySelectorAll('[data-na="request"], [data-na="result"], #na-error').forEach(item => item.remove());
    field('status').textContent = '';
    // Leave the edited field in place, including while an IME is composing.
    const control = node.querySelector('[data-na="preview"]');
    control.disabled = !previewReady(s);
    control.classList.add('primary');
    control.textContent = t('Preview request');
  }

  async function loadProviders(s) {
    s.loading = true;
    s.error = '';
    paint('heading');
    try {
      const response = await api('/assistant/providers');
      if (session.draft !== s) return;
      s.providers = response.providers;
      s.provider = s.providers.find(item => !item.external && item.available)?.id || '';
    } catch (error) {
      if (session.draft === s) s.error = errorText(error);
    } finally {
      if (session.draft === s) {
        const maintainClose = document.activeElement?.dataset.na === 'close';
        s.loading = false;
        paint(maintainClose ? null : s.error ? 'error' : s.mode === 'plan' ? 'goal' : 'provider');
        if (maintainClose) dialog()?.querySelector('[data-na="close"]')?.focus({preventScroll:true});
      }
    }
  }

  function requestBody(s) {
    const body = {provider:s.provider, task:s.mode === 'plan' ? 'design' : 'explain',
      language:locale()};
    if (s.model.trim()) body.model = s.model.trim();
    if (s.mode === 'plan') body.goal = s.goal;
    else {
      body.include_text = s.includeText;
      body.evidence = s.includeText ? s.evidence : withoutText(s.evidence);
    }
    return body;
  }

  async function preview(s) {
    if (!previewReady(s)) return;
    const body = requestBody(s);
    if (!guardRequestText(s, body)) return;
    s.preview = s.sentBody = s.reply = null;
    s.error = '';
    s.status = 'Preparing a preview on this server\u2026';
    s.busy = true;
    paint('heading');
    try {
      const result = await api('/assistant/preview', body);
      if (session.draft !== s) return;
      s.preview = result;
      s.sentBody = body;
    } catch (error) {
      if (session.draft === s) s.error = errorText(error);
    } finally {
      if (session.draft === s) {
        s.busy = false;
        s.status = '';
        paint(s.preview ? 'review-title' : 'error');
      }
    }
  }

  async function send(s) {
    if (!sendReady(s)) return;
    if (!guardRequestText(s, s.sentBody)) return;
    const body = {...s.sentBody, preview_id:s.preview.preview_id};
    const key = session.key.trim();
    const headers = key && provider(s)?.external ? {'X-NWL-Assistant-Key':key} : undefined;
    s.preview = s.sentBody = null;
    s.error = '';
    s.status = 'Waiting for the assistant provider\u2026';
    s.busy = true;
    paint('heading');
    try {
      const reply = await api('/assistant/run', body, headers);
      if (session.draft === s) s.reply = reply;
    } catch (error) {
      if (session.draft === s) s.error = errorText(error);
    } finally {
      if (session.draft === s) {
        s.busy = false;
        s.status = '';
        paint(s.reply ? 'result-title' : 'error');
      }
    }
  }

  function close({restoreFocus = true} = {}) {
    const opener = session.opener;
    const node = dialog();
    session.draft = session.opener = null;
    clearCredential(node);
    if (node?.open) node.close();
    node?.replaceChildren();
    if (restoreFocus) {
      const target = opener?.isConnected ? opener : document.getElementById('main');
      target?.focus({preventScroll:true});
    }
  }

  async function importPlan(s) {
    if (!s.reply || s.busy) return;
    const {prompt, target, comparisons} = s.reply.result;
    s.busy = true;
    try {
      await onPlan({prompt, target, comparisons});
      if (session.draft === s) close({restoreFocus:false});
      if (session.draft === null) document.getElementById('ws-prompt')?.focus();
    } catch (error) {
      if (session.draft === s) {
        s.error = errorText(error);
        s.busy = false;
        paint('error');
      }
    }
  }

  function bind() {
    const node = dialog();
    if (!node) {
      if (bound) clearCredential(bound);
      bound = null;
      if (session.draft) close({restoreFocus:false});
      return;
    }
    if (bound === node) return;
    if (bound) clearCredential(bound);
    bound = node;
    node.addEventListener('click', event => {
      const control = event.target.closest('[data-na]');
      const s = session.draft;
      if (!control || !s || control.disabled) return;
      if (control.dataset.na === 'close') close();
      if (control.dataset.na === 'reload') loadProviders(s);
      if (control.dataset.na === 'preview') preview(s);
      if (control.dataset.na === 'send') send(s);
      if (control.dataset.na === 'plan') importPlan(s);
    });
    node.addEventListener('input', event => {
      const s = session.draft;
      if (!s || s.busy) return;
      if (event.target === field('key')) {
        session.key = event.target.value;
        const sendButton = node.querySelector('[data-na="send"]');
        if (sendButton) sendButton.disabled = !sendReady(s);
        const keyHelp = node.querySelector('[data-na="key-needed"]');
        if (keyHelp) keyHelp.hidden = Boolean(session.key.trim());
        return;
      }
      if (event.target === field('model')) s.model = event.target.value;
      else if (event.target === field('goal')) s.goal = event.target.value;
      else return;
      invalidate(s);
    });
    node.addEventListener('change', event => {
      const s = session.draft;
      if (!s || s.busy) return;
      if (event.target === field('provider')) {
        s.provider = event.target.value;
        s.model = '';
        clearCredential(node);
        s.preview = s.sentBody = s.reply = null;
        s.error = s.status = '';
        paint('provider');
      } else if (event.target === field('text')) {
        s.includeText = event.target.checked;
        invalidate(s);
      }
    });
    node.addEventListener('keydown', event => {
      if (event.key === 'Escape') event.stopPropagation();
    });
    node.addEventListener('cancel', event => {
      event.preventDefault();
      close();
    });
    node.addEventListener('close', () => {
      if (bound === node && !node.open && session.draft) close();
    });
    if (session.draft) paint();
  }

  async function open(mode = 'plan', report = null) {
    close({restoreFocus:false});
    session.opener = document.activeElement;
    const s = {mode:mode === 'explain' ? 'explain' : 'plan', evidence:makeEvidence(report),
      goal:'', model:'', provider:'', providers:null, includeText:false, error:'', status:'',
      preview:null, sentBody:null, reply:null, busy:false, loading:true};
    session.draft = s;
    bind();
    await loadProviders(s);
  }

  return {view, bind, open};
};
