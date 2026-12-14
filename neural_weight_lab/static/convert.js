/* Inspect a local source, convert it in a background job, and open the saved copy. */
window.NWLConvert = function ({api, state, esc, icon, render, toast, action, openModel, loadModels}) {
  const t = window.NWLI18n?.translator('convert') ?? (key => key);
  const stopped = job => ['succeeded', 'failed', 'cancelled'].includes(job?.status);
  const storageKey = 'nwl-import-job';
  function notice(message) {
    if (!window.NWLI18n) return esc(message);
    const mapping = /^Weight inspection only\. This importer does not map (.+) to a native decoder\.$/.exec(message);
    if (mapping) return esc(t('Weight inspection only. This importer does not map {model} to a native decoder.', {model:mapping[1]}));
    const setup = /^Weight inspection only\. Native (.+?) setup was unavailable \(([\s\S]+)\)\.$/.exec(message);
    if (setup) return esc(t('Weight inspection only. Native {model} setup was unavailable ({reason}).', {model:setup[1], reason:setup[2]}));
    return esc(t(message));
  }
  let source = '';
  let dtype = 'float16';
  let destination = '';
  let suggested = '';
  let catalog = null;
  let catalogError = '';
  let plan = null;
  let job = null;
  let error = '';
  let errorArea = 'source';
  let statusError = '';
  let pending = false;
  let reading = false;
  let cancelling = false;
  let recovered = false;
  let timer = null;

  function refresh() {
    if (state.tab === 'convert') render();
  }

  function choose(path) {
    if (!path || pending || (job && !stopped(job))) return;
    applySource(path);
  }

  function applySource(path) {
    source = path;
    plan = null;
    error = '';
    statusError = '';
    if (stopped(job)) job = null;
  }

  function focus(id) {
    if (state.tab !== 'convert') return;
    const element = document.getElementById('convert-' + id);
    if (!element) return;
    element.focus({preventScroll: true});
    if (id === 'review-heading' && matchMedia('(max-width: 860px)').matches) {
      element.scrollIntoView?.({block: 'start'});
    } else {
      const rect = element.getBoundingClientRect();
      if (rect.top < 0 || rect.bottom > innerHeight) element.scrollIntoView?.({block: 'nearest'});
    }
  }

  function formatBytes(value) {
    if (!Number.isFinite(value) || value < 0) return '';
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    const exponent = Math.min(units.length - 1, Math.max(0, Math.floor(Math.log2(value || 1) / 10)));
    return `${new Intl.NumberFormat(window.NWLI18n?.locale, {maximumFractionDigits: 1}).format(value / 1024 ** exponent)} ${units[exponent]}`;
  }

  async function readSources() {
    if (reading) return;
    reading = true;
    catalogError = '';
    refresh();
    try {
      catalog = await api('/import');
    } catch (e) {
      catalogError = e.message;
    } finally {
      reading = false;
      refresh();
    }
  }

  function schedule(id) {
    clearTimeout(timer);
    timer = setTimeout(() => track(id), 900);
  }

  async function track(id) {
    const wasActive = job && !stopped(job);
    try {
      job = await api('/import/jobs/' + encodeURIComponent(id));
      statusError = '';
      if (job.status === 'succeeded') {
        await loadModels().catch(() => {});
        toast(t('Conversion complete.'));
      }
      if (stopped(job)) sessionStorage.removeItem(storageKey);
      else schedule(id);
    } catch (e) {
      statusError = e.message;
      if (e.status === 404) {
        sessionStorage.removeItem(storageKey);
        job = null;
      }
    }
    refresh();
    if (wasActive && stopped(job)) focus('outcome-heading');
  }

  async function inspect() {
    const path = source.trim();
    if (!path || pending || (job && !stopped(job))) return;
    pending = true;
    error = '';
    errorArea = 'source';
    plan = null;
    if (stopped(job)) job = null;
    refresh();
    try {
      plan = await api('/import/plan', {source: path, dtype});
      source = plan.source || path;
      const name = source.split('/').pop().replace(/\.(gguf|safetensors)$/i, '');
      const safe = name.replace(/[^a-zA-Z0-9_.-]+/g, '-').replace(/^[.-]+/, '').slice(0, 75);
      const nextSuggestion = (safe || 'model') + (dtype === 'float32' ? '-fp32' : '-fp16');
      if (!destination || destination === suggested) destination = nextSuggestion;
      suggested = nextSuggestion;
    } catch (e) {
      error = e.message;
    } finally {
      pending = false;
      refresh();
      focus(plan ? 'review-heading' : 'source-error');
    }
  }

  async function convert() {
    if (!plan?.can_convert || !destination.trim() || pending || (job && !stopped(job))) return;
    pending = true;
    error = '';
    errorArea = 'output';
    statusError = '';
    refresh();
    try {
      job = await api('/import', {source: plan.source || source.trim(), destination: destination.trim(), dtype});
      sessionStorage.setItem(storageKey, job.id);
      schedule(job.id);
    } catch (e) {
      error = e.message;
    } finally {
      pending = false;
      refresh();
      focus(error ? 'output-error' : 'outcome-heading');
    }
  }

  function listItems(items) {
    return (Array.isArray(items) ? items : []).map(item =>
      typeof item === 'string' ? item : item?.reason || item?.message || item?.name || String(item)
    ).filter(Boolean);
  }

  function details(id, title, contents) {
    return `<details class="convert-details" data-disclosure="convert-${id}">
      <summary>${title}</summary>${contents}
    </details>`;
  }

  function outcome() {
    if (!job && !statusError) return '';
    const complete = job?.status === 'succeeded';
    const active = !!job && !stopped(job);
    const progress = job?.progress;
    const result = job?.result;
    const path = typeof result?.model === 'string' ? result.model :
      result?.model?.path ?? result?.destination ?? result?.path;
    const warnings = listItems(result?.warnings);
    const phase = {preflight:t('Checking source files'), scanning:t('Reading model data'), converting:t('Writing model tensors'),
      writing:t('Writing model tensors'), reading:t('Reading model data'), metadata:t('Copying model metadata'),
      validating:t('Checking the output'), completed:t('Checking the output'), publishing:t('Saving the output')}[progress?.phase];
    const heading = {
      succeeded:t('Converted model saved'), failed:t('Conversion failed'), cancelled:t('Conversion cancelled'),
      queued:t('Waiting to start'), running:t('Conversion running')
    }[job?.status] || t('Job status unavailable');
    const total = Number(progress?.total_tasks);
    const done = Number(progress?.completed_tasks);
    const known = progress?.phase === 'converting' && total > 0 && Number.isFinite(done);
    const percent = known ? new Intl.NumberFormat(window.NWLI18n?.locale, {style: 'percent'}).format(done / total) : '';
    return `<section class="panel convert-outcome" aria-labelledby="convert-outcome-heading" data-status="${esc(job?.status)}">
      <div class="panel-body">
        <div class="convert-outcome-main">
          <div role="status">
            <h2 id="convert-outcome-heading" tabindex="-1">${heading}</h2>
            ${active && phase ? `<p>${phase}</p>` : ''}
            ${complete && path ? `<p><code>${esc(path)}</code>${result?.size_bytes ? ` <span>${formatBytes(result.size_bytes)}</span>` : ''}</p>` : ''}
            ${complete ? `<p>${result?.runnable ? t('Open this model to edit weights and run measurements.') :
              t('Open the copy to inspect and edit weights. This copy cannot run inference.')}</p>` : ''}
            ${job && !active && !complete ? `<p>${notice(job.error || 'You can check the input and try again.')}</p>` : ''}
          </div>
          ${complete && path ? `<div class="convert-outcome-actions">
            <button type="button" id="convert-open" class="primary" data-path="${esc(path)}">${icon('folder')}${result?.runnable ? t('Open converted model') : t('Inspect converted weights')}</button>
            <button type="button" id="convert-new">${t('Convert another model')}</button>
          </div>` : ''}
          ${active ? `<button type="button" id="convert-cancel" ${job.cancel_requested || cancelling ? 'disabled' : ''}>${t(job.cancel_requested || cancelling ? 'Cancelling conversion' : 'Cancel conversion')}</button>` : ''}
        </div>
        ${active ? `<div class="convert-progress"><progress aria-label="${esc(t('Conversion progress'))}" ${known ? `value="${done}" max="${total}"` : ''}></progress>
          ${percent ? `<span aria-hidden="true">${esc(percent)}</span>` : ''}
        </div><p class="caption">${t('You can leave this page while the copy is being created.')}</p>` : ''}
        ${statusError ? `<div class="callout warning" role="alert"><p>${notice(statusError)}</p>
          ${active ? `<button type="button" id="convert-retry">${t('Retry status')}</button>` : ''}
        </div>` : ''}
        ${warnings.length ? details('result-details', t('Conversion details'), `<ul class="convert-notes">${warnings.map(warning => `<li>${notice(warning)}</li>`).join('')}</ul>`) : ''}
      </div>
    </section>`;
  }

  function formError(area, heading) {
    return error && errorArea === area
      ? `<div id="convert-${area}-error" class="callout warning" role="alert" tabindex="-1"><strong>${heading}</strong><p>${notice(error)}</p></div>` : '';
  }

  function review(blocked) {
    const estimates = formatBytes(plan.output_bytes ?? plan.estimated_output_bytes);
    const free = formatBytes(plan.free_bytes ?? catalog?.free_bytes);
    const dependencies = listItems(plan.dependencies);
    const warnings = listItems(plan.warnings);
    const title = !plan.can_convert ? t('This source cannot be converted.') :
      plan.runnable ? t('Ready to convert') : t('Weight editing only');
    const note = !plan.can_convert ? (plan.reason ? notice(plan.reason) : '') :
      plan.runnable ? t('The copy can run prompts and support weight experiments.') :
        t('You can inspect and edit the copy. Local inference is unavailable for this source.');
    const buttonTitle = pending ? t('Starting conversion…') : t('Convert weights');
    return `<section class="panel" aria-labelledby="convert-review-heading">
      <div class="panel-head"><h2 id="convert-review-heading" tabindex="-1">${t('Conversion plan')}</h2></div>
      <div class="panel-body">
        <div class="convert-readiness ${plan.can_convert && plan.runnable ? 'ready' : 'limited'}" role="status">
          ${icon(plan.can_convert && plan.runnable ? 'check' : 'info')}
          <div><strong>${title}</strong>${note ? `<p>${note}</p>` : ''}</div>
        </div>
        <dl class="convert-facts">
          ${estimates ? `<div><dt>${t('Estimated output size')}</dt><dd>${esc(estimates)}</dd></div>` : ''}
          ${free ? `<div><dt>${t('Available disk space')}</dt><dd>${esc(free)}</dd></div>` : ''}
        </dl>
        ${plan.can_convert ? `<form id="convert-run-form" class="convert-form">
          <label for="convert-destination">${t('New folder name')}
            <input id="convert-destination" name="destination" type="text" required maxlength="96" value="${esc(destination)}" ${blocked ? 'disabled' : ''}>
          </label>
          <p class="caption">${t('The copy goes into the models directory. The source stays intact.')}</p>
          ${formError('output', t('Could not start conversion'))}
          <button type="submit" class="primary" id="convert-start" ${blocked || !destination.trim() ? 'disabled' : ''}>${icon('down')}${buttonTitle}</button>
        </form>` : ''}
        ${plan.format || dependencies.length || warnings.length ? details('plan-details', t('Conversion details'), `
          ${plan.format ? `<p class="caption">${t('Source format')} <code>${esc(plan.format)}</code></p>` : ''}
          ${dependencies.length ? `<p class="caption">${t('Optional local dependencies')}</p><ul class="convert-notes">${dependencies.map(item => `<li>${esc(item)}</li>`).join('')}</ul>` : ''}
          ${warnings.length ? `<ul class="convert-notes">${warnings.map(item => `<li>${notice(item)}</li>`).join('')}</ul>` : ''}
        `) : ''}
      </div>
    </section>`;
  }

  function view() {
    const sources = Array.isArray(catalog?.sources) ? catalog.sources : [];
    const counts = new Map();
    for (const item of sources) {
      const name = item.source.split('/').pop();
      counts.set(name, (counts.get(name) || 0) + 1);
    }
    const available = Array.isArray(catalog?.dtypes) && catalog.dtypes.length ? catalog.dtypes : ['float16', 'float32'];
    const active = !!job && !stopped(job);
    return `<div class="convert-page">
      <header class="convert-heading">
        <h1>${t('Convert a model')}</h1>
        <p>${t('Make an editable copy of a local GGUF or quantized SafeTensors model.')}</p>
      </header>
      ${outcome()}
      ${!active && job?.status !== 'succeeded' ? `<div class="convert-grid ${plan ? 'with-plan' : ''}">
        <section class="panel" aria-labelledby="convert-source-heading">
          <div class="panel-head"><h2 id="convert-source-heading">${t('Source checkpoint')}</h2>
            <button id="convert-refresh" class="small ghost" type="button" ${reading || pending ? 'disabled' : ''}>${icon('refresh')}${t('Refresh sources')}</button></div>
          <div class="panel-body">
            ${reading ? `<p class="caption" role="status">${t('Looking for local sources...')}</p>` : ''}
            ${sources.length ? `<label for="convert-pick">${t('Choose a model from your library')}
              <select id="convert-pick" ${pending ? 'disabled' : ''}>
                <option value="">${t('Choose a local source')}</option>
                ${sources.map(item => {
                  const name = item.source.split('/').pop();
                  const label = counts.get(name) > 1 ? item.source : name;
                  return `<option value="${esc(item.source)}" ${item.source === source ? 'selected' : ''}>${esc(label)} (${esc(item.format)})${item.supported === false ? ` · ${t('Check support')}` : ''}</option>`;
                }).join('')}
              </select></label>` : (!reading && catalog ? `<p class="caption">${t('No sources found. Enter a path below or add the checkpoint to the models directory and refresh.')}</p>` : '')}
            <form id="convert-check-form" class="convert-form">
              <label for="convert-source">${t(sources.length ? 'Or enter a source path' : 'Source path in the models directory')}
                <input id="convert-source" name="source" type="text" value="${esc(source)}" maxlength="1024" required autocomplete="off" spellcheck="false"
                  placeholder="team/model.gguf" aria-describedby="convert-path-help" ${pending ? 'disabled' : ''}>
              </label>
              <p class="caption" id="convert-path-help">${t('Use a path relative to the models directory.')}</p>
              ${details('options', t('Output precision') + ` <code>${esc(dtype)}</code>`, `
                <label for="convert-dtype">${t('Output precision')}
                  <select id="convert-dtype" ${pending ? 'disabled' : ''}>
                    ${available.map(item => `<option value="${esc(item)}" ${dtype === item ? 'selected' : ''}>${esc(item)} — ${item === 'float32' ? t('Higher precision, larger file') : t('Smaller file')}</option>`).join('')}
                  </select>
                </label>`)}
              ${formError('source', t('Could not check this source'))}
              <button id="convert-check" class="${plan?.can_convert ? '' : 'primary'}" type="submit" ${pending || !source.trim() ? 'disabled' : ''}>${icon('search')}${pending && !plan ? t('Checking source...') : plan ? t('Check again') : t('Check source')}</button>
            </form>
            ${catalogError ? `<p class="caption" role="alert">${notice(catalogError)}</p>` : ''}
          </div>
        </section>
        ${plan ? review(pending) : ''}
      </div>` : ''}
      <div class="convert-footnote">
        ${icon('info')}<p>${t('Conversion expands the values stored in the source. Quantization has already discarded information from the original floating-point model.')}</p>
      </div>
    </div>`;
  }

  function bind() {
    const $ = id => document.getElementById('convert-' + id);
    if (!document.querySelector('.convert-page')) return;
    if (!recovered) {
      recovered = true;
      const id = sessionStorage.getItem(storageKey);
      if (id && /^[a-f0-9]{32}$/.test(id)) {
        job = {id, status: 'queued'};
        void track(id);
      }
    }
    if ($('refresh')) $('refresh').onclick = readSources;
    if ($('pick')) $('pick').onchange = event => {
      if (event.target.value) applySource(event.target.value);
      refresh();
    };
    if ($('source')) $('source').oninput = event => {
      source = event.target.value;
      if (!plan && !error) {
        $('check').disabled = !source.trim();
        return;
      }
      applySource(source);
      refresh();
    };
    if ($('dtype')) $('dtype').onchange = event => {
      dtype = event.target.value;
      applySource(source);
      refresh();
    };
    if ($('check-form')) $('check-form').onsubmit = event => {
      event.preventDefault();
      void inspect();
    };
    if ($('destination')) $('destination').oninput = event => {
      destination = event.target.value;
      $('start').disabled = !destination.trim();
    };
    if ($('run-form')) $('run-form').onsubmit = event => {
      event.preventDefault();
      void convert();
    };
    if ($('cancel')) $('cancel').onclick = async () => {
      const id = job.id;
      cancelling = true;
      refresh();
      try {
        await api('/import/jobs/' + encodeURIComponent(id) + '/cancel', {});
        if (job?.id === id && !stopped(job)) {
          job.cancel_requested = true;
          schedule(id);
        }
      } catch (e) {
        statusError = e.message;
      } finally {
        cancelling = false;
        refresh();
      }
    };
    if ($('retry')) $('retry').onclick = () => track(job.id);
    if ($('open')) $('open').onclick = event => {
      const path = event.currentTarget.dataset.path;
      void action(t('Opening converted model...'), () => openModel(path));
    };
    if ($('new')) $('new').onclick = () => {
      applySource('');
      suggested = '';
      destination = '';
      refresh();
      focus('source');
    };
    if ($('refresh') && !catalog && !reading && !catalogError) void readSources();
  }

  return {view, bind, choose};
};
