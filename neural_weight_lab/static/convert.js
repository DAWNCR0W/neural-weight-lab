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
  let catalog = null;
  let catalogError = '';
  let plan = null;
  let job = null;
  let error = '';
  let statusError = '';
  let pending = false;
  let reading = false;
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
    destination = '';
    plan = null;
    error = '';
    statusError = '';
    if (stopped(job)) job = null;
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
  }

  async function inspect() {
    const path = source.trim();
    if (!path || pending) return;
    pending = true;
    error = '';
    plan = null;
    if (stopped(job)) job = null;
    refresh();
    try {
      plan = await api('/import/plan', {source: path, dtype});
      source = plan.source || path;
      if (!destination) {
        const name = source.split('/').pop().replace(/\.(gguf|safetensors)$/i, '');
        const safe = name.replace(/[^a-zA-Z0-9_.-]+/g, '-').replace(/^[.-]+/, '').slice(0, 75);
        destination = (safe || 'model') + (dtype === 'float32' ? '-fp32' : '-fp16');
      }
    } catch (e) {
      error = e.message;
    } finally {
      pending = false;
      refresh();
      if (plan?.can_convert) document.getElementById('convert-destination')?.focus();
    }
  }

  async function convert() {
    if (!plan?.can_convert || pending || (job && !stopped(job))) return;
    pending = true;
    error = '';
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
    }
  }

  function listItems(items) {
    return (Array.isArray(items) ? items : []).map(item =>
      typeof item === 'string' ? item : item?.reason || item?.message || item?.name || String(item)
    ).filter(Boolean);
  }

  function outcome() {
    if (!job && !statusError) return '';
    const complete = job?.status === 'succeeded';
    const failed = job?.status === 'failed';
    const cancelled = job?.status === 'cancelled';
    const progress = job?.progress;
    const active = !!job && !stopped(job);
    const result = job?.result;
    const path = typeof result?.model === 'string' ? result.model :
      result?.model?.path ?? result?.destination ?? result?.path;
    const warnings = listItems(result?.warnings);
    const phase = {preflight:t('Checking source files'), scanning:t('Reading model data'), converting:t('Writing model tensors'),
      writing:t('Writing model tensors'), reading:t('Reading model data'), metadata:t('Copying model metadata'),
      validating:t('Checking the output'), completed:t('Checking the output'), publishing:t('Saving the output')}[progress?.phase];
    const heading = complete ? t('Converted model saved') : failed ? t('Conversion failed') :
      cancelled ? t('Conversion cancelled') : active ?
      (job.status === 'queued' ? t('Waiting to start') : t('Conversion running')) : t('Job status unavailable');
    const total = Number(progress?.total_tasks);
    const done = Number(progress?.completed_tasks);
    return `<section class="panel convert-outcome" aria-labelledby="convert-outcome-heading">
      <div class="panel-body">
        <div class="convert-outcome-main">
          <div aria-live="polite">
            <h2 id="convert-outcome-heading">${heading}</h2>
            ${active && phase ? `<p>${phase}</p>` : ''}
            ${complete && path ? `<p><code>${esc(path)}</code></p>` : ''}
            ${complete ? `<p>${result?.runnable ? t('Open this model to edit weights and run measurements.') :
              t('Open this model to inspect the converted tensors. Set up runtime files to run it locally.')}</p>` : ''}
            ${failed || cancelled ? `<p>${notice(job?.error || 'You can check the input and try again.')}</p>` : ''}
          </div>
          ${complete && path ? `<button type="button" id="convert-open" class="primary" data-path="${esc(path)}">${icon('folder')}${result?.runnable ? t('Open converted model') : t('Inspect converted weights')}</button>` : ''}
          ${active ? `<button type="button" id="convert-cancel" ${job.cancel_requested ? 'disabled' : ''}>${t(job.cancel_requested ? 'Cancelling conversion' : 'Cancel conversion')}</button>` : ''}
        </div>
        ${active ? `<progress aria-label="${esc(t('Conversion progress'))}" ${Number.isFinite(done) && total > 0 ? `value="${done}" max="${total}"` : ''}></progress>` : ''}
        ${active && Number.isFinite(done) && total > 0 ? `<p class="caption">${done.toLocaleString(window.NWLI18n?.locale)} / ${total.toLocaleString(window.NWLI18n?.locale)}</p>` : ''}
        ${statusError ? `<div class="callout warning" role="alert"><p>${notice(statusError)}</p>
          ${active ? `<button type="button" id="convert-retry">${t('Retry status')}</button>` : ''}
        </div>` : ''}
        ${warnings.length ? `<ul class="convert-notes">${warnings.map(warning => `<li>${notice(warning)}</li>`).join('')}</ul>` : ''}
      </div>
    </section>`;
  }

  function review(blocked) {
    if (!plan) return `<div class="convert-placeholder"><span class="convert-symbol">${icon('layers')}</span>
      <p>${t('Check the source to see its format, storage needs, and runtime readiness.')}</p></div>`;
    const estimates = formatBytes(plan.output_bytes ?? plan.estimated_output_bytes);
    const free = formatBytes(plan.free_bytes ?? catalog?.free_bytes);
    const dependencies = listItems(plan.dependencies);
    const warnings = listItems(plan.warnings);
    return `<dl class="convert-facts">
      <div><dt>${t('Source format')}</dt><dd>${esc(plan.format || "\u2014")}</dd></div>
      ${estimates ? `<div><dt>${t('Estimated output size')}</dt><dd>${esc(estimates)}</dd></div>` : ''}
      ${free ? `<div><dt>${t('Available disk space')}</dt><dd>${esc(free)}</dd></div>` : ''}
      <div><dt>${t('After conversion')}</dt><dd>${plan.can_convert ? (plan.runnable ? t('Editable weights and local model execution') : t('Editable weights for inspection')) : "\u2014"}</dd></div>
    </dl>
    ${plan.reason || !plan.can_convert ? `<div class="callout warning" role="status"><p>${notice(plan.reason || 'This source cannot be converted.')}</p></div>` : ''}
    ${dependencies.length ? `<p class="caption">${t('Optional local dependencies')}</p><ul class="convert-notes">${dependencies.map(item => `<li>${esc(item)}</li>`).join('')}</ul>` : ''}
    ${warnings.length ? `<ul class="convert-notes">${warnings.map(item => `<li>${notice(item)}</li>`).join('')}</ul>` : ''}
    ${plan.can_convert ? `<form id="convert-run-form" class="convert-form">
      <label for="convert-destination">${t('New folder name')}
        <input id="convert-destination" name="destination" type="text" required maxlength="96" value="${esc(destination)}" ${blocked ? 'disabled' : ''}>
      </label>
      <p class="caption">${t('The converted copy will be saved in the models directory. Keep the original to reproduce results.')}</p>
      <button type="submit" class="primary" id="convert-start" ${blocked ? 'disabled' : ''}>${icon('down')}${t('Convert weights')}</button>
    </form>` : ''}`;
  }

  function view() {
    const sources = Array.isArray(catalog?.sources) ? catalog.sources : [];
    const available = Array.isArray(catalog?.dtypes) && catalog.dtypes.length ? catalog.dtypes : ['float16', 'float32'];
    const blocked = pending || (job && !stopped(job));
    return `<div class="convert-page">
      <header class="convert-heading">
        <h1>${t('Convert a model')}</h1>
        <p>${t('Turn a local GGUF or supported packed SafeTensors checkpoint into a separate floating-point copy you can edit.')}</p>
      </header>
      ${outcome()}
      <div class="convert-grid">
        <section class="panel" aria-labelledby="convert-source-heading">
          <div class="panel-head"><h2 id="convert-source-heading">${t('Source checkpoint')}</h2>
            <button id="convert-refresh" class="small ghost" type="button" ${reading || blocked ? 'disabled' : ''}>${icon('refresh')}${t('Refresh sources')}</button></div>
          <div class="panel-body">
            ${reading ? `<p class="caption" role="status">${t('Looking for local sources...')}</p>` : ''}
            ${sources.length ? `<label for="convert-pick">${t('Discovered sources')}
              <select id="convert-pick" ${blocked ? 'disabled' : ''}>
                <option value="">${t('Choose a local source')}</option>
                ${sources.map(item => `<option value="${esc(item.source)}" ${item.source === source ? 'selected' : ''}>${esc(item.source)} (${esc(item.format)})${item.supported === false ? ` — ${t('Check support')}` : ''}</option>`).join('')}
              </select></label>` : (!reading && catalog ? `<p class="caption">${t('No sources found. Enter a path below or add the checkpoint to the models directory and refresh.')}</p>` : '')}
            <form id="convert-check-form" class="convert-form">
              <label for="convert-source">${t('Source path in the models directory')}
                <input id="convert-source" name="source" type="text" value="${esc(source)}" maxlength="1024" required autocomplete="off" spellcheck="false"
                  placeholder="model.gguf" ${blocked ? 'disabled' : ''}>
              </label>
              <label for="convert-dtype">${t('Output precision')}
                <select id="convert-dtype" ${blocked ? 'disabled' : ''}>
                  ${available.map(item => `<option value="${esc(item)}" ${dtype === item ? 'selected' : ''}>${esc(item)} — ${item === 'float32' ? t('Higher precision, larger file') : t('Smaller file')}</option>`).join('')}
                </select>
              </label>
              <button id="convert-check" type="submit" ${blocked ? 'disabled' : ''}>${icon('search')}${pending && !plan ? t('Checking source...') : t('Check source')}</button>
            </form>
            ${catalogError ? `<p class="caption" role="alert">${notice(catalogError)}</p>` : ''}
          </div>
        </section>
        <section class="panel" aria-labelledby="convert-review-heading">
          <div class="panel-head"><h2 id="convert-review-heading">${t('Conversion plan')}</h2></div>
          <div class="panel-body">
            ${review(blocked)}
            ${error ? `<div class="callout warning" role="alert"><p>${notice(error)}</p></div>` : ''}
          </div>
        </section>
      </div>
      <div class="convert-footnote">
        ${icon('info')}<p>${t('Conversion expands the values stored in the source. Quantization has already discarded information from the original floating-point model.')}</p>
      </div>
    </div>`;
  }

  function bind() {
    const $ = id => document.getElementById('convert-' + id);
    if (!$('check-form')) return;
    if (!recovered) {
      recovered = true;
      const id = sessionStorage.getItem(storageKey);
      if (id && /^[a-f0-9]{32}$/.test(id)) {
        job = {id, status: 'queued'};
        void track(id);
      }
    }
    $('refresh').onclick = readSources;
    if ($('pick')) $('pick').onchange = event => {
      if (event.target.value) applySource(event.target.value);
      refresh();
    };
    $('source').oninput = event => {
      source = event.target.value;
      if (!plan && !error) return;
      applySource(source);
      refresh();
    };
    $('dtype').onchange = event => {
      dtype = event.target.value;
      applySource(source);
      refresh();
    };
    $('check-form').onsubmit = event => {
      event.preventDefault();
      void inspect();
    };
    if ($('destination')) $('destination').oninput = event => { destination = event.target.value; };
    if ($('run-form')) $('run-form').onsubmit = event => {
      event.preventDefault();
      void convert();
    };
    if ($('cancel')) $('cancel').onclick = async event => {
      event.target.disabled = true;
      try {
        await api('/import/jobs/' + encodeURIComponent(job.id) + '/cancel', {});
        schedule(job.id);
      } catch (e) {
        statusError = e.message;
        refresh();
      }
    };
    if ($('retry')) $('retry').onclick = () => track(job.id);
    if ($('open')) $('open').onclick = event => {
      const path = event.currentTarget.dataset.path;
      void action(t('Opening converted model...'), () => openModel(path));
    };
    if (!catalog && !reading && !catalogError) void readSources();
  }

  return {view, bind, choose};
};
