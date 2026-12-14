/* Inspect a local source, convert it in a background job, and open the saved copy. */
window.NWLConvert = function ({api, state, esc, icon, render, toast, action, openModel, loadModels}) {
  const messages = {
    "Conversion complete.": "\ubcc0\ud658\uc744 \uc644\ub8cc\ud588\uc2b5\ub2c8\ub2e4.",
    "Checking source files": "\uc6d0\ubcf8 \ud30c\uc77c \ud655\uc778 \uc911",
    "Reading model data": "\ubaa8\ub378 \ub370\uc774\ud130 \uc77d\ub294 \uc911",
    "Writing model tensors": "\ubaa8\ub378 \ud150\uc11c \uc800\uc7a5 \uc911",
    "Copying model metadata": "\ubaa8\ub378 \uc124\uc815 \ud30c\uc77c \ubcf5\uc0ac \uc911",
    "Checking the output": "\ubcc0\ud658 \uacb0\uacfc \ud655\uc778 \uc911",
    "Saving the output": "\ubcc0\ud658 \uacb0\uacfc \uc800\uc7a5 \uc911",
    "Converted model saved": "\ubcc0\ud658\ud55c \ubaa8\ub378\uc744 \uc800\uc7a5\ud588\uc2b5\ub2c8\ub2e4",
    "Conversion failed": "\ubcc0\ud658\uc5d0 \uc2e4\ud328\ud588\uc2b5\ub2c8\ub2e4",
    "Conversion cancelled": "\ubcc0\ud658\uc744 \ucde8\uc18c\ud588\uc2b5\ub2c8\ub2e4",
    "Waiting to start": "\uc2e4\ud589 \ub300\uae30 \uc911",
    "Conversion running": "\ubcc0\ud658 \uc911",
    "Job status unavailable": "\uc791\uc5c5 \uc0c1\ud0dc\ub97c \ubd88\ub7ec\uc624\uc9c0 \ubabb\ud588\uc2b5\ub2c8\ub2e4",
    "Open this model to edit weights and run measurements.": "\uc0c8 \ubaa8\ub378\uc744 \uc5f4\uc5b4 \uac00\uc911\uce58\ub97c \ud3b8\uc9d1\ud558\uace0 \ud6a8\uacfc\ub97c \uce21\uc815\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
    "Open this model to inspect the converted tensors. Set up runtime files to run it locally.": "\uc0c8 \ubaa8\ub378\uc744 \uc5f4\uc5b4 \ubcc0\ud658\ud55c \uac00\uc911\uce58\ub97c \ud655\uc778\ud558\uc138\uc694. \ucd94\ub860\uc744 \uc2e4\ud589\ud558\ub824\uba74 \ubaa8\ub378 \uc124\uc815\uacfc \ud1a0\ud06c\ub098\uc774\uc800 \ud30c\uc77c\uc774 \ud544\uc694\ud569\ub2c8\ub2e4.",
    "You can check the input and try again.": "\uc6d0\ubcf8 \uacbd\ub85c\uc640 \ubcc0\ud658 \uc635\uc158\uc744 \ud655\uc778\ud55c \ub4a4 \ub2e4\uc2dc \uc2dc\ub3c4\ud558\uc138\uc694.",
    "Open converted model": "\ubcc0\ud658\ud55c \ubaa8\ub378 \uc5f4\uae30",
    "Inspect converted weights": "\ubcc0\ud658\ud55c \uac00\uc911\uce58 \ubcf4\uae30",
    "Cancelling conversion": "\ubcc0\ud658 \ucde8\uc18c \uc911",
    "Cancel conversion": "\ubcc0\ud658 \ucde8\uc18c",
    "Conversion progress": "\ubcc0\ud658 \uc9c4\ud589\ub960",
    "Retry status": "\uc0c1\ud0dc \ub2e4\uc2dc \ud655\uc778",
    "Check the source to see its format, storage needs, and runtime readiness.": "\uc6d0\ubcf8\uc744 \ud655\uc778\ud558\uba74 \ud30c\uc77c \ud615\uc2dd, \ud544\uc694\ud55c \uc800\uc7a5 \uacf5\uac04, \ubaa8\ub378 \uc2e4\ud589 \uac00\ub2a5 \uc5ec\ubd80\ub97c \ubcfc \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
    "Source format": "\uc6d0\ubcf8 \ud615\uc2dd",
    "Estimated output size": "\uc608\uc0c1 \uacb0\uacfc \ud06c\uae30",
    "Available disk space": "\ub0a8\uc740 \ub514\uc2a4\ud06c \uacf5\uac04",
    "After conversion": "\ubcc0\ud658 \ud6c4 \uac00\ub2a5\ud55c \uc791\uc5c5",
    "Editable weights and local model execution": "\uac00\uc911\uce58 \ud3b8\uc9d1\uacfc \ubaa8\ub378 \uc2e4\ud589",
    "Editable weights for inspection": "\uac00\uc911\uce58 \ud655\uc778 \ubc0f \ud3b8\uc9d1",
    "This source cannot be converted.": "\uc774 \uc6d0\ubcf8\uc740 \ubcc0\ud658\ud560 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "Optional local dependencies": "\ub85c\uceec \uc124\uce58 \ud56d\ubaa9",
    "New folder name": "\uc0c8 \ud3f4\ub354 \uc774\ub984",
    "The converted copy will be saved in the models directory. Keep the original to reproduce results.": "\ubcc0\ud658\ud55c \uc0ac\ubcf8\uc744 \ubaa8\ub378 \ub514\ub809\ud130\ub9ac\uc5d0 \uc800\uc7a5\ud569\ub2c8\ub2e4. \ubcc0\ud658\uc744 \uc7ac\ud604\ud560 \uc218 \uc788\ub3c4\ub85d \uc6d0\ubcf8\uc744 \ubcf4\uad00\ud558\uc138\uc694.",
    "Convert weights": "\uac00\uc911\uce58 \ubcc0\ud658",
    "Convert a model": "\ubaa8\ub378 \ubcc0\ud658",
    "Turn a local GGUF or supported packed SafeTensors checkpoint into a separate floating-point copy you can edit.": "\ub85c\uceec GGUF \ub610\ub294 \uc9c0\uc6d0\ub418\ub294 \uc555\ucd95 SafeTensors \uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \ud3b8\uc9d1 \uac00\ub2a5\ud55c \ubd80\ub3d9\uc18c\uc218\uc810 \uc0ac\ubcf8\uc73c\ub85c \ub9cc\ub4dc\uc138\uc694.",
    "Source checkpoint": "\uc6d0\ubcf8 \uccb4\ud06c\ud3ec\uc778\ud2b8",
    "Refresh sources": "\ubaa9\ub85d \uc0c8\ub85c\uace0\uce68",
    "Looking for local sources...": "\ub85c\uceec \uc6d0\ubcf8\uc744 \ucc3e\ub294 \uc911\uc785\ub2c8\ub2e4",
    "Discovered sources": "\ucc3e\uc740 \uc6d0\ubcf8",
    "Choose a local source": "\ub85c\uceec \uc6d0\ubcf8 \uc120\ud0dd",
    "Check support": "\uc9c0\uc6d0 \uc5ec\ubd80 \ud655\uc778",
    "No sources found. Enter a path below or add the checkpoint to the models directory and refresh.": "\ucc3e\uc740 \uc6d0\ubcf8\uc774 \uc5c6\uc2b5\ub2c8\ub2e4. \uc544\ub798\uc5d0 \uacbd\ub85c\ub97c \uc785\ub825\ud558\uac70\ub098 \ubaa8\ub378 \ud3f4\ub354\uc5d0 \uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \ub123\uace0 \uc0c8\ub85c\uace0\uce68\ud558\uc138\uc694.",
    "Source path in the models directory": "\ubaa8\ub378 \ub514\ub809\ud130\ub9ac \uae30\uc900 \uc6d0\ubcf8 \uacbd\ub85c",
    "Output precision": "\uc800\uc7a5 \uc815\ubc00\ub3c4",
    "Higher precision, larger file": "\ub192\uc740 \uc815\ubc00\ub3c4, \ud070 \ud30c\uc77c",
    "Smaller file": "\uc791\uc740 \ud30c\uc77c",
    "Checking source...": "\uc6d0\ubcf8 \ud655\uc778 \uc911",
    "Check source": "\uc6d0\ubcf8 \ud655\uc778",
    "Conversion plan": "\ubcc0\ud658 \uacc4\ud68d",
    "Conversion expands the values stored in the source. Quantization has already discarded information from the original floating-point model.": "\ubcc0\ud658\uc740 \uc6d0\ubcf8\uc5d0 \uc800\uc7a5\ub41c \uc591\uc790\ud654 \uac12\uc744 \ubd80\ub3d9\uc18c\uc218\uc810\uc73c\ub85c \ud3bc\uce69\ub2c8\ub2e4. \uc591\uc790\ud654 \uacfc\uc815\uc5d0\uc11c \uc0ac\ub77c\uc9c4 \uc815\ubcf4\ub294 \ubcf5\uad6c\ub418\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "Opening converted model...": "\ubcc0\ud658\ud55c \ubaa8\ub378 \uc5ec\ub294 \uc911"
  };
  const t = en => {
    const korean = state.uiKo ?? (navigator.language?.startsWith('ko') || /-ko(?:$|-)/.test(location.hash));
    return korean ? (messages[en] ?? en) : en;
  };
  const stopped = job => ['succeeded', 'failed', 'cancelled'].includes(job?.status);
  const storageKey = 'nwl-import-job';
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
    if (/-ko(?:$|-)/.test(location.hash)) sessionStorage.setItem('nwl-convert-ko', 'true');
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
    return `${new Intl.NumberFormat(undefined, {maximumFractionDigits: 1}).format(value / 1024 ** exponent)} ${units[exponent]}`;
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
            ${failed || cancelled ? `<p>${esc(job?.error || t('You can check the input and try again.'))}</p>` : ''}
          </div>
          ${complete && path ? `<button type="button" id="convert-open" class="primary" data-path="${esc(path)}">${icon('folder')}${result?.runnable ? t('Open converted model') : t('Inspect converted weights')}</button>` : ''}
          ${active ? `<button type="button" id="convert-cancel" ${job.cancel_requested ? 'disabled' : ''}>${t(job.cancel_requested ? 'Cancelling conversion' : 'Cancel conversion')}</button>` : ''}
        </div>
        ${active ? `<progress aria-label="${t('Conversion progress')}" ${Number.isFinite(done) && total > 0 ? `value="${done}" max="${total}"` : ''}></progress>` : ''}
        ${active && Number.isFinite(done) && total > 0 ? `<p class="caption">${done.toLocaleString()} / ${total.toLocaleString()}</p>` : ''}
        ${statusError ? `<div class="callout warning" role="alert"><p>${esc(statusError)}</p>
          ${active ? `<button type="button" id="convert-retry">${t('Retry status')}</button>` : ''}
        </div>` : ''}
        ${warnings.length ? `<ul class="convert-notes">${warnings.map(warning => `<li>${esc(warning)}</li>`).join('')}</ul>` : ''}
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
    ${plan.reason || !plan.can_convert ? `<div class="callout warning" role="status"><p>${esc(plan.reason || t('This source cannot be converted.'))}</p></div>` : ''}
    ${dependencies.length ? `<p class="caption">${t('Optional local dependencies')}</p><ul class="convert-notes">${dependencies.map(item => `<li>${esc(item)}</li>`).join('')}</ul>` : ''}
    ${warnings.length ? `<ul class="convert-notes">${warnings.map(item => `<li>${esc(item)}</li>`).join('')}</ul>` : ''}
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
            ${catalogError ? `<p class="caption" role="alert">${esc(catalogError)}</p>` : ''}
          </div>
        </section>
        <section class="panel" aria-labelledby="convert-review-heading">
          <div class="panel-head"><h2 id="convert-review-heading">${t('Conversion plan')}</h2></div>
          <div class="panel-body">
            ${review(blocked)}
            ${error ? `<div class="callout warning" role="alert"><p>${esc(error)}</p></div>` : ''}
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
