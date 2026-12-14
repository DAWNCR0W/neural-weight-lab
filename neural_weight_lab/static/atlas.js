/* The Atlas connects whole-model scores to direct evidence for selected weights. */
window.NWLAtlas = function ({state, api, esc, count, bytes, time, render, toast, icon, openWeight, openStudio, openTool, verify, openEvidence}) {
  const t = window.NWLI18n?.translator('atlas') ?? ((key, values = {}) =>
    key.replace(/\{(\w+)\}/g, (match, name) => String(values[name] ?? match)));
  const maxExamples = 128;
  const pageSize = 8;
  const blank = () => ({prompt: '', target: '', group: ''});
  const defaults = {query: '', group: '', layer: '', direction: 'any'};
  const live = job => ['queued', 'running'].includes(job?.status);
  const list = value => Array.isArray(value) ? value : [];
  const coordinate = item => item.tensor + '[' + list(item.indices).join(', ') + ']';
  const layerName = layer => layer === 'other' ? t('Other') : t('Layer {n}', {n:layer});
  const button = (key, label, attributes = '', style = '') =>
    `<button type="button" data-atlas="${key}" class="${style}" ${attributes}>${label}</button>`;
  const option = (value, label, current) =>
    `<option value="${esc(value)}"${String(value) === String(current) ? ' selected' : ''}>${esc(label)}</option>`;
  const selectField = (id, label, options, value, disabled = false) =>
    `<label class="atlas-field">${label}<select id="atlas-${id}" data-filter="${id}" ${disabled ? 'disabled' : ''}>
      ${options.map(x => option(x[0], x[1], value)).join('')}</select></label>`;
  const magnitude = n => !Number.isFinite(n) ? '—' : n === 0 ? '0' :
    Math.abs(n) < 0.001 ? n.toExponential(2) : String(Number(n.toPrecision(3)));
  const signed = n => Number.isFinite(n) ? (n > 0 ? '+' : n < 0 ? '−' : '') + magnitude(Math.abs(n)) : '—';
  const sign = n => n > 0 ? 'positive' : n < 0 ? 'negative' : 'muted';
  const analysis = window.NWLAtlasAnalysis({esc, count, signed, magnitude, coordinate, list, option, button});
  const {method, delta} = analysis;
  const scope = () => state.server?.model && JSON.stringify([state.server.session_id, state.server.model.revision]);
  const route = (id, path = '') => '/atlas/' + encodeURIComponent(id) + path;
  const queryParams = values => '?' + new URLSearchParams(values).toString();
  const scanName = scan => scan.name || t("Untitled scan");
  const remaining = scan => list(scan.examples).length - list(scan.completed).length;
  const exampleLabel = (scan, i) => scan.examples?.[i]?.group || 'Unknown group';
  const displayExample = (scan, i) => scan.examples?.[i]?.group || t('Unknown group');
  const displayError = error => {
    const values = error?.atlasValues;
    return t(String(error?.message || error), values?.label ? {...values, label:t(values.label)} : values);
  };
  const atlasError = (message, atlasValues) => Object.assign(new Error(message), {atlasValues});
  const readLocked = error => error.status === 409 &&
    error.message === 'An experiment is using the model. Job status and cancellation remain available.';
  const roleDefaults = () => ({preserve: '', threshold: '0.01', stability: '0', minimum: '0', examples: '1'});
  const validationDefaults = () => ({filter: 'all', group: '', fraction: '0', delta: '0'});
  const doseDefaults = () => ({precision: 'scan', examples: 'selected', example: '', fractions: '1, 10, 25, 50, 75, 100', epsilon: '0'});
  let data, timer, resizeChart;
  const startingMode = () => {
    if (window.location.hash === '#atlas-exact') return 'exact';
    try { return sessionStorage.getItem('nwl.atlas.mode') === 'exact' ? 'exact' : 'estimates'; }
    catch { return 'estimates'; }
  };
  let mode = startingMode();
  const exact = window.NWLExact?.({
    state, api, esc, count, bytes, time, render, icon, openWeight, openStudio, focus,
    available: () => state.tab === 'atlas' && mode === 'exact',
    context: () => ({inventory: data.inventory, scan: data.scan, draft: data.draft, estimatesBusy: busy()}),
    readyToSubmit: () => finishReads(data)
  });
  function setMode(next) {
    mode = next;
    try { sessionStorage.setItem('nwl.atlas.mode', next); } catch { /* optional storage */ }
    if (['#atlas', '#atlas-exact'].includes(window.location.hash)) {
      window.history.replaceState(null, '', next === 'exact' ? '#atlas-exact' : '#atlas');
    }
  }
  function setRoute(hash) {
    if (!['#atlas', '#atlas-exact'].includes(hash)) return false;
    setMode(hash === '#atlas-exact' ? 'exact' : 'estimates');
    return true;
  }
  function openExact(priority = [], destination = '') {
    setMode('exact');
    exact.prepare(priority, destination);
    show();
    if (!destination) focus(priority.length ? 'exact-new-heading' : 'exact-heading');
  }
  function atlasModes() {
    if (!exact) return '';
    return `<nav class="atlas-mode-switch" aria-label="${esc(t("Analysis mode"))}">
      ${button('mode-estimates', t("Estimate effects"), `id="atlas-estimate-mode" aria-pressed="${mode === 'estimates'}"`)}
      ${button('mode-exact', t("Exact analysis"), `id="exact-mode" aria-pressed="${mode === 'exact'}"`)}
    </nav>`;
  }
  function detachChart() {
    if (!resizeChart) return;
    window.removeEventListener('resize', resizeChart);
    window.removeEventListener('nwl-theme-change', resizeChart);
    resizeChart = null;
  }
  function reset() {
    clearTimeout(timer);
    detachChart();
    data = {
      scope: scope(), inventory: null, selected: '', scan: null,
      draft: {name: '', examples: [blank()], preset: '', method: 'linear', precision: 'current', storage_dtype: 'bf16', probes: '4'},
      composing: false, filters: {...defaults}, visibleFilters: {...defaults},
      address: {tensor: '', indices: ''}, results: null, profile: null, evidence: null, similar: null, pinned: [],
      role: roleDefaults(), validation: validationDefaults(), validations: null, validationRequest: 0,
      dose: doseDefaults(), dosePanel: null, doseRequest: 0, sample: {size: '12', seed: '0', examples: 'first', precision: 'scan'},
      error: '', searchError: null, pending: false, loading: false, searchPending: false, profilePending: false, handoff: false, job: null,
      mapTop: 0, mapLeft: 0, mapCell: null, pollFailures: 0, resultsMode: 'ranked', resultsPage: 0,
      scanRequest: 0, searchRequest: 0, profileRequest: 0, similarRequest: 0
    };
    exact?.reset();
  }
  reset();
  function ensure() {
    if (data.scope !== scope()) reset();
  }
  function show() {
    if (state.tab === 'atlas') render();
  }
  function busy() {
    return data.pending || data.handoff || live(data.job);
  }
  function fail(error) {
    data.error = error;
    show();
  }
  function read(path, owns) {
    // Atlas reads share the model lock with other reads and research jobs.
    // Serialize our requests and retry brief lock contention from other views.
    const current = data;
    const previous = current.reading || Promise.resolve();
    const operation = previous.catch(() => {}).then(async () => {
      for (let attempt = 0; attempt < 4 && owns(); attempt++) {
        try {
          return await api(path);
        } catch (error) {
          if (!readLocked(error) || attempt === 3) throw error;
          await new Promise(resolve => setTimeout(resolve, 140 * (attempt + 1)));
        }
      }
      return null;
    });
    current.reading = operation;
    return operation;
  }
  async function finishReads(current) {
    let previous;
    while (current.reading && current.reading !== previous && current === data) {
      previous = current.reading;
      await previous.catch(() => {});
    }
    return current === data && current.scope === scope();
  }
  async function handoff(action) {
    const current = data;
    if (current.handoff) return;
    current.handoff = true;
    show();
    try {
      if (await finishReads(current)) return await action();
    } finally {
      current.handoff = false;
      if (current === data) show();
    }
  }
  function focus(id) {
    const target = document.getElementById(id);
    target?.focus({preventScroll: true});
    const top = target?.getBoundingClientRect().top;
    if (top < 75 || top > window.innerHeight * 0.65) {
      target.scrollIntoView({block: 'start'});
    }
  }
  function caseList(scan) {
    return scan.examples.slice(0,64).map(row => ({prompt: row.prompt, target: row.target, group: row.group}));
  }
  function budget(scan) {
    const inventory = data.inventory, required = scan?.bytes_per_example != null
      ? scan.bytes_per_example * remaining(scan)
      : (inventory?.coordinates || 0) * (data.draft.storage_dtype === 'fp32' ? 4 : 2) * data.draft.examples.length;
    const free = inventory?.free_bytes;
    return {required, free, blocked: free != null && required > free};
  }
  function budgetText(values) {
    return `<span class="${values.blocked ? 'negative' : 'muted'}">
      ${t('{size} estimated score storage', {size:bytes(values.required)})}${values.free == null ? '' : ' · ' + t('{size} available', {size:bytes(values.free)})}
    </span>${values.blocked ? `<strong>${t('Free up disk space to continue.')}</strong>` : ''}`;
  }
  function paintBudget() {
    const output = document.getElementById('atlas-budget');
    if (output) output.innerHTML = budgetText(budget());
    const start = document.getElementById('atlas-start');
    if (start) start.disabled = data.pending || live(data.job) || budget().blocked;
  }
  function scanSummary(scan) {
    const complete = list(scan.completed).length;
    return `<div class="atlas-summary">
      <span>${t(scan.examples.length === 1 ? '{progress} example scanned' : '{progress} examples scanned',
        {progress:`<strong>${count(complete)} / ${count(scan.examples.length)}</strong>`})}</span>
      <span>${t('{n} eligible weights', {n:`<strong>${count(scan.coordinates)}</strong>`})}</span>
      ${scan.execution?.compute_dtype ? `<span>${t('{dtype} compute', {dtype:`<strong>${esc(scan.execution.compute_dtype)}</strong>`})}</span>` : ''}
      ${scan.excluded ? `<span>${t('{n} excluded', {n:`<strong>${count(scan.excluded)}</strong>`})}</span>` : ''}
    </div>`;
  }
  function renderCoverage(scan) {
    const eligible = list(scan.tensors), skipped = list(scan.skipped);
    return `<details data-disclosure="atlas-coverage">
      <summary>${t("Scan coverage")}</summary>
      <p class="atlas-copy">${t('{tensors} stored tensors span {coordinates} eligible coordinates.',
        {tensors:count(eligible.length), coordinates:count(scan.coordinates)})}
      ${t('{size} of scores saved for completed examples. Shared parameters use a single coordinate with aliases.',
        {size:bytes(scan.bytes_per_example * list(scan.completed).length)})}</p>
      ${scan.method ? `<p class="caption">${esc(scan.method)}${scan.storage_dtype ? ' · ' + t('{dtype} score storage', {dtype:esc(scan.storage_dtype)}) : ''}</p>` : ''}
      ${list(scan.measurements).some(m => m.head?.eligible_coordinates > 0) ?
        `<p class="caption">${t('The output-layer formula covers {n} or more coordinates per completed example. Eligibility depends on the input tokens.',
          {n:count(Math.min(...scan.measurements.map(m => m.head?.eligible_coordinates || 0)))})}</p>` : ''}
      ${skipped.length ? `<ul class="atlas-run-log">${skipped.map(x => `<li>
        <code>${esc(x.tensor)}</code> <span>${t('{n} excluded', {n:count(x.count)})} · ${esc(t(x.reason.replaceAll('_', ' ')))}</span>
      </li>`).join('')}</ul>` : `<p class="caption">${t("All stored coordinates in this scan are eligible.")}</p>`}
      ${scan.execution ? `<p class="caption">${esc(t('Run on {device} with {dtype} compute and {precision} precision.', {
          device:scan.execution.device, dtype:scan.execution.compute_dtype, precision:scan.execution.execution_precision
        }))}</p>` : ''}
    </details>`;
  }
  function renderStatus() {
    const job = data.job;
    if (!job || job.status === 'succeeded') return '';
    const isRunning = live(job), progress = job.progress;
    const activity = {atlas: t("Scan"), atlas_roles: t("Behavior search"), atlas_dose: t("Direct measurement")}[job.kind] || t("Atlas job");
    const title = {
      queued: t('{activity} queued', {activity}),
      running: job.cancel_requested ? t('Stopping {activity}', {activity:activity.toLowerCase()}) :
        ({atlas: t("Scanning weights"), atlas_roles: t("Searching full scores"), atlas_dose: t("Measuring weight changes")}[job.kind] || activity),
      cancelled: t('{activity} stopped', {activity}), failed: t('{activity} interrupted', {activity})
    }[job.status] || job.status;
    return `<section class="atlas-status" aria-label="${esc(t("Atlas job progress"))}">
      <div class="atlas-heading">
        <div><strong>${esc(title)}</strong></div>
        <div class="atlas-actions">
          ${isRunning ? button('cancel', job.kind === 'atlas' ? t("Pause scan") : t("Stop job"), job.cancel_requested ? 'disabled' : '', 'small') : ''}
          ${!isRunning ? button('clear-job', t("Dismiss"), '', 'small ghost') : ''}
          ${data.pollFailures ? button('reconnect', t("Reconnect"), '', 'small') : ''}
        </div>
      </div>
      ${isRunning ? `<progress aria-label="${esc(t("Atlas job progress"))}"
        ${progress?.total_tasks > 0 ? `max="${progress.total_tasks}" value="${progress.completed_tasks}"` : ''}></progress>
        <p class="caption" role="status">${job.cancel_requested ? t("Waiting for the current computation to stop.") :
          progress?.total_tasks > 0 ? t(job.kind === 'atlas' ? '{done} of {total} examples processed' : '{done} of {total} tasks processed',
            {done:count(progress.completed_tasks), total:count(progress.total_tasks)}) :
            job.status === 'queued' ? t("The job starts after earlier research work finishes.") : t("Preparing the checkpoint and analysis.")}</p>` :
        `<p class="caption">${job.status === 'failed' ? esc(displayError(job.error || "The job did not finish.")) :
          job.kind === 'atlas' ? t("Finished examples stay saved. Choose Resume scan to continue.") : t("Start a new job to try again.")}</p>`}
    </section>`;
  }
  function renderLibrary() {
    const scans = list(data.inventory?.scans);
    if (!scans.length) return '';
    return `<div class="atlas-library">
      <label class="atlas-field">${t("Saved scans")}<select id="atlas-scan" ${data.loading ? 'aria-busy="true"' : ''}>
        <option value="">${t("Choose a scan")}</option>
        ${scans.map(scan => option(scan.id, scanName(scan) + ' · ' + t('{done}/{total} examples', {
          done:list(scan.completed).length, total:list(scan.examples).length
        }) + (scan.created_at ? ' · ' + time(scan.created_at) : ''), data.selected)).join('')}
      </select></label>
      ${button('refresh', icon('refresh') + `<span class="atlas-refresh-label">${t('Refresh scans')}</span>`,
        `aria-label="${esc(t('Refresh scans'))}" ${live(data.job) ? 'disabled' : ''}`, 'small ghost atlas-refresh')}
    </div>`;
  }
  function renderDraft() {
    const draft = data.draft;
    const presets = list(data.inventory?.presets);
    const canStartWithPreset = presets.length && !draft.examples.some(e => e.prompt || e.target || e.group);
    return `<section class="panel atlas-section atlas-plan-panel" aria-labelledby="atlas-plan-title">
      <div class="atlas-heading"><div><h2 id="atlas-plan-title" tabindex="-1">${t("New scan")}</h2>
        <p class="atlas-copy">${t('Choose examples with a target answer. Give related examples the same behavior label.')}</p>
      </div>${button('hide-plan', data.scan ? t("Back to scan") : t('Back to scans'), '', 'small ghost')}</div>
      <form id="atlas-plan" class="atlas-draft">
        <div class="atlas-index">
          <label class="atlas-field">${t("Scan name")}<input id="atlas-scan-name" name="name" value="${esc(draft.name)}" required maxlength="80" placeholder="${esc(t("Language and arithmetic"))}"></label>
          <label class="atlas-field">${t("Example preset")}<select id="atlas-preset"><option value="">${t("Choose examples")}</option>
            ${presets.map((p, i) => option(i, t(p.name), draft.preset)).join('')}
          </select></label>
        </div>
        ${canStartWithPreset ? `<div class="atlas-starter atlas-actions">
          ${button('starter-preset', t('Fill in starter examples'))}
          <p class="caption">${t('A preset fills in editable examples. Review them before running the scan.')}</p>
        </div>` : ''}
        <div class="atlas-plan-footer">
          <div class="atlas-actions"><button id="atlas-start" type="submit" class="primary"
            ${data.pending || live(data.job) || budget().blocked ? 'disabled' : ''}>${icon('play')}${t("Start scan")}</button>
            ${button('scan-settings', t('Adjust scan settings'), '', 'ghost')}
            <span class="caption atlas-budget" id="atlas-budget" role="status">${budgetText(budget())}</span></div>
          <p class="caption">${t("Scans save each finished example. FP32 reference execution can require more model memory.")}</p>
        </div>
        <div class="atlas-example-heading">
          <h3>${t('Examples')}</h3>
          <p class="caption">${t('Enter the exact continuation you want to score, including any leading space.')}</p>
        </div>
        <div class="atlas-prompt-set">
          ${data.draft.examples.map((example, i) => `<fieldset class="atlas-example">
            <legend>${t('Example {n}', {n:i + 1})}</legend>
            ${[
              ['prompt', t("Prompt"), 8192],
              ['target', t("Target continuation"), 2048],
              ['group', t("Behavior"), 80]
            ].map(([field, label, max]) => {
              const attributes = `id="atlas-example-${i}-${field}" data-example="${i}" data-part="${field}"
                aria-label="${esc(t('{label} {n}', {label, n:i + 1}))}" maxlength="${max}" ${field === 'prompt' ? '' : 'required'}`;
              return `<label class="atlas-field">${label}${field === 'group'
                ? `<input ${attributes} value="${esc(example[field])}" placeholder="${esc(t("Addition"))}">`
                : `<textarea ${attributes} rows="2" spellcheck="false">${esc(example[field])}</textarea>`}</label>`;
            }).join('')}
            ${button('remove-example', icon('cross'), `data-index="${i}" aria-label="${esc(t('Remove example {n}', {n:i + 1}))}" ${data.draft.examples.length < 2 ? 'disabled' : ''}`, 'ghost')}
          </fieldset>`).join('')}
        </div>
        <div class="atlas-actions">
          ${button('add-example', t("Add example"), data.draft.examples.length >= maxExamples ? 'disabled' : '', 'small')}
          ${draft.examples.length > 4 ? button('review-scan', t('Review and start'), '', 'ghost') : ''}
          <span class="caption">${t('{done} of {total} examples', {done:count(data.draft.examples.length), total:maxExamples})}</span>
        </div>

        <div class="atlas-plan-settings">
          <h3 id="atlas-plan-settings" tabindex="-1">${t('Scan settings')}</h3>
          <div class="atlas-method-controls">
            <label class="atlas-field">${t("Scan method")}<select id="atlas-method" data-draft="method">
              ${[['linear', t("Gradient estimate")], ['hybrid', t("Analytic output layer + gradient")], ['curvature', t("Curvature estimate · experimental")]]
                .map(([key, label]) => option(key, label, draft.method)).join('')}
            </select></label>
            <label class="atlas-field">${t("Execution precision")}<select id="atlas-precision" data-draft="precision">
              ${[['current', t("Server default")], ['reference', t("FP32 reference")], ['native', t("Checkpoint native")]]
                .map(([key, label]) => option(key, label, draft.precision)).join('')}
            </select></label>
            <p class="caption">${draft.method === 'hybrid' ?
              t("Uses the output-layer formula where supported. A gradient estimate covers other coordinates.") :
              draft.method === 'curvature' ?
                t("Estimates how each coordinate’s effect changes with its value. More probes take longer. Use FP32 reference execution.") :
                t("Uses the local gradient to estimate the effect of removing each weight.")}</p>
          </div>
          <details data-disclosure="atlas-scan-options"><summary>${t("Score storage and import")}</summary>
            <div class="atlas-method-controls">
              <label class="atlas-field">${t("Score storage")}<select id="atlas-storage" data-draft="storage_dtype">
                ${[['bf16',t("BF16 · smaller files")],['fp32',t("FP32 · preserves small changes")]]
                  .map(([key,label]) => option(key,label,draft.storage_dtype)).join('')}
              </select></label>
              ${draft.method === 'curvature' ? `<label class="atlas-field">${t("Hessian probes")}
                <input id="atlas-probes" data-draft="probes" type="number" min="1" max="32" value="${esc(draft.probes)}"></label>` : ''}
              <label class="atlas-field">${t("Import a JSON prompt set")}<input id="atlas-import-examples" type="file" accept=".json,application/json"></label>
              <p class="caption">${t("Import an array of objects with prompt, target and group fields.")}</p>
            </div>
          </details>

        </div>
      </form>
    </section>`;
  }
  function renderMatrix(scan) {
    const values = list(scan.matrix);
    if (!values.length) return '';
    const groups = [...new Set(values.map(x => x.group))];
    const layers = [...new Set(values.map(x => String(x.layer)))].sort((a, b) =>
      a === 'other' ? 1 : b === 'other' ? -1 : Number(a) - Number(b) || a.localeCompare(b));
    const entries = new Map(values.map(x => [JSON.stringify([String(x.layer), x.group]), x]));
    const strongest = Math.max(0, ...values.map(x => Math.max(0, Number(x.mean_abs) || 0)));
    const first = values[0];
    const tab = data.mapCell && entries.has(JSON.stringify(data.mapCell)) ?
      data.mapCell : [String(first.layer), first.group];
    const cell = (layer, group, rowIndex, colIndex) => {
      const entry = entries.get(JSON.stringify([layer, group]));
      if (!entry) return `<td><span class="faint" aria-label="${esc(t("No estimates"))}">—</span></td>`;
      const scale = strongest ? Math.round(7 + 45 * Math.sqrt(entry.mean_abs / strongest)) : 0;
      const label = t('{layer}, {group}, mean absolute estimated change {value}', {
        layer:layerName(layer), group, value:magnitude(entry.mean_abs)
      });
      const selected = data.visibleFilters.layer === layer && data.visibleFilters.group === group;
      return `<td><button type="button" class="atlas-map-cell" style="--atlas-strength:${scale}%"
        data-atlas="filter-map" data-layer="${esc(layer)}" data-group="${esc(group)}" title="${esc(label)}"
        data-row="${rowIndex}" data-col="${colIndex}" tabindex="${tab[0] === layer && tab[1] === group ? 0 : -1}"
        aria-label="${esc(label)}" aria-pressed="${selected}">${magnitude(entry.mean_abs)}</button></td>`;
    };
    return `<section class="atlas-section" aria-labelledby="atlas-map-title">
      <div class="atlas-heading">
        <div><h2 id="atlas-map-title">${t("Layers by behavior")}</h2>
        <p class="atlas-copy">${t("Select a cell to find the weights with the largest estimated effect in that layer.")}</p></div>
        <div class="atlas-scale"><span class="atlas-scale-swatch" aria-hidden="true"></span>${t("Mean absolute estimated change")}</div>
      </div>
      <p id="atlas-map-keys" class="caption">${t("Use the arrow keys to move between cells and Enter to apply a filter.")}</p>
      <div class="atlas-map" tabindex="0" role="region" aria-label="${esc(t("Layer and behavior matrix"))}" aria-describedby="atlas-map-keys">
        <table aria-labelledby="atlas-map-title"><thead><tr>
          <th scope="col">${t("Layer")}</th>${groups.map(g => `<th scope="col">${esc(g)}</th>`).join('')}
        </tr></thead><tbody>${layers.map((layer, row) => `<tr><th scope="row">${esc(layerName(layer))}</th>
          ${groups.map((group, col) => cell(layer, group, row, col)).join('')}</tr>`).join('')}</tbody></table>
      </div>
    </section>`;
  }
  function renderSearch(scan) {
    const groups = [...new Set(scan.examples.map(x => x.group))];
    const layers = [...new Set(list(scan.matrix).map(x => String(x.layer)))].sort((a, b) =>
      a === 'other' ? 1 : b === 'other' ? -1 : Number(a) - Number(b));
    const filter = data.filters;
    return `<section class="atlas-section" aria-labelledby="atlas-search-title">
      <div class="atlas-heading">
        <div><h2 id="atlas-search-title" tabindex="-1">${t("Find weights")}</h2>
          <p class="atlas-copy">${t('Search estimated effects by behavior, layer, or tensor.')}</p>
        </div>
        ${exact ? button('search-exact', t('Search exact results'), '', 'ghost') : ''}
      </div>
      ${data.searchError ? `<div class="atlas-notice" id="atlas-search-error" tabindex="-1" role="alert">
        <strong>${t('Search could not finish.')}</strong>
        <span>${esc(displayError(data.searchError))}</span>
        ${data.results ? `<span class="caption">${t('The previous results are still available.')}</span>` : ''}
        ${button('dismiss-search', t('Dismiss'), '', 'small ghost')}
      </div>` : ''}
      <form id="atlas-search" class="atlas-filters">
        <label class="atlas-field atlas-search-query">${t("Search")}<input id="atlas-query" data-filter="query" type="search"
          maxlength="512" placeholder="${esc(t("For example, addition or mlp"))}" value="${esc(filter.query)}"></label>
        <button type="submit" class="primary atlas-submit-search" ${data.searchPending || busy() ? 'disabled' : ''}>
          ${icon('search')}${data.resultsMode === 'browse' ? t("Apply filters") : t("Search")}</button>
        ${selectField('group', t("Behavior"), [['', t("All behaviors")], ...groups.map(x => [x, x])], filter.group)}
        ${selectField('layer', t("Layer"), [['', t("All layers")], ...layers.map(x => [x, layerName(x)])], filter.layer)}
        ${selectField('direction', t("Estimated effect on removal"), [['any', t("Either direction")],
          ['positive', t("Raises target score")], ['negative', t("Lowers target score")]],
          data.resultsMode === 'browse' ? 'any' : filter.direction, data.resultsMode === 'browse')}
        <div class="atlas-search-actions atlas-actions">
          ${button('similar', t("Similar examples"), 'id="atlas-similar" ' + (!filter.query.trim() || data.similar?.loading ? 'disabled' : ''), 'ghost')}
          ${button('clear-filters', t("Clear filters"), busy() ? 'disabled' : '', 'small ghost')}
          ${button('jump-validation', t("Search saved measurements"), 'id="atlas-validation-shortcut"', 'small ghost')}
        </div>
        ${renderRoleSearch(scan, groups)}
      </form>
      ${renderSimilar(scan)}
      <details class="atlas-disclosure" data-disclosure="atlas-search-help"><summary>${t("Search examples and score coverage")}</summary>
        <p class="caption">${t('Try {target}, {layer}, or an exact address such as {address}.', {
          target:'<code>target:Tokyo</code>', layer:'<code>layer 3</code>', address:'<code>head.weight[2, 5]</code>'
        })}
          ${t('Search matches words and known phrases in English and Korean. Similar examples uses cosine similarity between token embeddings from this checkpoint. Search ranks indexed effects, up to 32 in each direction per tensor and example. Exact lookup reads any stored coordinate.')}</p>
      </details>
      <details class="atlas-disclosure" data-disclosure="atlas-coordinate" ${data.address.tensor ? 'open' : ''}>
        <summary>${t("Look up an exact coordinate")}</summary>
        <form id="atlas-lookup" class="atlas-lookup">
          <label class="atlas-field">${t("Tensor")}<input id="atlas-tensor" name="tensor" required maxlength="2048" list="atlas-tensors"
            placeholder="model.layers.0.mlp.up_proj.weight" value="${esc(data.address.tensor)}"></label>
          <datalist id="atlas-tensors">${list(scan.tensors).map(x => option(x.tensor, x.tensor, '')).join('')}</datalist>
          <label class="atlas-field">${t("Zero-based indices")}<input id="atlas-indices" name="indices" maxlength="256"
            placeholder="12, 34" value="${esc(data.address.indices)}"></label>
          <button type="submit" ${data.profilePending ? 'disabled' : ''}>${t("Look up")}</button>
        </form>
        <p class="caption">${t("Use one comma-separated index per dimension. Leave indices empty for a scalar tensor.")}</p>
      </details>
    </section>`;
  }
  function renderRoleSearch(scan, groups) {
    const role = data.role;
    return `<details class="atlas-search-actions atlas-disclosure" data-disclosure="atlas-role-search"><summary>${t("Search all scores by behavior")}</summary>
      <div class="atlas-analysis">
        <p class="atlas-copy">${t("Use the Behavior filter above to choose what should change. Add a behavior to preserve or require an effect across several examples. This search reads every stored score and can take longer.")}</p>
        <p class="caption">${t('Try a search like {query}. The results show which behaviors the search used.',
          {query:'<q>Removing weights improves addition while preserving English grammar</q>'})}</p>
        <div class="atlas-validation-grid">
          <label class="atlas-field">${t("Preserve behavior")}<select id="atlas-role-preserve" data-role="preserve">
            ${[['', t("No preservation filter")], ...groups.filter(g => g !== data.filters.group).map(g => [g, g])]
              .map(([key, label]) => option(key, label, role.preserve)).join('')}
          </select></label>
          <label class="atlas-field">${t("Maximum absolute effect to preserve")}<input id="atlas-role-threshold" data-role="threshold"
            type="number" min="0" step="any" value="${esc(role.threshold)}"></label>
          <label class="atlas-field">${t("Minimum absolute effect")}<input id="atlas-role-minimum" data-role="minimum"
            type="number" min="0" step="any" value="${esc(role.minimum)}"></label>
          <label class="atlas-field">${t("Minimum direction agreement (%)")}<input id="atlas-role-stability" data-role="stability"
            type="number" min="0" max="100" step="1" value="${esc(role.stability)}"></label>
          <label class="atlas-field">${t("Minimum examples per behavior")}<input id="atlas-role-examples" data-role="examples"
            type="number" min="1" max="${scan.completed.length}" step="1" value="${esc(role.examples)}"></label>
        </div>
        <div class="atlas-actions">${button('role-search', t("Search all scores"), busy() ? 'disabled' : '', 'primary')}</div>
      </div>
    </details>`;
  }
  function renderSimilar(scan) {
    const similar = data.similar;
    if (!similar) return '';
    const matches = list(similar.matches).filter(hit => scan.examples[hit.example_index]);
    return `<div class="atlas-similar" aria-labelledby="atlas-similar-title">
      <h3 id="atlas-similar-title" tabindex="-1">${t("Similar examples")}</h3>
      <p class="caption" role="status">${similar.loading ? t("Comparing the query with the scanned examples…") : similar.error ?
        esc(displayError(similar.error)) : !matches.length ? t("No embedding matches are available for this checkpoint and query. Try text search.") :
          t("Choose an example to find weights for its behavior. Similarity compares example wording in the local model.")}</p>
      ${matches.length ? `<ul class="atlas-run-log">${matches.map(hit => {
        const example = scan.examples[hit.example_index];
        return `<li>
          <div><strong>${esc(example.group)}</strong>
            <span class="caption"> · ${t('cosine {value}', {value:signed(hit.similarity)})}</span><p>${esc(example.prompt)}</p></div>
          ${button('similar-pick', t("Find weights"),
            `data-index="${hit.example_index}" aria-label="${esc(t('Find weights for similar example {n}', {n:hit.example_index + 1}))}"`, 'small')}
        </li>`;
      }).join('')}</ul>` : ''}
    </div>`;
  }
  function renderHits(scan) {
    const hits = list(data.results?.hits);
    const browsing = data.resultsMode === 'browse', roles = data.resultsMode === 'roles';
    const verification = roles && roleVerification();
    const from = browsing ? Number(data.results?.start || 0) : data.resultsPage * pageSize;
    const total = browsing ? Number(data.results?.total || 0) : hits.length;
    const visible = browsing ? hits : hits.slice(from, from + pageSize);
    const loading = data.searchPending ? t("Searching saved scores…") : data.results
      ? (total ? t(browsing ? '{n} matching coordinates' : '{n} ranked results', {n:count(total)}) : t("No matching weights. Try a tensor name or a less specific filter."))
      : t("Search the scan or choose a cell in the layer map.");
    const applied = data.visibleFilters;
    const filters = data.results && !roles ? [
      applied.group, applied.layer !== '' && layerName(applied.layer),
      !browsing && (applied.direction === 'positive' ? t('Raises target score') :
        applied.direction === 'negative' ? t('Lowers target score') : '')
    ].filter(Boolean) : [];
    return `<section class="atlas-section" aria-labelledby="atlas-hits-title">
      <div><h3 id="atlas-hits-title" tabindex="-1">${roles ? t("Behavior search results") : browsing ? t("Browse all weights") : t("Ranked weights")}</h3>
        <p class="caption" role="status">${loading}</p>
        ${filters.length ? `<ul class="atlas-active-filters" aria-label="${esc(t('Applied filters'))}">
          ${filters.map(value => `<li>${esc(value)}</li>`).join('')}</ul>` : ''}
        ${roles && data.results ? `<p class="caption">${t('{matched} matched in {scanned} scanned coordinates. Showing the top {n}.', {
          matched:count(data.results.matched ?? 0),
          scanned:count(data.results.scanned ?? data.results.total ?? 0), n:count(hits.length)
        })}</p>
          <p class="caption"><strong>${t("Target")}</strong> ${esc(list(data.results.targets).join(', '))}
            ${data.results.direction === 'positive' ? ' · ' + t('removal raises score') : data.results.direction === 'negative' ? ' · ' + t('removal lowers score') : ''}</p>
          ${Object.keys(data.results.preserve || {}).length ? `<p class="caption"><strong>${t("Preserve")}</strong>
            ${Object.entries(data.results.preserve).map(([g,value]) => `${esc(g)} ≤ ${magnitude(value)}`).join(', ')}</p>` : ''}` : ''}</div>
      <div class="atlas-actions">${button('result-mode', browsing || roles ? t("Return to ranked weights") : t("Browse all weights"), '', 'small')}
      </div>
      ${browsing ? `<p class="caption">${t("Coordinates follow their stored tensor order and include zero estimates. Direction filtering applies to ranked search.")}</p>` :
        hits.length ? `<p class="caption">${t("A positive score means removing the weight may raise the target score.")}</p>` : ''}
      <div class="atlas-results" aria-busy="${data.searchPending}">
        ${visible.map((hit, i) => `<button type="button" class="atlas-result" data-atlas="result" data-index="${(browsing ? 0 : from) + i}"
          aria-pressed="${Boolean(data.profile && coordinate(data.profile) === coordinate(hit))}">
          <code>${esc(coordinate(hit))}</code>
          <span class="atlas-number ${sign(hit.score)}" aria-label="${esc(t('Estimated change {value}', {value:signed(hit.score)}))}">${signed(hit.score)}</span>
          <span class="atlas-result-meta"><span>${esc(displayExample(scan, hit.example_index))}</span>
            <span>${esc(layerName(hit.layer))}</span>
            ${roles ? list(hit.groups).slice(0, 3).map(g => `<span>${esc(g.group)} ${signed(g.mean)} ·
              ${Number.isFinite(g.stability) ? t('{n}% direction agreement', {n:Math.round(100 * g.stability)}) : t('{n} examples', {n:count(g.observed || 0)})}</span>`).join('') : ''}
          </span>
        </button>`).join('')}
      </div>
      ${verification || exact && hits.length && !browsing ? `<div class="atlas-next">
        <h4>${t('Verify a candidate')}</h4>
        <div class="atlas-actions">
          ${verification ? button('verify-top', t("Verify top matches"), busy() ? 'disabled' : '', 'small') : ''}
          ${verification ? button('new-prompts', t("Test on new prompts"), busy() ? 'disabled' : '', 'small ghost') : ''}
          ${exact && hits.length && !browsing ? button('exact-results', t("Analyze top matches exactly"), busy() ? 'disabled' : '', 'small ghost') : ''}
        </div>
        ${verification ? `<p class="caption">${t('Measure complete removal for {weights} weights across {examples} target and preservation examples.',
          {weights:count(verification.coordinates.length), examples:count(verification.example_indices.length)})}
          ${t('Use new prompts to check whether those effects carry over.')}</p>` : ''}
      </div>` : ''}
      ${total > pageSize ? `<div class="atlas-result-pages">
        ${button('prev-page', t("Previous"), from === 0 || data.searchPending ? 'disabled' : '', 'small')}
        ${button('next-page', t("Next"), from + pageSize >= total || data.searchPending ? 'disabled' : '', 'small')}
        <span class="caption">${t('{first}–{last} of {total}', {first:count(from + 1), last:count(Math.min(from + pageSize, total)), total:count(total)})}</span>
      </div>` : ''}
      ${browsing && total ? `<details data-disclosure="atlas-browse-offset"><summary>${t("Jump to a storage offset")}</summary>
        <form id="atlas-browse-offset" class="atlas-actions">
          <label class="atlas-field">${t("Zero-based offset")}<input id="atlas-offset" name="offset" type="number"
            min="0" max="${total - 1}" step="1" value="${from}" required></label>
          <button type="submit" ${data.searchPending ? 'disabled' : ''}>${t("Jump")}</button>
        </form>
      </details>` : ''}
    </section>`;
  }
  function renderExample(example, index, active) {
    return `<details ${active ? 'open' : ''} data-disclosure="atlas-example-${index}">
      <summary>${esc(example.group)} · ${t('Example {n}', {n:index + 1})}</summary>
      <p class="caption">${t("Prompt")}</p><p><code class="atlas-example-text">${esc(example.prompt)}</code></p>
      <p class="caption">${t("Target continuation")}</p><p><code class="atlas-example-text">${esc(example.target)}</code></p>
    </details>`;
  }
  function renderEvidence() {
    if (!data.evidence) return '';
    const {hits, loading, error, truncated} = data.evidence;
    if (loading) return `<p class="caption">${t("Checking for saved direct measurements…")}</p>`;
    if (error) return `<p class="caption">${t('Saved measurements are unavailable.')} ${esc(displayError(error))}</p>`;
    if (!list(hits).length) return `<p class="caption">${truncated ?
      t("No direct measurements found within the saved records searched.") :
      t("Direct measurements for this coordinate will appear here after a matching experiment.")}</p>`;
    return `<details class="atlas-saved" data-disclosure="atlas-evidence">
      <summary>${t('Saved direct measurements ({n})', {n:count(hits.length)})}</summary>
      <p class="caption">${t("These experiments used matching weights. Each record has its own prompts and tested changes.")}</p>
      <ul class="atlas-run-log">${hits.map((item, i) => `<li>
        <div><strong>${esc(time(item.created_at))}</strong>
          <p>${esc(item.summary || t("Direct intervention recorded."))}</p>
          ${list(item.groups).length ? `<p class="caption">${esc(item.groups.join(', '))}</p>` : ''}</div>
        ${openEvidence ? button('evidence', t("Open measurement"), `data-index="${i}" ${data.handoff ? 'disabled' : ''}`, 'small') : ''}
      </li>`).join('')}</ul>
    </details>`;
  }
  function compareZero(effect) {
    if (effect.unused) return '';
    for (const hit of list(data.evidence?.hits).slice().sort((a,b)=>b.created_at.localeCompare(a.created_at))) {
      const row = list(hit.comparisons).find(item=>item.example_index===effect.example_index);
      if (!row) continue;
      const verdict = row.delta === 0 ? t("No measured change") : effect.score === 0 ? t("Zero estimate") :
        Math.sign(row.delta) === Math.sign(effect.score) ? t("Same direction") : t("Opposite direction");
      return `<div class="atlas-comparison"><span>${t('Estimate {value}', {value:signed(effect.score)})}</span>
        <strong>${t('Measured {value}', {value:signed(row.delta)})}</strong><span>${verdict}</span></div>`;
    }
    return '';
  }
  function weightInterpretation(profile) {
    const source = profile.interpretation;
    if (!source || !window.NWLI18n || window.NWLI18n.locale === 'en') return source;
    const groups = list(profile.groups);
    const main = groups[0];
    if (!main || !main.mean_abs) return t(source);
    if (main.observed === 1) {
      const key = main.lower
        ? 'The largest mean absolute estimate is for {group}. Zeroing this weight may lower the target score on the only observed example in this group.'
        : 'The largest mean absolute estimate is for {group}. Zeroing this weight may raise the target score on the only observed example in this group.';
      return t(key, {group:main.group});
    }
    return t('The strongest mean absolute estimate is for {group}. Zeroing this weight predicts {lower} lower, {higher} higher and {neutral} unchanged target scores across {n} observed examples.', {
      group:main.group, lower:count(main.lower), higher:count(main.higher), neutral:count(main.neutral), n:count(main.observed)
    });
  }
  function structuralLabel(text, description) {
    return text.startsWith('This key/value group serves ') && Number.isInteger(description.query_head_count)
      ? t('This key/value group serves {n} query heads.', {n:description.query_head_count}) : t(text);
  }
  function renderProfile(scan) {
    const profile = data.profile;
    if (!profile) return `<section id="atlas-detail" class="atlas-section" aria-labelledby="atlas-detail-heading">
      <h3 id="atlas-detail-heading" tabindex="-1">${t("Weight details")}</h3>
      <p class="caption" role="status">${data.profilePending ? t("Reading estimates for that weight…") :
        t("Choose a ranked weight or enter an exact coordinate to see its context and estimates.")}</p>
      ${renderPinned(scan)}</section>`;
    const description = profile.description || {}, effects = list(profile.effects);
    const cap = Math.max(0, ...effects.map(x => Math.abs(x.score || 0)));
    const role = description.role || description.component;
    const circuit = [
      description.layer == null ? '' : layerName(description.layer),
      description.component && description.component !== role ? t(description.component.replaceAll('_', ' ')) : t(role || ''),
      description.head == null ? '' : t(description.head_kind === 'key_value' ? 'KV group {n}' : 'Head {n}', {n:description.head}),
      list(description.query_heads).length ? t('Query heads {n}', {n:description.query_heads.join(', ')}) : '',
      description.head_channel == null ? '' : t('Head channel {n}', {n:description.head_channel}),
      description.neuron == null ? '' : t('Neuron {n}', {n:description.neuron}),
      description.residual_channel == null ? '' : t('Residual channel {n}', {n:description.residual_channel}),
      description.token_id == null ? '' : t('Token {n}', {n:description.token_id}) +
        (description.token == null ? '' : ' ' + JSON.stringify(description.token))
    ].filter(Boolean);
    const neighbors = list(profile.neighbors);
    const pinned = data.pinned.some(x => coordinate(x) === coordinate(profile));
    return `<section id="atlas-detail" class="atlas-section" aria-labelledby="atlas-detail-heading" ${data.profilePending ? 'aria-busy="true"' : ''}>
      <div><h3 id="atlas-detail-heading" tabindex="-1">${t("Weight details")}</h3>
        <code class="atlas-address">${esc(coordinate(profile))}</code></div>
      <div class="atlas-evidence">
        ${[...new Set(effects.map(e => e.source || (e.unused ? 'unused' : 'linear')).filter(x => x !== 'unused'))]
          .map(source => `<span class="badge accent">${esc(method(source))}</span>`).join('') ||
          `<span class="badge neutral">${t("No recorded effect")}</span>`}
        ${list(data.evidence?.hits).length || data.dosePanel?.address === coordinate(profile) && data.dosePanel?.report ?
          `<span class="badge neutral">${t("Direct measurements available")}</span>` : ''}
        ${profile.value == null ? '' : `<span class="badge neutral">${t('Value {value}', {value:magnitude(profile.value)})}</span>`}
        ${role && typeof role === 'string' ? `<span class="badge neutral">${t("Model structure")}</span>` : ''}
      </div>
      ${role ? `<p class="atlas-role">${esc(t(role))}</p>` : ''}
      ${circuit.length ? `<div class="atlas-circuit" aria-label="${esc(t("Structural connections"))}">
        ${circuit.map(x => `<span>${esc(x.replaceAll('_', ' '))}</span>`).join('')}
      </div>` : ''}
      ${renderDoseControls(scan, profile)}
      ${list(description.notes).map(x => `<p class="caption">${esc(structuralLabel(x, description))}</p>`).join('')}
      ${profile.interpretation ? `<p class="atlas-copy">${esc(weightInterpretation(profile))}</p>` : ''}
      ${renderBehaviorSummary(profile)}
      <div>
        <h3>${t("Effect of removing this weight")}</h3>
        <p class="caption">${t("The unit is mean log probability per target token.")}</p>
      </div>
      ${renderEffects(scan, effects, profile.example_index, cap)}
      ${renderEvidence()}
      ${neighbors.length ? `<details data-disclosure="atlas-neighbors"><summary>${t('Related coordinates ({n})', {n:count(neighbors.length)})}</summary>
        <p class="caption">${t("These weights share a structural connection. You can select two to measure their joint effect.")}</p>
        <div class="atlas-results">${neighbors.map((item, i) => `<button type="button" class="atlas-result" data-atlas="neighbor" data-index="${i}">
          <code>${esc(coordinate(item))}</code><span class="atlas-number ${sign(item.score)}">${signed(item.score)}</span>
          <span class="atlas-result-meta">${esc(t(String(item.relation || '').replaceAll('_', ' ')))}</span>
        </button>`).join('')}</div>
      </details>` : ''}
      <div class="atlas-actions atlas-weight-actions">
        ${button('studio', t("Try in studio"), data.handoff ? 'disabled' : '')}
        ${button('open-weight', t("Open in Weights"), data.handoff ? 'disabled' : '')}
        ${exact ? button('exact-coordinate', t("Analyze this weight exactly"), busy() ? 'disabled' : '') : ''}
        ${button('pin', pinned ? t("Remove from verification") : t("Add to verification"),
          `aria-pressed="${pinned}" ${!pinned && data.pinned.length >= 2 ? 'disabled' : ''}`)}
      </div>
      ${openTool ? `<details data-disclosure="atlas-trace"><summary>${t("Investigate activation paths")}</summary>
        <p class="caption">${t("Prepare a follow-up experiment at the affected module to study a prompt-dependent signal.")}</p>
        <div class="atlas-actions">
          ${button('patch', t("Set up activation patching"), scan.examples.length < 2 || data.handoff ? 'disabled' : '', 'small')}
          ${button('sae', t("Set up sparse autoencoder"), data.handoff ? 'disabled' : '', 'small')}
        </div></details>` : ''}
      ${renderPinned(scan)}
    </section>`;
  }
  function renderEffects(scan, effects, active, cap) {
    const chosen = effects.findIndex(effect => effect.example_index === active);
    const ordering = chosen > 7 ? [effects[chosen], ...effects.filter((_,i) => i !== chosen)] : effects;
    const rows = items => `<ul class="atlas-effects">${items.map(effect => {
      const width = !cap ? 0 : Math.round(50 * Math.abs(effect.score || 0) / cap);
      const example = scan.examples[effect.example_index];
      const label = effect.unused ? t("Unused for this example") : method(effect.source || 'linear');
      return `<li>
        ${example ? renderExample(example, effect.example_index, effect.example_index === active) :
          `<span>${t('Example {n}', {n:effect.example_index + 1})}</span>`}
        <span class="atlas-effect-bar" aria-hidden="true"><span class="${sign(effect.score)}" style="--atlas-bar:${width}%"></span></span>
        <span class="atlas-number ${sign(effect.score)}" title="${esc(label)}">
          ${effect.unused ? t("Unused") : signed(effect.score)}
          ${effect.source === 'analytic' ? `<span class="atlas-score-formula">${t("formula")}</span>` : ''}
        </span>
        ${compareZero(effect)}
      </li>`;
    }).join('')}</ul>`;
    return rows(ordering.slice(0, 8)) + (ordering.length > 8 ?
      `<details data-disclosure="atlas-extra-effects"><summary>${t('More examples ({n})', {n:count(ordering.length - 8)})}</summary>
        ${rows(ordering.slice(8))}</details>` : '');
  }
  function renderBehaviorSummary(profile) {
    const groups = list(profile.groups ?? profile.behaviors);
    if (!groups.length) return '';
    return `<details data-disclosure="atlas-behavior-summary"><summary>${t("Direction across examples")}</summary>
      <div class="table-wrap"><table class="atlas-dose-table"><thead><tr><th scope="col">${t("Behavior")}</th>
        <th scope="col">${t("Mean effect")}</th><th scope="col">${t("Direction agreement")}</th><th scope="col">${t("Observed")}</th></tr></thead>
        <tbody>${groups.map(g => `<tr><th scope="row">${esc(g.group)}</th><td>${delta(g.mean)}</td>
          <td>${Number.isFinite(g.stability) ? Math.round(100 * g.stability) + '%' :
             g.observed ? Math.round(100 * Math.max(g.higher, g.lower) / g.observed) + '%' : '—'}</td>
          <td>${count(g.observed ?? 0)}</td></tr>`).join('')}</tbody>
      </table></div></details>`;
  }
  function renderDoseControls(scan, profile) {
    const doses = data.dose;
    const panel = data.dosePanel;
    const matching = panel?.address === coordinate(profile);
    const latest = matching ? panel.report : null;
    const full = list(scan.completed).length;
    return `<section class="atlas-analysis" aria-labelledby="atlas-dose-heading">
      <div class="atlas-heading"><div>
        <h3 id="atlas-dose-heading" tabindex="-1">${t("Measure what changes")}</h3>
        <p class="atlas-copy">${t('Run the model with smaller values of this weight to see how the target score changes.')}</p>
      </div><div class="atlas-actions">${button('dose', t("Measure this weight"), busy() ? 'disabled' : '', 'primary')}
      ${button('dose-saved', t("Find saved curves"), busy() ? 'disabled' : '', 'small ghost')}</div></div>
      ${!latest ? `<p class="caption">${t('The first measurement uses one example by default. Open the settings to change the examples or reduction percentages.')}</p>` : ''}
      <details data-disclosure="atlas-dose-options"><summary>${t("Measurement settings")}</summary>
        <div class="atlas-validation-grid">
          <label class="atlas-field">${t("Examples")}<select id="atlas-dose-examples" data-dose="examples">
            ${[['selected',t("Selected example")],['group',t("Selected behavior")],['all',t('All {n} scanned examples', {n:count(full)})]]
              .map(([key,label]) => option(key,label,doses.examples)).join('')}
          </select></label>
          ${doses.examples !== 'all' ? `<label class="atlas-field">${doses.examples === 'group' ? t("Example in the behavior") : t("Example to measure")}
            <select id="atlas-dose-focus" data-dose="example">
              ${[['', t("Strongest score for this weight")], ...scan.completed.map(i => [i, displayExample(scan, i) + ' · ' + (i + 1)])]
                .map(([key,label]) => option(key,label,doses.example)).join('')}
            </select></label>` : ''}
          <label class="atlas-field">${t("Execution precision")}${precisionSelect('dose', doses.precision)}</label>
          <label class="atlas-field">${t("Weight reductions (%)")}<input id="atlas-fractions" data-dose="fractions"
            value="${esc(doses.fractions)}" maxlength="140" placeholder="1, 10, 25, 50, 75, 100"></label>
          <label class="atlas-field">${t("Neutral score threshold")}<input id="atlas-dose-epsilon" data-dose="epsilon"
            type="number" min="0" step="any" value="${esc(doses.epsilon)}"></label>
        </div>
        <p class="caption">${t("Complete removal at 100% is always measured. Changes at or below the neutral threshold count as neutral when testing direction. Choose a different execution precision to compare behavior.")}</p>
      </details>
      ${matching && panel.loading ? `<p class="caption" role="status">${t("Finding the saved measurement…")}</p>` : ''}
      ${matching && panel.error ? `<p class="caption" role="alert">${esc(displayError(panel.error))}</p>` : ''}
      ${latest ? analysis.renderDose(panel, latest) : ''}
    </section>`;
  }
  function precisionSelect(type, current) {
    return `<select id="atlas-${type}-precision" data-${type}="precision">
      ${[['scan',t("Same precision as scan")], ['reference',t("FP32 reference")], ['native',t("Checkpoint native")]]
        .map(([key,label]) => option(key,label,current)).join('')}
    </select>`;
  }
  function renderPinned(scan) {
    if (!data.pinned.length) return '';
    return `<div class="atlas-verify-tray">
      <strong>${data.pinned.length === 1 ? t("One weight selected") : t("Two weights selected")}</strong>
      <ul class="atlas-run-log">${data.pinned.map((x, i) => `<li>
        <code>${esc(coordinate(x))}</code>${button('unpin', t("Remove"), `data-index="${i}" aria-label="${esc(t('Remove {weight} from verification', {weight:coordinate(x)}))}"`, 'small ghost')}
      </li>`).join('')}</ul>
      <div class="atlas-actions">${button('verify', data.pinned.length === 2 ? t("Set up joint measurement") : t("Set up direct measurement"),
        data.handoff ? 'disabled' : '')}
        ${exact ? button('exact-pinned', t("Analyze selected weights exactly"), busy() ? 'disabled' : '') : ''}
        ${data.pinned.length === 2 ? button('dose-pair', t("Measure pair interaction"), busy() ? 'disabled' : '', 'primary') : ''}
      </div>
      <p class="caption">${esc(t(scan.examples.length > 64 ? 'Influence map uses the first 64 examples from {scan}.' :
          'Influence map uses the examples from {scan}.', {scan:scanName(scan)}))}
        ${t('For a pair, compare removing both weights together with removing each one individually.')}</p>
    </div>`;
  }
  function renderValidation(scan) {
    const {validation, validations, sample} = data;
    const groups = [...new Set(scan.completed.map(i => exampleLabel(scan, i)))];
    return `<section class="atlas-section" aria-labelledby="atlas-validation-heading">
      <h2 id="atlas-validation-heading" tabindex="-1">${t("Validation and measured evidence")}</h2>
      <p class="atlas-copy">${t("Measure a sample across layers to check how well scan scores predict removal. Search saved measurements by sign, direction changes or interaction.")}</p>
      <details data-disclosure="atlas-sample"><summary>${t("Validate a sample across layers")}</summary>
        <form id="atlas-sample" class="atlas-analysis">
          <div class="atlas-validation-grid">
            <label class="atlas-field">${t("Number of weights")}<input id="atlas-sample-size" data-sample="size"
              type="number" min="1" max="128" value="${esc(sample.size)}" required></label>
            <label class="atlas-field">${t("Examples")}<select id="atlas-sample-examples" data-sample="examples">
              ${[['first', t("First scanned example")],['filtered', t("Behavior selected above")], ['all', t("All scanned examples")]]
                .map(([key,label]) => option(key,label,sample.examples)).join('')}
            </select></label>
            <label class="atlas-field">${t("Execution precision")}${precisionSelect('sample', sample.precision)}</label>
            <label class="atlas-field">${t("Random seed")}<input id="atlas-sample-seed" type="number"
              data-sample="seed" min="0" step="1" value="${esc(sample.seed)}" required></label>
          </div>
          <div class="atlas-actions"><button type="submit" class="primary" ${busy() ? 'disabled' : ''}>${t("Validate sample")}</button></div>
          <p class="caption">${t("Each sampled weight is measured at 10%, 50%, and 100% reduction. Reuse the seed to measure the same sample at another precision.")}</p>
        </form>
      </details>
      <details data-disclosure="atlas-validation-search"><summary>${t("Search saved measurements")}</summary>
        <form class="atlas-analysis" id="atlas-validation-search">
          <div class="atlas-validation-grid">
            <label class="atlas-field">${t("Measured evidence")}<select id="atlas-validation-filter" data-validation="filter">
              ${[['all',t("Any result")], ['reverse',t("Opposite to scan score")], ['flip',t("Direction changes as weight decreases")],
                ['jump',t("Large change between tested points")],['positive',t("Removal raises target score")],
                ['negative',t("Removal lowers target score")],['interaction',t("Pair interaction")]]
                .map(([key,label]) => option(key,label,validation.filter)).join('')}
            </select></label>
            <label class="atlas-field">${t("Behavior")}<select id="atlas-validation-group" data-validation="group">
              ${[['',t("All behaviors")],...groups.map(g => [g,g])].map(([key,label]) => option(key,label,validation.group)).join('')}
            </select></label>
            ${validation.filter === 'jump' ? `<label class="atlas-field">${t("Minimum reduction (%)")}<input id="atlas-validation-fraction" data-validation="fraction"
              type="number" min="0" max="100" step="any" value="${esc(validation.fraction)}"></label>` : ''}
            <label class="atlas-field">${t("Minimum absolute score change")}<input id="atlas-validation-delta" data-validation="delta"
              type="number" min="0" step="any" value="${esc(validation.delta)}"></label>
          </div>
          <div class="atlas-actions"><button type="submit" ${validations?.loading || busy() ? 'disabled' : ''}>${t("Find measurements")}</button></div>
        </form>
        ${renderValidationResults(scan)}
      </details>
    </section>`;
  }
  function renderValidationResults(scan) {
    const result = data.validations;
    if (!result) return '';
    if (result.loading) return `<p class="caption" role="status">${t("Looking for saved measurements…")}</p>`;
    if (result.error) return `<p class="caption" role="alert">${esc(displayError(result.error))}</p>`;
    const runs = list(result.runs), hits = list(result.hits);
    return `<div class="atlas-validation-results">
      <p class="caption" role="status">${result.total ? t('Showing {shown} of {total} matching measurements.', {shown:count(hits.length), total:count(result.total)}) :
        t("No saved measurements match. Measure a weight, validate a sample, or try different filters.")}</p>
      ${data.validationCoordinate ? `<p class="caption">${t("Weight")} <code>${esc(coordinate(data.validationCoordinate))}</code></p>` : ''}
      ${runs.length ? `<details data-disclosure="atlas-validation-runs"><summary>${t('Saved runs ({n})', {n:count(runs.length)})}</summary>
        <ul class="atlas-run-log">${runs.slice(0, 12).map((run, i) => {
          const summary = run.summary || {};
          return `<li class="atlas-validation-run"><div>
            <strong>${run.sampling ? t("Layer sample") : t("Direct measurement")}</strong>
            <p class="caption">${esc(time(run.created_at))} · ${esc(run.execution?.compute_dtype || t("execution precision recorded"))}
              ${summary.same_precision === false ? ' · ' + t('cross-precision') : ''}</p>
            <p class="caption">${Number.isFinite(summary.compared) ? t('{same} same direction · {opposite} opposite · {neutral} neutral · mean error {error}', {
              same:count(summary.match || 0), opposite:count(summary.reverse || 0),
              neutral:count(summary.neutral || 0), error:magnitude(summary.mae)
            }) : ''}</p></div>
            ${button('validation-run', t("Open run"), `data-index="${i}" ${busy() ? 'disabled' : ''}`, 'small')}
          </li>`;
        }).join('')}</ul></details>` : ''}
      ${hits.length ? `<div class="atlas-results">${hits.map((hit,i) => `<button type="button" class="atlas-result"
        data-atlas="validation-hit" data-index="${i}" ${busy() ? 'disabled' : ''}>
        <code>${esc(coordinate(hit))}</code>${delta(hit.delta)}
        <span class="atlas-result-meta"><span>${esc(displayExample(scan, hit.example_index))}</span>
          ${hit.same_precision === false ? `<span>${t("Cross-precision")}</span>` : ''}
          ${hit.comparison === 'reverse' ? `<span>${t("Opposite to scan")}</span>` : ''}
          ${hit.flip ? `<span>${t("Changes direction")}</span>` : ''}
          ${data.validation.filter === 'jump' && Number.isFinite(hit.jump) ?
            `<span>${t('Step {value} at {percentage}% reduction', {value:signed(hit.jump), percentage:magnitude(100 * hit.jump_fraction)})}</span>` : ''}
          ${Number.isFinite(hit.interaction) ? `<span>${t('Interaction {value}', {value:signed(hit.interaction)})}</span>` : ''}
        </span>
      </button>`).join('')}</div>` : ''}
    </div>`;
  }
  function renderScan(scan) {
    const estimate = budget(scan);
    const unfinished = remaining(scan) > 0;
    return `<div class="panel">
      <section class="atlas-section" aria-label="${esc(t("Scan status"))}">
        <div class="atlas-heading">
          ${scanSummary(scan)}
          ${unfinished ? button('resume', icon('play') + ' ' + t('Resume scan'),
            live(data.job) || data.pending || estimate.blocked ? 'disabled' : '', 'primary') : renderCoverage(scan)}
        </div>
        ${unfinished ? `<p class="caption">${t('{storage} remaining', {storage:budgetText(estimate)})}</p>${renderCoverage(scan)}` : ''}
      </section>
      ${!list(scan.completed).length ? `<section class="atlas-section"><p class="atlas-copy">
        ${t("Search and the layer map become available as soon as the first example is saved.")}</p></section>` :
        `${renderSearch(scan)}${renderMatrix(scan)}<div class="atlas-response">${renderHits(scan)}${renderProfile(scan)}</div>
          ${renderValidation(scan)}`}
    </div>`;
  }
  function renderEntry() {
    if (list(data.inventory?.scans).length) {
      return `<section class="panel atlas-section" aria-label="${esc(t('Scan library'))}">
        <div class="atlas-heading atlas-picker">${renderLibrary()}
          ${button('new-scan', icon('play') + ' ' + t('New scan'),
            'id="atlas-new-scan" ' + (data.composing || data.loading || live(data.job) ? 'disabled' : ''), 'primary')}
        </div>
      </section>`;
    }
    if (data.composing) return '';
    if (!data.inventory && data.error) return `<div class="atlas-actions">
      ${button('refresh', t('Retry loading scans'), '', 'primary')}</div>`;
    return `<section class="panel atlas-section atlas-empty" aria-labelledby="atlas-empty-title">
      <div class="atlas-empty-content">
        <h2 id="atlas-empty-title">${t('Explore weights by behavior')}</h2>
        <p class="atlas-copy">${t('Choose a few prompts and target answers to see which weights affect those scores.')}</p>
      </div>
      <div class="atlas-start-options">
        <div>
          ${button('new-scan', icon('play') + ' ' + t('New scan'),
            'id="atlas-new-scan" ' + (!data.inventory || data.loading || busy() ? 'disabled' : ''), 'primary')}
          <p class="caption">${t('Start with a fast ranking of estimated effects.')}</p>
        </div>
        ${exact ? `<div>
          ${button('mode-exact', t('Open exact analysis'))}
          <p class="caption">${t('Choose specific weights to measure directly and search the measured effects.')}</p>
        </div>` : ''}
      </div>
      ${!data.inventory ? `<p class="caption" role="status">${t('Loading scans…')}</p>` : ''}
    </section>`;
  }
  function view() {
    ensure();
    if (exact && mode === 'exact') return `<div class="atlas">${atlasModes()}${exact.view()}</div>`;
    return `<div class="atlas">
      ${atlasModes()}
      ${data.error ? `<div class="atlas-notice" role="alert"><span>${esc(displayError(data.error))}</span>
        ${button('dismiss', t("Dismiss"), '', 'small ghost')}</div>` : ''}
      ${renderStatus()}
      ${renderEntry()}
      ${data.composing ? renderDraft() : data.scan ? renderScan(data.scan) : ''}
    </div>`;
  }

  function checkedAddress(tensorInput, indicesInput) {
    const tensor = tensorInput.trim(), indices = indicesInput.trim();
    if (!tensor) throw atlasError("Enter the exact tensor name.");
    if (indices && !/^\d+(\s*,\s*\d+)*$/.test(indices)) throw atlasError("Use zero-based indices separated by commas.");
    const values = indices ? indices.split(',').map(Number) : [];
    if (values.some(i => !Number.isSafeInteger(i))) throw atlasError("An index is too large.");
    return {tensor, indices: values};
  }
  function checkedNumber(value, label, max, min = 0, integer = false) {
    const number = Number(value);
    if (String(value).trim() === '' || !Number.isFinite(number) || number < min || number > max ||
        (integer && !Number.isInteger(number))) throw atlasError('{label} must be between {min} and {max}.', {label, min, max});
    return number;
  }
  function checkedFractions(value) {
    const values = value.split(',').map(part => {
      const number = Number(part);
      if (!Number.isFinite(number) || number / 100 <= 0 || number > 100) throw atlasError("Enter weight reductions above 0% and up to 100%.");
      return number / 100;
    });
    if (!values.includes(1)) values.push(1);
    if (values.length > 16 || new Set(values).size !== values.length)
      throw atlasError("Enter up to 16 distinct reductions, including complete removal at 100%.");
    return values.sort((a,b) => a-b);
  }
  async function importExamples(file) {
    if (!file) return;
    const current = data;
    try {
      if (file.size > 4 * 1024 * 1024) throw atlasError("Choose a JSON file up to 4 MB.");
      const content = JSON.parse(await file.text());
      const examples = Array.isArray(content) ? content : content?.examples;
      if (!Array.isArray(examples) || !examples.length || examples.length > maxExamples ||
          examples.some(e => !e || typeof e.prompt !== 'string' || e.prompt.length > 8192 ||
            typeof e.target !== 'string' || !e.target || e.target.length > 2048 ||
            typeof e.group !== 'string' || !e.group.trim() || e.group.length > 80)) {
        throw atlasError('Import 1–{n} examples with prompt, target and group text.', {n:maxExamples});
      }
      if (current !== data || !current.composing) return;
      current.draft = {...current.draft, preset: '', examples: examples.map(({prompt, target, group}) => ({prompt, target, group})),
        name: current.draft.name || file.name.replace(/\.json$/i, '').slice(0,80)};
      current.error = '';
      show();
      focus('atlas-scan-name');
    } catch (error) {
      if (current === data) fail(error);
    }
  }
  async function loadLibrary({refresh = false, preferred = ''} = {}) {
    const current = data;
    if (current.loading) return;
    current.loading = true;
    current.error = '';
    show();
    try {
      const {jobs} = await api('/jobs');
      if (data !== current) return;
      const active = list(jobs).find(job => ['atlas', 'atlas_roles', 'atlas_dose'].includes(job.kind) && live(job) &&
        job.session_id === state.server.session_id && job.model_revision === state.server.model.revision);
      if (active && !current.job) {
        acceptJob(active);
        if (!current.inventory) return;
      }
      const inventory = await read('/atlas', () => data === current);
      if (data !== current || !inventory) return;
      current.inventory = inventory;
      if (!current.draftDefaultsSet && !current.composing) {
        current.draftDefaultsSet = true;
        if (inventory.demo === false) Object.assign(current.draft, {
          method: 'hybrid', precision: 'reference', storage_dtype: 'fp32'
        });
      }
      const available = list(inventory.scans);
      const choice = available.find(x => x.id === (preferred || current.selected)) || available[0];
      if (choice && (!current.scan || current.scan.id !== choice.id || refresh)) {
        await loadScan(choice.id, {clear: !current.scan || current.scan.id !== choice.id});
      }
    } catch (error) {
      if (data === current) fail(error);
    } finally {
      current.loading = false;
      if (data === current) show();
    }
  }
  async function loadScan(id, {clear = true} = {}) {
    const current = data, request = ++current.scanRequest;
    const owns = () => data === current && request === current.scanRequest;
    const previous = current.selected;
    current.selected = id;
    if (clear) {
      current.scan = null;
      current.results = null;
      current.searchError = null;
      current.profile = null;
      current.evidence = null;
      current.similar = null;
      current.pinned = [];
      current.dosePanel = null;
      ++current.doseRequest;
      current.validations = null;
      current.validationCoordinate = null;
      current.validation = validationDefaults();
      ++current.validationRequest;
      current.role = roleDefaults();
      current.filters = {...defaults};
      current.visibleFilters = {...defaults};
      current.mapLeft = current.mapTop = 0;
      current.mapCell = null;
      current.resultsPage = 0;
      current.resultsMode = 'ranked';
      ++current.searchRequest;
      ++current.profileRequest;
      ++current.similarRequest;
      current.searchPending = current.profilePending = false;
    }
    show();
    try {
      const scan = await read(route(id), owns);
      if (!owns() || !scan) return;
      current.scan = scan;
      const pendingPick = current.pendingPick;
      if (pendingPick && list(scan.completed).length) {
        current.pendingPick = null;
        await loadProfile(pendingPick, false);
      }
      if (list(scan.completed).length) await search({focusResults: false});
    } catch (error) {
      if (!owns()) return;
      current.selected = current.scan?.id || previous;
      fail(error);
    } finally {
      if (owns()) show();
    }
  }
  async function search({focusResults = false, start = 0, applyFilters = true} = {}) {
    if (!data.scan) return;
    const current = data, request = ++current.searchRequest, scan = current.scan.id;
    const owns = () => data === current && request === current.searchRequest && scan === data.scan?.id;
    if (current.resultsMode === 'roles') current.resultsMode = 'ranked';
    const browsing = current.resultsMode === 'browse';
    current.error = '';
    current.searchError = null;
    current.searchPending = true;
    const applied = {...(applyFilters ? current.filters : current.visibleFilters)};
    const params = {...applied};
    if (browsing) {
      delete params.direction;
      Object.assign(params, {start, limit: pageSize});
    } else params.limit = 24;
    show();
    try {
      const result = await read(route(scan, browsing ? '/browse' : '/search') + queryParams(params), owns);
      if (!owns() || !result) return;
      current.results = result;
      current.visibleFilters = applied;
      current.resultsPage = 0;
      show();
      if (focusResults) {
        const first = document.querySelector('[data-atlas="result"]');
        if (first) {
          first.focus({preventScroll: true});
          if (first.getBoundingClientRect().top > window.innerHeight * 0.65) first.scrollIntoView({block: 'start'});
        } else focus('atlas-hits-title');
      }
    } catch (error) {
      if (owns()) current.searchError = error;
    } finally {
      if (owns()) {
        current.searchPending = false;
        show();
        if (current.searchError) focus('atlas-search-error');
      }
    }
  }
  async function findSimilar() {
    const current = data, request = ++current.similarRequest, scan = current.scan?.id, query = current.filters.query.trim();
    const owns = () => current === data && request === current.similarRequest && scan === data.scan?.id;
    if (!scan || !query) return;
    current.similar = {loading: true};
    show();
    try {
      const value = await read(route(scan, '/similar') + queryParams({query}), owns);
      if (owns() && value) current.similar = value;
    } catch (error) {
      if (owns()) current.similar = {error: error.message};
    } finally {
      if (owns()) {
        show();
        focus('atlas-similar-title');
      }
    }
  }
  async function loadProfile(item, focusDetails = true) {
    const current = data, request = ++current.profileRequest, scan = current.scan?.id;
    const owns = () => data === current && request === current.profileRequest && scan === data.scan?.id;
    current.address = {tensor: item.tensor, indices: list(item.indices).join(', ')};
    if (!scan) {
      current.pendingPick = item;
      show();
      return;
    }
    current.profilePending = true;
    current.error = '';
    const params = {tensor: item.tensor, indices: list(item.indices).join(',')};
    if (Number.isInteger(item.example_index)) params.example_index = item.example_index;
    show();
    try {
      const result = await read(route(scan, '/profile') + queryParams(params), owns);
      if (owns() && result) {
        current.profile = result;
        current.evidence = {loading: true};
        const evidenceParams = queryParams({tensor: result.tensor, indices: result.indices.join(',')});
        void read(route(scan, '/evidence') + evidenceParams, owns).then(evidence => {
          if (owns()) current.evidence = evidence;
        }, error => {
          if (owns()) current.evidence = {error: error.message};
        }).finally(() => { if (owns()) show(); });
        if (coordinate(result) !== current.dosePanel?.address) current.dosePanel = null;
      }
    } catch (error) {
      if (owns()) fail(error);
    } finally {
      if (owns()) {
        current.profilePending = false;
        show();
        if (focusDetails && current.profile) focus('atlas-detail-heading');
      }
    }
  }
  function queuePoll(id, delay = 1200) {
    clearTimeout(timer);
    timer = setTimeout(() => poll(id), delay);
  }
  function acceptJob(job) {
    const current = data;
    if (data.pollFailures) data.error = '';
    data.job = job;
    data.pollFailures = 0;
    if (live(job)) queuePoll(job.id);
    else {
      clearTimeout(timer);
      if (job.kind === 'atlas') {
        if (job.status !== 'failed') data.composing = false;
        void loadLibrary({refresh: true, preferred: job.result?.id});
      } else if (job.status === 'succeeded' && job.result) {
        const onSameScan = !current.jobScan || current.jobScan === current.scan?.id;
        if (job.kind === 'atlas_roles' && current.scan && onSameScan) {
          current.resultsMode = 'roles';
          current.results = job.result;
          current.resultsPage = 0;
          show();
          focus('atlas-hits-title');
        } else if (job.kind === 'atlas_dose' && current.scan && onSameScan) {
          const report = job.result;
          const pick = list(report.weights).find(w => current.profile && coordinate(w) === coordinate(current.profile));
          const openFilter = openDisclosure('atlas-validation-search');
          if (current.openFirstVerification && report.id && !pick) {
            void openValidation(report.id, list(report.weights)[0]);
          } else if (pick) {
            current.dosePanel = {address: coordinate(pick), report, example: current.profile.example_index,
              previous: current.dosePanel?.address === coordinate(pick) ? current.dosePanel.report : null};
            show();
            focus('atlas-dose-heading');
          } else {
            show();
            if (openFilter) focus('atlas-validation-heading');
          }
          if (report.id && !pick && !current.openFirstVerification) void loadValidations();
        }
      }
      if (!current.inventory) void loadLibrary({refresh: true});
    }
    show();
  }
  async function poll(id) {
    const current = data;
    try {
      const job = await api('/jobs/' + encodeURIComponent(id));
      if (data === current && current.job?.id === id) acceptJob(job);
    } catch (error) {
      if (data !== current || current.job?.id !== id) return;
      current.pollFailures++;
      if (error.status === 404) {
        current.job = null;
        void loadLibrary({refresh: true});
        return;
      }
      fail(error);
      if (current.pollFailures < 3) queuePoll(id, 2400);
    }
  }
  async function submitScan(scan) {
    if (data.pending || live(data.job) || budget(scan).blocked) return;
    const current = data;
    try {
      const {method, precision, storage_dtype, probes} = current.draft;
      const payload = scan ? {scan_id: scan.id} : {
        name: current.draft.name.trim(),
        examples: current.draft.examples.map(x => ({prompt: x.prompt, target: x.target, group: x.group.trim()})),
        method, precision, storage_dtype,
        ...(method === 'curvature' ? {probes: checkedNumber(probes, "Hessian probes", 32, 1, true)} : {})
      };
      if (!scan && (!payload.name || payload.examples.some(x => !x.target.length || !x.group))) {
        throw atlasError("Give the scan a name and fill in every target continuation and behavior.");
      }
      current.error = '';
      current.pending = true;
      show();
      if (!await finishReads(current)) return;
      const job = await api('/jobs', {
        kind: 'atlas', session_id: state.server.session_id, revision: state.server.model.revision, payload
      });
      if (data !== current) return;
      current.composing = false;
      acceptJob(job);
    } catch (error) {
      if (data === current) fail(error);
    } finally {
      current.pending = false;
      if (data === current) show();
    }
  }
  function preset(index) {
    const value = data.inventory?.presets?.[index];
    if (!value) return;
    // Keep continuation spacing and preserve a name the user has entered.
    const previous = data.inventory?.presets?.[data.draft.preset]?.name;
    const name = data.draft.name && data.draft.name !== previous ? data.draft.name : value.name;
    data.draft = {...data.draft, name, preset: String(index), examples: value.examples.map(x => ({
      prompt: x.prompt, target: x.target, group: x.group
    }))};
    show();
  }
  function openDisclosure(key) {
    const disclosure = document.querySelector(`.atlas details[data-disclosure="${key}"]`);
    if (!disclosure) return false;
    disclosure.open = true;
    return true;
  }
  async function submitJob(kind, payload, {openFirstVerification = false} = {}) {
    if (!data.scan || busy()) return;
    const current = data;
    current.error = '';
    current.pending = true;
    current.jobScan = current.scan.id;
    current.openFirstVerification = openFirstVerification;
    show();
    try {
      if (!await finishReads(current)) return;
      const job = await api('/jobs', {
        kind, session_id: state.server.session_id, revision: state.server.model.revision,
        payload: {scan_id: current.scan.id, ...payload}
      });
      if (data === current) acceptJob(job);
    } catch (error) {
      if (data === current) fail(error);
    } finally {
      current.pending = false;
      if (data === current) show();
    }
  }
  function roleSearch() {
    const {filters, role, scan} = data;
    if (!scan) return;
    const group = filters.group;
    if (group && group === role.preserve) throw atlasError("Choose a different behavior to preserve.");
    const payload = {
      query: filters.query.trim(), targets: group ? [group] : [], layer: filters.layer,
      preserve: role.preserve ? {[role.preserve]: checkedNumber(role.threshold, "Preservation ceiling", 100000)} : {},
      min_effect: checkedNumber(role.minimum, "Minimum effect", 100000),
      min_stability: checkedNumber(role.stability, "Direction agreement", 100) / 100,
      min_examples: checkedNumber(role.examples, "Minimum examples", scan.completed.length, 1, true), limit: 24
    };
    if (filters.direction !== 'any') payload.direction = filters.direction;
    return submitJob('atlas_roles', payload);
  }
  function roleVerification() {
    const {results, scan} = data;
    if (data.resultsMode !== 'roles' || !results?.hits?.length || !scan) return null;
    const groups = new Set([...list(results.targets), ...Object.keys(results.preserve || {})]);
    const example_indices = scan.completed.filter(i => groups.has(exampleLabel(scan, i)));
    if (!example_indices.length) return null;
    const limit = Math.min(8, Math.floor(256 / example_indices.length));
    const coordinates = results.hits.slice(0, limit).map(({tensor,indices}) => ({tensor,indices}));
    if (!coordinates.length) return null;
    return {coordinates, example_indices, fractions: [1], precision: 'scan'};
  }
  // Prompts used for ranking cannot establish that a weight behaves
  // consistently outside that selection. Keep them out of the test rows.
  function holdoutDraft(scan, results) {
    const targets = list(results.targets), controls = Object.keys(results.preserve || {});
    const normalize = text => text.normalize('NFKC').trim().replace(/\s+/g, ' ');
    const seen = new Set(scan.examples.map(e => normalize(e.prompt)));
    const candidates = list(data.inventory?.presets).flatMap(p => list(p.examples));
    if (data.inventory?.demo) {
      candidates.push({group:'Arithmetic',prompt:'2 + 2 =',target:' 4'},
        {group:'Arithmetic',prompt:'1 + 2 =',target:' 3'},
        {group:'Greeting',prompt:'hello w',target:'orld'});
    }
    const buckets = [];
    for (const group of targets) {
      const original = scan.completed.map(i => scan.examples[i]).filter(e => e.group === group);
      buckets.push(original.map(e => ({...e, split:'discover'})));
    }
    for (const group of [...targets, ...controls]) {
      const split = targets.includes(group) ? 'holdout' : 'control';
      const rows = [];
      for (const e of candidates) {
        const prompt = normalize(e.prompt);
        if (e.group !== group || !prompt || seen.has(prompt)) continue;
        seen.add(prompt);
        rows.push({...e, split});
      }
      buckets.push(rows.length ? rows : [{group, prompt:'', target:'', split}]);
    }
    // Reserve a slot per group and split before adding repeated prompts.
    if (buckets.length > 64) throw atlasError("Select fewer behaviors for the 64-example Influence map.");
    const draft = [];
    for (let i = 0; i < 4; i++) {
      for (const rows of buckets) if (rows[i] && draft.length < 64) draft.push(rows[i]);
    }
    return draft;
  }
  function measuredQuery(text) {
    const related = /estimat|predict|scan score|\ucd94\uc815|\uc608\uce21/i.test(text) && /measur|observ|actual|\uc2e4\uce21|\uce21\uc815/i.test(text);
    if (/oppos|disagre|diverg|\ubc18\ub300|\ubd88\uc77c\uce58/i.test(text) && related) return {filter: 'reverse'};
    if (/abrupt|sudden|sharp|jump|\uae09\uaca9|\uc784\uacc4/i.test(text) && /weight|reduc|attenuat|ablation|\uac00\uc911\uce58|\uac10\uc18c|\uc904\uc774|\uc81c\uac70/i.test(text)) {
      const fraction = Number(/(\d+(?:\.\d+)?)\s*%/.exec(text)?.[1] || 0);
      return {filter: 'jump', fraction: String(Math.min(100, fraction))};
    }
    if (/direction (?:flip|chang|revers)|sign (?:flip|chang|revers)|\ubc29\ud5a5.{0,7}(?:\ubc18\uc804|\ubc14\ub00c|\ub4a4\uc9d1)|\ubd80\ud638.{0,7}(?:\ubc18\uc804|\ubc14\ub00c|\ub4a4\uc9d1)/i.test(text))
      return {filter: 'flip'};
    if (/joint effect|pair interaction|\uc0c1\ud638\uc791\uc6a9|\ud568\uaed8.{0,6}\uc81c\uac70/i.test(text)) return {filter: 'interaction'};
    if (/measur|actual|\uc2e4\uce21|\uce21\uc815/i.test(text) && /remov|zeroing|ablation|\uc81c\uac70|\uc5c6\uc560/i.test(text)) {
      if (/rais|improv|increas|\uc62c\ub77c|\ub192\uc544|\ud5a5\uc0c1/i.test(text)) return {filter: 'positive'};
      if (/lower|worsen|decreas|\ub0b4\ub824|\ub0ae\uc544|\ub5a8\uc5b4|\uac10\uc18c/i.test(text)) return {filter: 'negative'};
    }
    return null;
  }
  function isRoleQuery(text) {
    return /\b(?:while\s+(?:preserv|leav|keep)|without\s+(?:affect|chang)|(?:little|minimal|no)\s+(?:effect|impact)\s+on)|(?:\uc8fc\uba74\uc11c|\uc788\uc73c\uba74\uc11c|\uace0\ub3c4|\uc788\uace0).*(?:\uc601\ud5a5.*(?:\uc801|\uc791|\uc5c6)|\uc720\uc9c0)/i.test(text) ||
      /remov|ablat|zero(?:ing|ed)|\uc81c\uac70\ud558|\uc5c6\uc560|0\uc73c\ub85c\s*\ub9cc\ub4e4/i.test(text) && /rais|improv|increas|lower|worsen|decreas|\uc62c\ub77c|\ub192\uc544|\ud5a5\uc0c1|\ub0b4\ub824|\ub0ae\uc544|\ub5a8\uc5b4|\uac10\uc18c/i.test(text);
  }
  function submitSearch() {
    if (busy()) return;
    const text = data.filters.query.trim();
    const evidence = measuredQuery(text);
    if (evidence) {
      data.validation = {...validationDefaults(), ...evidence, group: data.filters.group};
      return loadValidations(null, true);
    }
    if (isRoleQuery(text)) {
      openDisclosure('atlas-role-search');
      return roleSearch();
    }
    return search({focusResults: true});
  }
  function doseExamples(mode, fallback) {
    const {scan, filters, profile} = data;
    const completed = scan.completed;
    const chosen = !fallback && data.dose.example !== '' ? Number(data.dose.example) : profile?.example_index;
    const first = completed.includes(chosen) ? chosen : completed[0];
    if (mode === 'all') return [...completed];
    if (mode === 'group') return completed.filter(i => exampleLabel(scan, i) === exampleLabel(scan, first));
    if (mode === 'filtered') {
      if (!filters.group) throw atlasError("Choose a behavior in Find weights before sampling that behavior.");
      const selected = completed.filter(i => exampleLabel(scan, i) === filters.group);
      if (!selected.length) throw atlasError("This behavior has no completed examples yet.");
      return selected;
    }
    return [fallback ? completed[0] : first];
  }
  function measureDoses(pair = false) {
    const active = data.profile;
    if (!active) return;
    const coords = pair ? data.pinned : [active];
    const coordinates = coords.map(({tensor, indices}) => ({tensor, indices}));
    const fractions = checkedFractions(data.dose.fractions);
    const example_indices = doseExamples(data.dose.examples);
    const combinations = pair ? coordinates.length * (coordinates.length - 1) / 2 : 0;
    if (coordinates.length * example_indices.length > 256 ||
        (1 + coordinates.length * fractions.length + combinations) * example_indices.length > 2048) {
      throw atlasError("This measurement is too large. Choose fewer examples or weight reductions.");
    }
    return submitJob('atlas_dose', {coordinates, example_indices, fractions, pairs: pair, precision: data.dose.precision,
      epsilon: checkedNumber(data.dose.epsilon, "Neutral score threshold", 100000)});
  }
  function validateSample() {
    const sample = data.sample;
    const sample_size = checkedNumber(sample.size, "Sample size", 128, 1, true);
    const seed = checkedNumber(sample.seed, "Random seed", Number.MAX_SAFE_INTEGER, 0, true);
    const example_indices = doseExamples(sample.examples, true);
    if (sample_size * example_indices.length > 256) throw atlasError("Choose a smaller sample or fewer examples.");
    return submitJob('atlas_dose', {sample_size, seed, example_indices, fractions: [.1, .5, 1], precision: sample.precision});
  }
  async function loadValidations(coordinateFilter = null, focusResults = false) {
    if (!data.scan || live(data.job)) return;
    const current = data, scanId = current.scan.id, request = ++current.validationRequest;
    const owns = () => current === data && current.scan?.id === scanId && current.validationRequest === request;
    try {
      const filter = current.validation;
      current.validations = {loading: true};
      current.validationCoordinate = coordinateFilter;
      openDisclosure('atlas-validation-search');
      show();
      const params = {
        filter: filter.filter, group: filter.group,
        min_fraction: filter.filter === 'jump' ? checkedNumber(filter.fraction, "Minimum reduction", 100) / 100 : 0,
        min_delta: checkedNumber(filter.delta, "Minimum score change", 100000),
        limit: 32
      };
      if (coordinateFilter) Object.assign(params, {
        tensor: coordinateFilter.tensor, indices: list(coordinateFilter.indices).join(',')
      });
      const result = await read(route(scanId, '/validations') + queryParams(params), owns);
      if (owns() && result) current.validations = result;
    } catch (error) {
      if (owns()) current.validations = {error};
    } finally {
      if (owns()) {
        show();
        if (focusResults) focus('atlas-validation-heading');
      }
    }
  }
  async function openValidation(id, aim = null) {
    if (!id || !data.scan || busy()) return;
    const current = data, scanId = current.scan.id, request = ++current.doseRequest;
    const owns = () => current === data && current.scan?.id === scanId && current.doseRequest === request;
    if (aim) await loadProfile(aim, false);
    if (!owns()) return;
    const previous = current.dosePanel?.report;
    if (current.profile) current.dosePanel = {address: coordinate(current.profile), loading: true};
    show();
    try {
      const report = await read(route(scanId, '/validations/' + encodeURIComponent(id)), owns);
      if (!report || !owns()) return;
      const weights = list(report.weights);
      const weight = weights.find(w => current.profile && coordinate(w) === coordinate(current.profile)) || weights[0];
      if (!weight) throw atlasError("This saved run has no measured weights.");
      if (!current.profile || coordinate(weight) !== coordinate(current.profile)) {
        await loadProfile(weight, false);
        if (!owns()) return;
      }
      const example = aim?.example_index ?? current.profile?.example_index;
      const curve = list(weight.curves).find(row => row.example_index === example);
      const fraction = aim?.point_fraction;
      const point = list(curve?.points).findIndex(row => row.fraction === fraction);
      current.dosePanel = {address: coordinate(weight), report, previous, example,
        point: point >= 0 ? point + 1 : undefined};
      show();
      focus('atlas-dose-heading');
    } catch (error) {
      if (!owns()) return;
      if (current.profile) {
        current.dosePanel = {address: coordinate(current.profile), error: error.message};
        show();
        focus('atlas-dose-heading');
      } else fail(error);
    }
  }
  async function click(control) {
    ensure();
    const current = data, key = control.dataset.atlas, index = Number(control.dataset.index);
    const active = current.profile;
    const scan = current.scan;
    current.error = '';
    try {
      if (exact && key === 'mode-exact') return openExact();
      if (exact && key === 'search-exact') return openExact([], 'search');
      if (key === 'dismiss-search') {
        current.searchError = null;
        show();
        return focus('atlas-query');
      }
      if (key === 'mode-estimates') {
        setMode('estimates');
        show();
        return focus('atlas-estimate-mode');
      }
      if (exact && key === 'exact-coordinate' && active) return openExact([active]);
      if (exact && key === 'exact-pinned' && current.pinned.length) return openExact(current.pinned);
      if (exact && key === 'exact-results' && current.results?.hits?.length) return openExact(current.results.hits.slice(0, 24));
      if (key === 'refresh') return void loadLibrary({refresh: true});
      if (key === 'new-scan') {
        current.composing = true;
        show();
        focus('atlas-plan-title');
        return;
      }
      if (key === 'hide-plan') {
        current.composing = false;
        show();
        return focus('atlas-new-scan');
      }
      if (key === 'starter-preset') {
        preset(0);
        return focus('atlas-scan-name');
      }
      if (key === 'scan-settings') return focus('atlas-plan-settings');
      if (key === 'review-scan') return focus(budget().blocked ? 'atlas-plan-title' : 'atlas-start');
      if (key === 'add-example' && current.draft.examples.length < maxExamples) {
        current.draft.examples.push({...blank(), group: current.draft.examples.at(-1)?.group || ''});
        show();
        focus('atlas-example-' + (current.draft.examples.length - 1) + '-prompt');
        return;
      }
      if (key === 'remove-example' && current.draft.examples.length > 1) {
        current.draft.examples.splice(index, 1);
        show();
        focus('atlas-example-' + Math.min(index, current.draft.examples.length - 1) + '-prompt');
        return;
      }
      if (key === 'cancel' && live(current.job)) {
        const id = current.job.id;
        const job = await api('/jobs/' + encodeURIComponent(id) + '/cancel', {});
        if (data === current && current.job?.id === id) acceptJob(job);
        return;
      }
      if (key === 'reconnect' && current.job) return poll(current.job.id);
      if (key === 'clear-job') current.job = null;
      if (key === 'resume' && scan) return submitScan(scan);
      if (key === 'filter-map') {
        current.mapCell = [control.dataset.layer, control.dataset.group];
        current.filters = {...defaults, layer: control.dataset.layer, group: control.dataset.group};
        return search({focusResults: true});
      }
      if (key === 'clear-filters') {
        current.filters = {...defaults};
        current.similar = null;
        ++current.similarRequest;
        return search();
      }
      if (key === 'similar') return findSimilar();
      if (key === 'role-search') return roleSearch();
      if (key === 'new-prompts') {
        const selection = roleVerification();
        if (selection) {
          const draft = holdoutDraft(current.scan, current.results);
          return await handoff(() => verify(selection.coordinates, draft));
        }
      }
      if (key === 'verify-top') {
        const payload = roleVerification();
        if (payload) return submitJob('atlas_dose', payload, {openFirstVerification: true});
      }
      if (key === 'dose') return measureDoses();
      if (key === 'dose-saved' && active) {
        current.validation = validationDefaults();
        return loadValidations(active, true);
      }
      if (key === 'jump-validation') {
        openDisclosure('atlas-validation-search');
        focus('atlas-validation-filter');
        return;
      }
      if (key === 'dose-pair') return measureDoses(true);
      if (key === 'validation-hit' && current.validations?.hits[index]) {
        const item = current.validations.hits[index];
        return openValidation(item.id, {...item,
          point_fraction: current.validation.filter === 'jump' ? item.jump_fraction : undefined});
      }
      if (key === 'validation-run' && current.validations?.runs[index]) return openValidation(current.validations.runs[index].id);
      if (key === 'similar-pick' && scan?.examples[index]) {
        current.filters = {...defaults, group: scan.examples[index].group};
        return search({focusResults: true});
      }
      if (key === 'result-mode') {
        current.resultsMode = current.resultsMode === 'ranked' ? 'browse' : 'ranked';
        current.results = null;
        return search({focusResults: true, applyFilters: false});
      }
      if (key === 'prev-page' || key === 'next-page') {
        if (current.resultsMode === 'browse') {
          const start = Math.max(0, current.results.start + (key === 'prev-page' ? -pageSize : pageSize));
          return search({start, focusResults: true, applyFilters: false});
        }
        current.resultsPage += key === 'prev-page' ? -1 : 1;
        show();
        document.querySelector('.atlas-response [data-atlas="result"]')?.focus();
        return;
      }
      if (key === 'result' && current.results?.hits[index]) return loadProfile(current.results.hits[index]);
      if (key === 'neighbor' && active?.neighbors?.[index]) return loadProfile({
        ...active.neighbors[index], example_index: active.example_index
      });
      if (key === 'pin' && active) {
        const match = current.pinned.findIndex(item => coordinate(item) === coordinate(active));
        if (match >= 0) current.pinned.splice(match, 1);
        else if (current.pinned.length < 2) current.pinned.push({tensor: active.tensor, indices: [...active.indices]});
      }
      if (key === 'unpin') current.pinned.splice(index, 1);
      if (key === 'verify' && scan && current.pinned.length) {
        return await handoff(() => verify([...current.pinned], caseList(scan)));
      }
      if (key === 'evidence' && openEvidence && current.evidence?.hits[index]) {
        return await handoff(() => openEvidence(current.evidence.hits[index]));
      }
      if (key === 'studio' && active) return await handoff(() => openStudio(active, data.scan.examples));
      if (key === 'open-weight' && active) return await handoff(() => openWeight(active));
      if (['patch', 'sae'].includes(key) && active && openTool) {
        return await handoff(() => openTool(key, [{tensor: active.tensor, indices: active.indices,
          example_index: active.example_index, description: active.description}], caseList(scan)));
      }
      show();
    } catch (error) {
      if (data === current) {
        fail(error);
        if (state.tab !== 'atlas') toast(displayError(error), true);
      }
    }
  }
  function pick(item) {
    ensure();
    const tensor = item?.tensor || state.tensor, indices = item?.indices || state.selection?.indices;
    if (!tensor || !Array.isArray(indices)) return;
    setMode('estimates');
    data.composing = false;
    data.address = {tensor, indices: indices.join(', ')};
    if (data.scan && list(data.scan.completed).length) return loadProfile({tensor, indices});
    data.pendingPick = {tensor, indices};
  }
  function bind() {
    detachChart();
    if (state.tab !== 'atlas') return;
    ensure();
    if (exact && mode === 'exact') {
      exact.bind();
      return;
    }
    const view = document.querySelector('.atlas');
    if (!view) return;
    if (data.dosePanel?.report) {
      resizeChart = analysis.attachChart(view, data.dosePanel, data.dosePanel.report);
      if (resizeChart) {
        window.addEventListener('resize', resizeChart, {passive: true});
        window.addEventListener('nwl-theme-change', resizeChart);
      }
    }
    const addressDisclosure = document.getElementById('atlas-lookup')?.parentElement;
    if (data.address.tensor && addressDisclosure && !addressDisclosure.open &&
        !Object.hasOwn(state.disclosures || {}, 'atlas-coordinate')) addressDisclosure.open = true;
    const map = view.querySelector('.atlas-map');
    if (map) {
      map.scrollTop = data.mapTop;
      map.scrollLeft = data.mapLeft;
      map.addEventListener('scroll', () => {
        if (!map.isConnected) return;
        data.mapTop = map.scrollTop;
        data.mapLeft = map.scrollLeft;
      }, {passive: true});
      map.addEventListener('keydown', event => {
        const cell = event.target.closest('.atlas-map-cell');
        const movement = {ArrowDown: [1, 0], ArrowUp: [-1, 0], ArrowRight: [0, 1], ArrowLeft: [0, -1]}[event.key];
        if (!cell || !movement || event.altKey || event.ctrlKey || event.metaKey) return;
        event.preventDefault();
        const rowLimit = map.querySelectorAll('tbody tr').length;
        const colLimit = map.querySelectorAll('thead th').length - 1;
        let row = Number(cell.dataset.row) + movement[0], col = Number(cell.dataset.col) + movement[1];
        while (row >= 0 && row < rowLimit && col >= 0 && col < colLimit) {
          const next = map.querySelector(`.atlas-map-cell[data-row="${row}"][data-col="${col}"]`);
          if (!next) {
            row += movement[0];
            col += movement[1];
            continue;
          }
          data.mapCell = [next.dataset.layer, next.dataset.group];
          cell.tabIndex = -1;
          next.tabIndex = 0;
          next.focus();
          break;
        }
      });
    }
    if (!data.inventory && !data.loading && !data.error && !live(data.job)) void loadLibrary();
  }

  document.addEventListener('click', event => {
    const control = event.target.closest?.('.atlas [data-atlas]');
    if (control && !control.disabled) {
      event.preventDefault();
      void click(control);
    }
  });
  document.addEventListener('change', event => {
    const element = event.target;
    if (!element.closest?.('.atlas')) return;
    if (element.id === 'atlas-preset' && element.value !== '') preset(Number(element.value));
    if (element.id === 'atlas-import-examples') void importExamples(element.files[0]);
    if (element.id === 'atlas-scan' && element.value) {
      data.composing = false;
      void loadScan(element.value);
    }
    if (element.dataset.filter) data.filters[element.dataset.filter] = element.value;
    if (element.id === 'atlas-group' && element.value && element.value === data.role.preserve) {
      data.role.preserve = '';
      show();
    }
    if (element.dataset.draft) {
      data.draft[element.dataset.draft] = element.value;
      if (element.id === 'atlas-method' && element.value === 'curvature' && data.draft.precision === 'current') {
        data.draft.precision = 'reference';
      }
      if (element.id !== 'atlas-probes') show();
    }
    for (const key of ['role','sample','dose','validation']) {
      if (element.dataset[key]) data[key][element.dataset[key]] = element.value;
    }
    if (element.id === 'atlas-validation-filter' || element.id === 'atlas-dose-examples') show();
    if (element.id === 'atlas-dose-example' && data.dosePanel) {
      data.dosePanel.example = Number(element.value); data.dosePanel.point = null; show();
    }
    if (element.id === 'atlas-dose-point' && data.dosePanel) {
      data.dosePanel.point = Number(element.value); show();
    }
    if (element.id === 'atlas-dose-weight' && data.dosePanel) {
      const report = data.dosePanel.report, weight = list(report.weights)[Number(element.value)];
      if (weight) void openValidation(report.id, weight);
    }
  });
  document.addEventListener('input', event => {
    const element = event.target;
    if (!element.closest?.('.atlas')) return;
    if (element.id === 'atlas-scan-name') data.draft.name = element.value;
    if (element.dataset.part) data.draft.examples[Number(element.dataset.example)][element.dataset.part] = element.value;
    if (element.dataset.filter) data.filters[element.dataset.filter] = element.value;
    for (const key of ['role','sample','dose','validation']) {
      if (element.dataset[key]) data[key][element.dataset[key]] = element.value;
    }
    if (element.id === 'atlas-probes') data.draft.probes = element.value;
    if (element.id === 'atlas-query') {
      const button = document.getElementById('atlas-similar');
      if (button) button.disabled = !element.value.trim() || Boolean(data.similar?.loading);
    }
    if (element.id === 'atlas-tensor') data.address.tensor = element.value;
    if (element.id === 'atlas-indices') data.address.indices = element.value;
    if (element.closest('#atlas-plan')) paintBudget();
  });
  document.addEventListener('submit', event => {
    const id = event.target.id;
    if (!['atlas-plan', 'atlas-search', 'atlas-lookup', 'atlas-browse-offset', 'atlas-sample', 'atlas-validation-search'].includes(id)) return;
    event.preventDefault();
    if (id === 'atlas-plan') void submitScan();
    if (id === 'atlas-search') {
      try { void submitSearch(); }
      catch (error) { fail(error); }
    }
    if (id === 'atlas-validation-search') void loadValidations();
    if (id === 'atlas-sample') {
      try { void validateSample(); }
      catch (error) { fail(error); }
    }
    if (id === 'atlas-browse-offset') {
      const start = Number(document.getElementById('atlas-offset').value);
      if (!Number.isSafeInteger(start) || start < 0 || start >= data.results.total) {
        fail(atlasError("Enter a zero-based offset inside these results."));
      } else void search({start, focusResults: true, applyFilters: false});
    }
    if (id === 'atlas-lookup') {
      try {
        const item = checkedAddress(document.getElementById('atlas-tensor').value, document.getElementById('atlas-indices').value);
        void loadProfile(item);
      } catch (error) { fail(error); }
    }
  });
  window.addEventListener('pagehide', () => clearTimeout(timer));
  return {view, bind, reset, pick, setRoute, resumeExact: () => setMode('exact')};
};
