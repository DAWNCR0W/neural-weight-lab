/* The Atlas reads persisted estimates and hands selected coordinates to measured experiments. */
window.NWLAtlas = function ({state, api, esc, count, bytes, time, render, toast, icon, openWeight, openTool, verify, openEvidence}) {
  const maxExamples = 32;
  const pageSize = 8;
  const blank = () => ({prompt: '', target: '', group: ''});
  const defaults = {query: '', group: '', layer: '', direction: 'any'};
  const live = job => ['queued', 'running'].includes(job?.status);
  const list = value => Array.isArray(value) ? value : [];
  const coordinate = item => item.tensor + '[' + list(item.indices).join(', ') + ']';
  const layerName = layer => layer === 'other' ? 'Other' : 'Layer ' + layer;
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
  const scope = () => state.server?.model && JSON.stringify([state.server.session_id, state.server.model.revision]);
  const route = (id, path = '') => '/atlas/' + encodeURIComponent(id) + path;
  const queryParams = values => '?' + new URLSearchParams(values).toString();
  const scanName = scan => scan.name || 'Untitled scan';
  const remaining = scan => list(scan.examples).length - list(scan.completed).length;
  const exampleLabel = (scan, i) => scan.examples?.[i]?.group || 'Unknown group';
  const readLocked = error => error.status === 409 &&
    error.message === 'An experiment is using the model. Job status and cancellation remain available.';
  let data, timer;
  function reset() {
    clearTimeout(timer);
    data = {
      scope: scope(), inventory: null, selected: '', scan: null,
      draft: {name: '', examples: [blank()], preset: ''}, composing: false, filters: {...defaults}, visibleFilters: {...defaults},
      address: {tensor: '', indices: ''}, results: null, profile: null, evidence: null, similar: null, pinned: [],
      error: '', pending: false, loading: false, searchPending: false, profilePending: false, handoff: false, job: null,
      mapTop: 0, mapLeft: 0, mapCell: null, pollFailures: 0, resultsMode: 'ranked', resultsPage: 0,
      scanRequest: 0, searchRequest: 0, profileRequest: 0, similarRequest: 0
    };
  }
  reset();
  function ensure() {
    if (data.scope !== scope()) reset();
  }
  function show() {
    if (state.tab === 'atlas') render();
  }
  function fail(error) {
    data.error = String(error.message || error);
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
    if (target?.getBoundingClientRect().top > window.innerHeight * 0.8) {
      target.scrollIntoView({block: 'nearest'});
    }
  }
  function caseList(scan) {
    return scan.examples.map(row => ({prompt: row.prompt, target: row.target, group: row.group}));
  }
  function budget(scan) {
    const inventory = data.inventory, required = scan?.bytes_per_example != null
      ? scan.bytes_per_example * remaining(scan) : (inventory?.coordinates || 0) * 2 * data.draft.examples.length;
    const free = inventory?.free_bytes;
    return {required, free, blocked: free != null && required > free};
  }
  function budgetText(values) {
    return `<span class="${values.blocked ? 'negative' : 'muted'}">
      ${bytes(values.required)} estimated score storage${values.free == null ? '' : ' · ' + bytes(values.free) + ' available'}
    </span>`;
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
      <span><strong>${count(complete)} / ${count(scan.examples.length)}</strong> ${scan.examples.length === 1 ? 'example' : 'examples'} scanned</span>
      <span><strong>${count(scan.coordinates)}</strong> eligible weights</span>
      ${scan.excluded ? `<span><strong>${count(scan.excluded)}</strong> excluded</span>` : ''}
    </div>`;
  }
  function renderCoverage(scan) {
    const eligible = list(scan.tensors), skipped = list(scan.skipped);
    return `<details data-disclosure="atlas-coverage">
      <summary>Scan coverage</summary>
      <p class="atlas-copy">${count(eligible.length)} stored tensors span ${count(scan.coordinates)} eligible coordinates.
      ${bytes(scan.bytes_per_example * list(scan.completed).length)} of scores saved for completed examples. Shared parameters use a single coordinate with aliases.</p>
      ${skipped.length ? `<ul class="atlas-run-log">${skipped.map(x => `<li>
        <code>${esc(x.tensor)}</code> <span>${count(x.count)} excluded · ${esc(x.reason.replaceAll('_', ' '))}</span>
      </li>`).join('')}</ul>` : '<p class="caption">All stored coordinates in this scan are eligible.</p>'}
      ${scan.execution ? `<p class="caption">Run on ${esc(scan.execution.device)} with
        ${esc(scan.execution.compute_dtype)} compute and ${esc(scan.execution.execution_precision)} precision.</p>` : ''}
    </details>`;
  }
  function renderStatus() {
    const job = data.job;
    if (!job || job.status === 'succeeded') return '';
    const isRunning = live(job), progress = job.progress;
    const title = {
      queued: 'Scan queued', running: job.cancel_requested ? 'Pausing scan' : 'Scanning weights',
      cancelled: 'Scan paused', failed: 'Scan interrupted'
    }[job.status] || job.status;
    return `<section class="atlas-status" aria-label="Scan progress">
      <div class="atlas-heading">
        <div><strong>${esc(title)}</strong></div>
        <div class="atlas-actions">
          ${isRunning ? button('cancel', 'Pause scan', job.cancel_requested ? 'disabled' : '', 'small') : ''}
          ${data.pollFailures ? button('reconnect', 'Reconnect', '', 'small') : ''}
        </div>
      </div>
      ${isRunning ? `<progress aria-label="Scan progress"
        ${progress?.total_tasks > 0 ? `max="${progress.total_tasks}" value="${progress.completed_tasks}"` : ''}></progress>
        <p class="caption" role="status">${job.cancel_requested ? 'Waiting for the current computation to stop. Finished examples stay saved.' :
          progress?.phase === 'scanning' ? `${count(progress.completed_tasks)} of ${count(progress.total_tasks)} examples processed` :
            job.status === 'queued' ? 'The scan starts after earlier research jobs finish.' : 'Preparing the checkpoint and scan storage.'}</p>` :
        `<p class="caption">${job.status === 'failed' ? esc(job.error || 'The scan did not finish.') :
          'Finished examples stay saved. Choose Resume scan to continue.'}</p>`}
    </section>`;
  }
  function renderLibrary() {
    const scans = list(data.inventory?.scans);
    if (!scans.length) return '';
    return `<div class="atlas-library">
      <label class="atlas-field">Saved scans<select id="atlas-scan" ${data.loading ? 'aria-busy="true"' : ''}>
        <option value="">Choose a scan</option>
        ${scans.map(scan => option(scan.id, scanName(scan) + ' · ' + list(scan.completed).length + '/' +
          list(scan.examples).length + ' examples' + (scan.created_at ? ' · ' + time(scan.created_at) : ''), data.selected)).join('')}
      </select></label>
      ${button('refresh', icon('refresh') + ' Refresh scans', live(data.job) ? 'disabled' : '', 'small ghost')}
    </div>`;
  }
  function renderDraft() {
    return `<section class="panel atlas-section" aria-labelledby="atlas-plan-title">
      <div class="atlas-heading"><div><h2 id="atlas-plan-title" tabindex="-1">New scan</h2>
        <p class="atlas-copy">Give the model prompts and target continuations. Each example adds a separate
        estimate for every eligible weight. Keep leading spaces in target continuations when appropriate.</p>
      </div>${data.scan ? button('hide-plan', 'Back to scan', '', 'small ghost') : ''}</div>
      <form id="atlas-plan" class="atlas-draft">
        <div class="atlas-index">
          <label class="atlas-field">Scan name<input id="atlas-scan-name" name="name" value="${esc(data.draft.name)}" required maxlength="80" placeholder="Language and arithmetic"></label>
          <label class="atlas-field">Example preset<select id="atlas-preset"><option value="">Choose examples</option>
            ${list(data.inventory?.presets).map((p, i) => option(i, p.name, data.draft.preset)).join('')}
          </select></label>
        </div>
        <div class="atlas-actions"><button id="atlas-start" type="submit" class="primary"
          ${data.pending || live(data.job) || budget().blocked ? 'disabled' : ''}>${icon('play')}Start scan</button>
          <span class="caption" id="atlas-budget" role="status">${budgetText(budget())}</span></div>
        <p class="caption">Scans run in the background and save each finished example.</p>
        <div class="atlas-prompt-set">
          ${data.draft.examples.map((example, i) => `<div class="atlas-example">
            ${[
              ['prompt', 'Prompt', 8192],
              ['target', 'Target continuation', 2048],
              ['group', 'Behavior', 80]
            ].map(([field, label, max]) => {
              const attributes = `id="atlas-example-${i}-${field}" data-example="${i}" data-part="${field}"
                aria-label="${label} ${i + 1}" maxlength="${max}" ${field === 'prompt' ? '' : 'required'}`;
              return `<label class="atlas-field">${label}${field === 'group'
                ? `<input ${attributes} value="${esc(example[field])}" placeholder="Addition">`
                : `<textarea ${attributes} rows="1" spellcheck="false">${esc(example[field])}</textarea>`}</label>`;
            }).join('')}
            ${button('remove-example', icon('cross'), `data-index="${i}" aria-label="Remove example ${i + 1}" ${data.draft.examples.length < 2 ? 'disabled' : ''}`, 'ghost')}
          </div>`).join('')}
        </div>
        <div class="atlas-actions">
          ${button('add-example', 'Add example', data.draft.examples.length >= maxExamples ? 'disabled' : '', 'small')}
          <span class="caption">${count(data.draft.examples.length)} of ${maxExamples} examples</span>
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
    const tab = data.mapCell || [String(first.layer), first.group];
    const cell = (layer, group, rowIndex, colIndex) => {
      const entry = entries.get(JSON.stringify([layer, group]));
      if (!entry) return '<td><span class="faint" aria-label="No estimates">—</span></td>';
      const scale = strongest ? Math.round(7 + 45 * Math.sqrt(entry.mean_abs / strongest)) : 0;
      const label = `${layerName(layer)}, ${group}, mean absolute estimated change ${magnitude(entry.mean_abs)}`;
      const selected = data.visibleFilters.layer === layer && data.visibleFilters.group === group;
      return `<td><button type="button" class="atlas-map-cell" style="--atlas-strength:${scale}%"
        data-atlas="filter-map" data-layer="${esc(layer)}" data-group="${esc(group)}" title="${esc(label)}"
        data-row="${rowIndex}" data-col="${colIndex}" tabindex="${tab[0] === layer && tab[1] === group ? 0 : -1}"
        aria-label="${esc(label)}" aria-pressed="${selected}">${magnitude(entry.mean_abs)}</button></td>`;
    };
    return `<section class="atlas-section" aria-labelledby="atlas-map-title">
      <div class="atlas-heading">
        <div><h2 id="atlas-map-title">Layers by behavior</h2>
        <p class="atlas-copy">Select a cell to find the weights with the largest estimated effect in that layer.</p></div>
        <div class="atlas-scale"><span class="atlas-scale-swatch" aria-hidden="true"></span>Mean absolute estimated change</div>
      </div>
      <p id="atlas-map-keys" class="caption">Use the arrow keys to move between cells and Enter to apply a filter.</p>
      <div class="atlas-map" tabindex="0" role="region" aria-label="Layer and behavior matrix" aria-describedby="atlas-map-keys">
        <table aria-labelledby="atlas-map-title"><thead><tr>
          <th scope="col">Layer</th>${groups.map(g => `<th scope="col">${esc(g)}</th>`).join('')}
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
      <h2 id="atlas-search-title" tabindex="-1">Find weights</h2>
      <p class="caption">A positive estimate means removing the weight may raise the target score.</p>
      <form id="atlas-search" class="atlas-filters">
        <label class="atlas-field atlas-search-query">Search<input id="atlas-query" data-filter="query" type="search"
          maxlength="512" placeholder="For example, addition or mlp" value="${esc(filter.query)}"></label>
        ${selectField('group', 'Behavior', [['', 'All behaviors'], ...groups.map(x => [x, x])], filter.group)}
        ${selectField('layer', 'Layer', [['', 'All layers'], ...layers.map(x => [x, layerName(x)])], filter.layer)}
        ${selectField('direction', 'Estimated effect on removal', [['any', 'Either direction'],
          ['positive', 'Raises target score'], ['negative', 'Lowers target score']],
          data.resultsMode === 'browse' ? 'any' : filter.direction, data.resultsMode === 'browse')}
        <div class="atlas-search-actions atlas-actions">
          <button type="submit" class="primary" ${data.searchPending ? 'disabled' : ''}>
            ${icon('search')}${data.resultsMode === 'browse' ? 'Apply filters' : 'Search'}</button>
          ${button('similar', 'Similar examples', 'id="atlas-similar" ' + (!filter.query.trim() || data.similar?.loading ? 'disabled' : ''))}
          ${button('clear-filters', 'Clear filters', '', 'small ghost')}
        </div>
      </form>
      ${renderSimilar(scan)}
      <details data-disclosure="atlas-search-help"><summary>Search examples and score coverage</summary>
        <p class="caption">Try <code>target:Tokyo</code>, <code>layer 3</code>, or an exact address such as <code>head.weight[2, 5]</code>.
          Search matches words and known phrases in English and Korean. Similar examples uses cosine
          similarity between token embeddings from this checkpoint. Search ranks indexed effects, up to
          32 in each direction per tensor and example. Exact lookup reads any stored coordinate.</p>
      </details>
      <details data-disclosure="atlas-coordinate" ${data.address.tensor ? 'open' : ''}>
        <summary>Look up an exact coordinate</summary>
        <form id="atlas-lookup" class="atlas-lookup">
          <label class="atlas-field">Tensor<input id="atlas-tensor" name="tensor" required maxlength="2048" list="atlas-tensors"
            placeholder="model.layers.0.mlp.up_proj.weight" value="${esc(data.address.tensor)}"></label>
          <datalist id="atlas-tensors">${list(scan.tensors).map(x => option(x.tensor, x.tensor, '')).join('')}</datalist>
          <label class="atlas-field">Zero-based indices<input id="atlas-indices" name="indices" maxlength="256"
            placeholder="12, 34" value="${esc(data.address.indices)}"></label>
          <button type="submit" ${data.profilePending ? 'disabled' : ''}>Look up</button>
        </form>
        <p class="caption">Use one comma-separated index per dimension. Leave indices empty for a scalar tensor.</p>
      </details>
    </section>`;
  }
  function renderSimilar(scan) {
    const similar = data.similar;
    if (!similar) return '';
    const matches = list(similar.matches).filter(hit => scan.examples[hit.example_index]);
    return `<div class="atlas-similar" aria-labelledby="atlas-similar-title">
      <h3 id="atlas-similar-title" tabindex="-1">Similar examples</h3>
      <p class="caption" role="status">${similar.loading ? 'Comparing the query with the scanned examples…' : similar.error ?
        esc(similar.error) : !matches.length ? 'No embedding matches are available for this checkpoint and query. Try text search.' :
          'Choose an example to find weights for its behavior. Similarity compares example wording in the local model.'}</p>
      ${matches.length ? `<ul class="atlas-run-log">${matches.map(hit => {
        const example = scan.examples[hit.example_index];
        return `<li>
          <div><strong>${esc(example.group)}</strong>
            <span class="caption"> · cosine ${signed(hit.similarity)}</span><p>${esc(example.prompt)}</p></div>
          ${button('similar-pick', 'Find weights',
            `data-index="${hit.example_index}" aria-label="Find weights for similar example ${hit.example_index + 1}"`, 'small')}
        </li>`;
      }).join('')}</ul>` : ''}
    </div>`;
  }
  function renderHits(scan) {
    const hits = list(data.results?.hits);
    const browsing = data.resultsMode === 'browse';
    const from = browsing ? Number(data.results?.start || 0) : data.resultsPage * pageSize;
    const total = browsing ? Number(data.results?.total || 0) : hits.length;
    const visible = browsing ? hits : hits.slice(from, from + pageSize);
    const loading = data.searchPending ? 'Searching saved scores…' : data.results
      ? (total ? `${count(total)} ${browsing ? 'matching coordinates' : 'ranked results'}` : 'No matching weights. Try a tensor name or a less specific filter.')
      : 'Search the scan or choose a cell in the layer map.';
    return `<section class="atlas-section" aria-labelledby="atlas-hits-title">
      <div><h3 id="atlas-hits-title">${browsing ? 'Browse all weights' : 'Ranked weights'}</h3><p class="caption" role="status">${loading}</p></div>
      <div class="atlas-actions">${button('result-mode', browsing ? 'Return to ranked weights' : 'Browse all weights', '', 'small')}</div>
      ${browsing ? '<p class="caption">Coordinates follow their stored tensor order and include zero estimates. Direction filtering applies to ranked search.</p>' : ''}
      <div class="atlas-results" aria-busy="${data.searchPending}">
        ${visible.map((hit, i) => `<button type="button" class="atlas-result" data-atlas="result" data-index="${(browsing ? 0 : from) + i}"
          aria-pressed="${Boolean(data.profile && coordinate(data.profile) === coordinate(hit))}">
          <code>${esc(coordinate(hit))}</code>
          <span class="atlas-number ${sign(hit.score)}" aria-label="Estimated change ${signed(hit.score)}">${signed(hit.score)}</span>
          <span class="atlas-result-meta"><span>${esc(exampleLabel(scan, hit.example_index))}</span>
            <span>${esc(layerName(hit.layer))}</span></span>
        </button>`).join('')}
      </div>
      ${total > pageSize ? `<div class="atlas-result-pages">
        ${button('prev-page', 'Previous', from === 0 || data.searchPending ? 'disabled' : '', 'small')}
        ${button('next-page', 'Next', from + pageSize >= total || data.searchPending ? 'disabled' : '', 'small')}
        <span class="caption">${count(from + 1)}–${count(Math.min(from + pageSize, total))} of ${count(total)}</span>
      </div>` : ''}
      ${browsing && total ? `<details data-disclosure="atlas-browse-offset"><summary>Jump to a storage offset</summary>
        <form id="atlas-browse-offset" class="atlas-actions">
          <label class="atlas-field">Zero-based offset<input id="atlas-offset" name="offset" type="number"
            min="0" max="${total - 1}" step="1" value="${from}" required></label>
          <button type="submit" ${data.searchPending ? 'disabled' : ''}>Jump</button>
        </form>
      </details>` : ''}
    </section>`;
  }
  function renderExample(example, index, active) {
    return `<details ${active ? 'open' : ''} data-disclosure="atlas-example-${index}">
      <summary>${esc(example.group)} · Example ${index + 1}</summary>
      <p class="caption">Prompt</p><p><code style="white-space:pre-wrap">${esc(example.prompt)}</code></p>
      <p class="caption">Target continuation</p><p><code style="white-space:pre-wrap">${esc(example.target)}</code></p>
    </details>`;
  }
  function renderEvidence() {
    if (!data.evidence) return '';
    const {hits, loading, error, truncated} = data.evidence;
    if (loading) return '<p class="caption">Checking for saved direct measurements…</p>';
    if (error) return `<p class="caption">Saved measurements are unavailable. ${esc(error)}</p>`;
    if (!list(hits).length) return `<p class="caption">${truncated ?
      'No direct measurements found within the saved records searched.' :
      'Direct measurements for this coordinate will appear here after a matching experiment.'}</p>`;
    return `<details class="atlas-saved" data-disclosure="atlas-evidence">
      <summary>Saved direct measurements (${count(hits.length)})</summary>
      <p class="caption">These experiments used matching weights. Each record has its own prompts and tested changes.</p>
      <ul class="atlas-run-log">${hits.map((item, i) => `<li>
        <div><strong>${esc(time(item.created_at))}</strong>
          <p>${esc(item.summary || 'Direct intervention recorded.')}</p>
          ${list(item.groups).length ? `<p class="caption">${esc(item.groups.join(', '))}</p>` : ''}</div>
        ${openEvidence ? button('evidence', 'Open measurement', `data-index="${i}" ${data.handoff ? 'disabled' : ''}`, 'small') : ''}
      </li>`).join('')}</ul>
    </details>`;
  }
  function compareZero(effect) {
    if (effect.unused) return '';
    for (const hit of list(data.evidence?.hits).slice().sort((a,b)=>b.created_at.localeCompare(a.created_at))) {
      const row = list(hit.comparisons).find(item=>item.example_index===effect.example_index);
      if (!row) continue;
      const verdict = row.delta === 0 ? 'No measured change' : effect.score === 0 ? 'Zero estimate' :
        Math.sign(row.delta) === Math.sign(effect.score) ? 'Same direction' : 'Opposite direction';
      return `<div class="atlas-comparison"><span>Estimate ${signed(effect.score)}</span>
        <strong>Measured ${signed(row.delta)}</strong><span>${verdict}</span></div>`;
    }
    return '';
  }
  function renderProfile(scan) {
    const profile = data.profile;
    if (!profile) return `<section id="atlas-detail" class="atlas-section" aria-labelledby="atlas-detail-heading">
      <h3 id="atlas-detail-heading" tabindex="-1">Weight details</h3>
      <p class="caption" role="status">${data.profilePending ? 'Reading estimates for that weight…' :
        'Choose a ranked weight or enter an exact coordinate to see its context and estimates.'}</p>
      ${renderPinned(scan)}</section>`;
    const description = profile.description || {}, effects = list(profile.effects);
    const cap = Math.max(0, ...effects.map(x => Math.abs(x.score || 0)));
    const role = description.role || description.component;
    const circuit = [
      description.layer == null ? '' : layerName(description.layer),
      description.component && description.component !== role ? description.component : role,
      description.head == null ? '' : (description.head_kind === 'key_value' ? 'KV group ' : 'Head ') + description.head,
      list(description.query_heads).length ? 'Query heads ' + description.query_heads.join(', ') : '',
      description.head_channel == null ? '' : 'Head channel ' + description.head_channel,
      description.neuron == null ? '' : 'Neuron ' + description.neuron,
      description.residual_channel == null ? '' : 'Residual channel ' + description.residual_channel,
      description.token_id == null ? '' : 'Token ' + description.token_id +
        (description.token == null ? '' : ' ' + JSON.stringify(description.token))
    ].filter(Boolean);
    const neighbors = list(profile.neighbors);
    const pinned = data.pinned.some(x => coordinate(x) === coordinate(profile));
    return `<section id="atlas-detail" class="atlas-section" aria-labelledby="atlas-detail-heading" ${data.profilePending ? 'aria-busy="true"' : ''}>
      <div><h3 id="atlas-detail-heading" tabindex="-1">Weight details</h3>
        <code class="atlas-address">${esc(coordinate(profile))}</code></div>
      <div class="atlas-evidence">
        <span class="badge accent">Gradient estimate</span>
        ${list(data.evidence?.hits).length ? '<span class="badge neutral">Direct measurements available</span>' : ''}
        ${profile.value == null ? '' : `<span class="badge neutral">Value ${magnitude(profile.value)}</span>`}
        ${role && typeof role === 'string' ? '<span class="badge neutral">Model structure</span>' : ''}
      </div>
      ${role ? `<p class="atlas-role">${esc(role)}</p>` : ''}
      ${circuit.length ? `<div class="atlas-circuit" aria-label="Structural connections">
        ${circuit.map(x => `<span>${esc(x.replaceAll('_', ' '))}</span>`).join('')}
      </div>` : ''}
      ${list(description.notes).map(x => `<p class="caption">${esc(x)}</p>`).join('')}
      ${profile.interpretation ? `<p class="atlas-copy">${esc(profile.interpretation)}</p>` : ''}
      <div>
        <h3>Estimated change if zeroed</h3>
        <p class="caption">The unit is mean log probability per target token.</p>
      </div>
      <ul class="atlas-effects">${effects.map(effect => {
        const width = !cap ? 0 : Math.round(50 * Math.abs(effect.score || 0) / cap);
        const example = scan.examples[effect.example_index];
        return `<li>
          ${example ? renderExample(example, effect.example_index, effect.example_index === profile.example_index) :
            `<span>Example ${effect.example_index + 1}</span>`}
          <span class="atlas-effect-bar" aria-hidden="true"><span class="${sign(effect.score)}" style="--atlas-bar:${width}%"></span></span>
          <span class="atlas-number ${sign(effect.score)}"
            ${effect.unused ? 'title="No gradient path for this example"' : ''}>${effect.unused ? 'Unused' : signed(effect.score)}</span>
          ${compareZero(effect)}
        </li>`;
      }).join('')}</ul>
      ${renderEvidence()}
      ${neighbors.length ? `<details data-disclosure="atlas-neighbors"><summary>Related coordinates (${count(neighbors.length)})</summary>
        <p class="caption">These weights share a structural connection. You can select two to measure their joint effect.</p>
        <div class="atlas-results">${neighbors.map((item, i) => `<button type="button" class="atlas-result" data-atlas="neighbor" data-index="${i}">
          <code>${esc(coordinate(item))}</code><span class="atlas-number ${sign(item.score)}">${signed(item.score)}</span>
          <span class="atlas-result-meta">${esc(String(item.relation || '').replaceAll('_', ' '))}</span>
        </button>`).join('')}</div>
      </details>` : ''}
      <div class="atlas-actions">
        ${button('open-weight', 'Open in Weights', data.handoff ? 'disabled' : '')}
        ${button('pin', pinned ? 'Remove from verification' : 'Add to verification',
          `aria-pressed="${pinned}" ${!pinned && data.pinned.length >= 2 ? 'disabled' : ''}`)}
      </div>
      ${openTool ? `<details data-disclosure="atlas-trace"><summary>Investigate activation paths</summary>
        <p class="caption">Prepare a follow-up experiment at the affected module to study a prompt-dependent signal.</p>
        <div class="atlas-actions">
          ${button('patch', 'Set up activation patching', scan.examples.length < 2 || data.handoff ? 'disabled' : '', 'small')}
          ${button('sae', 'Set up sparse autoencoder', data.handoff ? 'disabled' : '', 'small')}
        </div></details>` : ''}
      ${renderPinned(scan)}
    </section>`;
  }
  function renderPinned(scan) {
    if (!data.pinned.length) return '';
    return `<div class="atlas-verify-tray">
      <strong>${data.pinned.length === 1 ? 'One weight selected' : 'Two weights selected'}</strong>
      <ul class="atlas-run-log">${data.pinned.map((x, i) => `<li>
        <code>${esc(coordinate(x))}</code>${button('unpin', 'Remove', `data-index="${i}" aria-label="Remove ${esc(coordinate(x))} from verification"`, 'small ghost')}
      </li>`).join('')}</ul>
      <div class="atlas-actions">${button('verify', data.pinned.length === 2 ? 'Set up joint measurement' : 'Set up direct measurement',
        data.handoff ? 'disabled' : '', 'primary')}</div>
      <p class="caption">The Influence map measures changes by temporarily modifying the selected weights.
        The measurement uses examples from ${esc(scanName(scan))}.</p>
    </div>`;
  }
  function renderScan(scan) {
    const estimate = budget(scan);
    const unfinished = remaining(scan) > 0;
    return `<div class="panel">
      <section class="atlas-section" aria-label="Scan status">
        <div class="atlas-heading">
          ${scanSummary(scan)}
          ${unfinished ? button('resume', icon('play') + ' Resume scan',
            live(data.job) || data.pending || estimate.blocked ? 'disabled' : '', 'primary') : renderCoverage(scan)}
        </div>
        ${unfinished ? `<p class="caption">${budgetText(estimate)} remaining</p>${renderCoverage(scan)}` : ''}
      </section>
      ${!list(scan.completed).length ? `<section class="atlas-section"><p class="atlas-copy">
        Search and the layer map become available as soon as the first example is saved.</p></section>` :
        `${renderSearch(scan)}${renderMatrix(scan)}<div class="atlas-response">${renderHits(scan)}${renderProfile(scan)}</div>`}
    </div>`;
  }
  function view() {
    ensure();
    const noScans = !list(data.inventory?.scans).length;
    return `<div class="atlas">
      ${data.error ? `<div class="atlas-notice" role="alert"><span>${esc(data.error)}</span>
        ${button('dismiss', 'Dismiss', '', 'small ghost')}</div>` : ''}
      ${renderStatus()}
      <section class="panel atlas-section ${noScans ? 'atlas-empty' : ''}" aria-label="Scan library">
        <div class="atlas-heading atlas-picker">
          ${noScans ? `<div><h2>Explore weights by behavior</h2>
            <p class="atlas-copy">Estimate how each weight affects the answers you choose.
            Select weights on the layer map to measure them directly.</p></div>` : renderLibrary()}
          ${button('new-scan', icon('play') + ' New scan',
            'id="atlas-new-scan" ' + (data.composing || data.loading || live(data.job) ? 'disabled' : ''), 'primary')}
        </div>
        ${!data.inventory && data.loading ? '<p class="caption" role="status">Loading scans…</p>' : ''}
        ${!data.inventory && data.error ? button('refresh', 'Retry loading scans', '', 'small') : ''}
      </section>
      ${data.composing ? renderDraft() : data.scan ? renderScan(data.scan) : ''}
      ${data.scan ? '<p class="caption">Estimates use a first-order approximation for these prompts. Select weights and run a direct experiment to measure the actual effect.</p>' : ''}
    </div>`;
  }

  function checkedAddress(tensorInput, indicesInput) {
    const tensor = tensorInput.trim(), indices = indicesInput.trim();
    if (!tensor) throw new Error('Enter the exact tensor name.');
    if (indices && !/^\d+(\s*,\s*\d+)*$/.test(indices)) throw new Error('Use zero-based indices separated by commas.');
    const values = indices ? indices.split(',').map(Number) : [];
    if (values.some(i => !Number.isSafeInteger(i))) throw new Error('An index is too large.');
    return {tensor, indices: values};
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
      const active = list(jobs).find(job => job.kind === 'atlas' && live(job) &&
        job.session_id === state.server.session_id && job.model_revision === state.server.model.revision);
      if (active) {
        acceptJob(active);
        return;
      }
      const inventory = await read('/atlas', () => data === current);
      if (data !== current || !inventory) return;
      current.inventory = inventory;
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
      current.profile = null;
      current.evidence = null;
      current.similar = null;
      current.pinned = [];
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
    const browsing = current.resultsMode === 'browse';
    current.error = '';
    current.searchPending = true;
    if (applyFilters) current.visibleFilters = {...current.filters};
    const params = {...current.visibleFilters};
    if (browsing) {
      delete params.direction;
      Object.assign(params, {start, limit: pageSize});
    } else params.limit = 24;
    show();
    try {
      const result = await read(route(scan, browsing ? '/browse' : '/search') + queryParams(params), owns);
      if (!owns() || !result) return;
      current.results = result;
      current.resultsPage = 0;
      show();
      if (focusResults) {
        const first = document.querySelector('[data-atlas="result"]');
        if (first) {
          first.focus({preventScroll: true});
          if (first.getBoundingClientRect().top > window.innerHeight * 0.8) first.scrollIntoView({block: 'nearest'});
        }
      }
    } catch (error) {
      if (owns()) fail(error);
    } finally {
      if (owns()) {
        current.searchPending = false;
        show();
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
    if (data.pollFailures) data.error = '';
    data.job = job;
    data.pollFailures = 0;
    if (live(job)) queuePoll(job.id);
    else {
      clearTimeout(timer);
      data.composing = false;
      void loadLibrary({refresh: true, preferred: job.result?.id});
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
      const payload = scan ? {scan_id: scan.id} : {
        name: current.draft.name.trim(),
        examples: current.draft.examples.map(x => ({prompt: x.prompt, target: x.target, group: x.group.trim()}))
      };
      if (!scan && (!payload.name || payload.examples.some(x => !x.target.length || !x.group))) {
        throw new Error('Give the scan a name and fill in every target continuation and behavior.');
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
    data.draft = {name, preset: String(index), examples: value.examples.map(x => ({
      prompt: x.prompt, target: x.target, group: x.group
    }))};
    show();
  }
  async function click(control) {
    ensure();
    const current = data, key = control.dataset.atlas, index = Number(control.dataset.index);
    const active = current.profile;
    const scan = current.scan;
    current.error = '';
    try {
      if (key === 'refresh') return void loadLibrary({refresh: true});
      if (key === 'new-scan') {
        current.composing = true;
        show();
        focus('atlas-plan-title');
        return;
      }
      if (key === 'hide-plan') current.composing = false;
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
      if (key === 'similar-pick' && scan?.examples[index]) {
        current.filters = {...defaults, group: scan.examples[index].group};
        return search({focusResults: true});
      }
      if (key === 'result-mode') {
        current.resultsMode = current.resultsMode === 'browse' ? 'ranked' : 'browse';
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
      if (key === 'open-weight' && active) return await handoff(() => openWeight(active));
      if (['patch', 'sae'].includes(key) && active && openTool) {
        return await handoff(() => openTool(key, [{tensor: active.tensor, indices: active.indices,
          example_index: active.example_index, description: active.description}], caseList(scan)));
      }
      show();
    } catch (error) {
      if (data === current) {
        fail(error);
        if (state.tab !== 'atlas') toast(error.message, true);
      }
    }
  }
  function pick(item) {
    ensure();
    const tensor = item?.tensor || state.tensor, indices = item?.indices || state.selection?.indices;
    if (!tensor || !Array.isArray(indices)) return;
    data.composing = false;
    data.address = {tensor, indices: indices.join(', ')};
    if (data.scan && list(data.scan.completed).length) return loadProfile({tensor, indices});
    data.pendingPick = {tensor, indices};
  }
  function bind() {
    if (state.tab !== 'atlas') return;
    ensure();
    const view = document.querySelector('.atlas');
    if (!view) return;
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
        const row = Number(cell.dataset.row) + movement[0], col = Number(cell.dataset.col) + movement[1];
        const next = map.querySelector(`.atlas-map-cell[data-row="${row}"][data-col="${col}"]`);
        if (next) {
          data.mapCell = [next.dataset.layer, next.dataset.group];
          cell.tabIndex = -1;
          next.tabIndex = 0;
          next.focus();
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
    if (element.id === 'atlas-preset' && element.value !== '') preset(Number(element.value));
    if (element.id === 'atlas-scan' && element.value) {
      data.composing = false;
      void loadScan(element.value);
    }
    if (element.dataset.filter && element.closest('.atlas')) data.filters[element.dataset.filter] = element.value;
  });
  document.addEventListener('input', event => {
    const element = event.target;
    if (!element.closest?.('.atlas')) return;
    if (element.id === 'atlas-scan-name') data.draft.name = element.value;
    if (element.dataset.part) data.draft.examples[Number(element.dataset.example)][element.dataset.part] = element.value;
    if (element.dataset.filter) data.filters[element.dataset.filter] = element.value;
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
    if (!['atlas-plan', 'atlas-search', 'atlas-lookup', 'atlas-browse-offset'].includes(id)) return;
    event.preventDefault();
    if (id === 'atlas-plan') void submitScan();
    if (id === 'atlas-search') void search({focusResults: true});
    if (id === 'atlas-browse-offset') {
      const start = Number(document.getElementById('atlas-offset').value);
      if (!Number.isSafeInteger(start) || start < 0 || start >= data.results.total) {
        fail(new Error('Enter a zero-based offset inside these results.'));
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
  return {view, bind, reset, pick};
};
