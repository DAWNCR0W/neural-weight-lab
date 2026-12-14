/* An exact intervention always zeroes one coordinate at a time. */
window.NWLExact = function ({state, api, esc, count, bytes, render, icon, openWeight, openStudio, focus,
  available, context, readyToSubmit}) {
  const interpolate = (key, values = {}) => key.replace(/\{(\w+)\}/g, (match, name) =>
    Object.hasOwn(values, name) ? String(values[name]) : match);
  const t = window.NWLI18n?.translator('exact') ?? interpolate;
  const issue = window.NWLI18n?.translator('issues') ?? interpolate;
  const h = (key, values) => esc(t(key, values));
  const placeholder = (key, attributes) => `placeholder="${h(key)}" ${attributes}`;
  const choices = items => items.map(([value, label]) => [value, t(label)]);
  const localError = (key, values) => Object.assign(new Error(interpolate(key, values)), {localeKey: key, values});
  const errorText = error => {
    if (error?.localeKey) {
      const values = error.values;
      return t(error.localeKey, values?.field ? {...values, field: t(values.field)} : values);
    }
    const raw = String(error?.message || error);
    if (!window.NWLI18n || window.NWLI18n.locale === 'en') return raw;
    const plain = raw.replace(/^(?:ValueError|RuntimeError|FileNotFoundError|NotImplementedError): /, '');
    const translated = t(plain);
    if (translated !== plain) return translated;
    const shared = issue(plain);
    if (shared !== plain) return shared;
    const tokens = /^Shorten each prompt and target to (\d+) tokens or fewer\.$/.exec(plain);
    if (tokens) return t('Shorten each prompt and target to {n} tokens or fewer.', {n: tokens[1]});
    const missingBehavior = /^No unambiguous behavior named (.+) in this atlas\.$/.exec(plain);
    if (missingBehavior) return t('No unambiguous behavior named {name} in this atlas.', {name: missingBehavior[1]});
    const missingControl = /^No control behavior matches (.+)\. Select its group or add examples\.$/.exec(plain);
    if (missingControl) return t('No control behavior matches {name}. Select its group or add examples.', {name: missingControl[1]});
    return raw;
  };
  const sourceLabels = {
    head: 'Output formula', tail: 'Final-layer formula', full: 'Full forward',
    replay: 'Replay from changed layer', batch: 'Independent batch', zero: 'Unchanged value', pending: 'Pending'
  };
  const sourceLabel = source => sourceLabels[source] ? t(sourceLabels[source]) : source || t('Exact evidence');
  const kinds = ['atlas_exact', 'atlas_exact_search'];
  const maxExamples = 128;
  const sourceOptions = [
    ['preferred', 'Use full checks first', 'Uses the full-model result when a paired check is available.'],
    ['any', 'Original exact results', 'Uses the first saved result for each weight and example.'],
    ['analytic', 'Formulas', 'Searches results calculated using an exact formula.'],
    ['measured', 'Model runs', 'Searches full forwards, layer replays, and independent batches.'],
    ['checked', 'Cross-checked by full forward', 'Requires a paired full-model check on each included example.'],
    ['opposite', 'Opposite signs in full replay', 'Shows paired results that point in opposite directions outside the neutral tolerance.'],
    ['zero', 'Zero change', 'Finds recorded zero changes on the selected examples.']
  ];
  const active = job => ['queued', 'running'].includes(job?.status);
  const array = value => Array.isArray(value) ? value : [];
  const address = ({tensor, indices}) => tensor + '[' + array(indices).join(', ') + ']';
  const choice = (value, label, selected) =>
    '<option value="' + esc(value) + '"' + (String(value) === String(selected) ? ' selected' : '') + '>' + esc(label) + '</option>';
  const idPath = id => '/exact/' + encodeURIComponent(id);
  const layer = key => key === 'other' ? t('Other tensors') : t('Layer {n}', {n: key});
  const blank = () => ({prompt: '', target: '', group: ''});
  const editingExamples = rows => rows.slice(0, maxExamples).map(row => ({
    prompt: row.prompt, target: row.target, group: row.group
  }));
  const runDefaults = () => ({scope: 'pilot', cases: '256', tensor: '', start: '', stop: '', exampleSelection: '',
    worker: '1', workers: '1'});
  const filters = () => ({query: '', target: '', control: '', ceiling: '0.01', source: 'preferred', direction: 'any',
    epsilon: '0', layer: '', tensor: '', minimum: '0', stability: '0', examples: '', minExamples: '1'});
  const checkedState = () => state.server?.session_id + '/' + state.server?.model?.revision;
  const humanNumber = n => Number.isFinite(n) ? n === 0 ? '0' :
    Math.abs(n) >= 0.001 ? Number(n.toPrecision(5)).toString() : n.toExponential(3) : '—';
  const signed = n => Number.isFinite(n) && n > 0 ? '+' + humanNumber(n) : humanNumber(n);
  const sign = n => n > 0 ? 'positive' : n < 0 ? 'negative' : 'muted';
  const percent = (done, total) => total && done
    ? (done === total ? '100%' : done / total < 0.001 ? '<0.1%' : Math.min(99.9, done * 100 / total).toFixed(1) + '%')
    : '0%';
  const duration = seconds => {
    if (!Number.isFinite(seconds) || seconds < 0) return '—';
    const units = [[31536000, '{n} yr'], [86400, '{n} d'], [3600, '{n} hr'], [60, '{n} min']];
    for (const [size, label] of units) if (seconds >= size) return t(label, {n: Number((seconds / size).toPrecision(2))});
    return t('{n} sec', {n: Math.max(1, Math.round(seconds))});
  };
  const button = (key, name, attr = '', style = '') =>
    '<button type="button" class="' + style + '" data-exact="' + key + '" ' + attr + '>' + name + '</button>';

  let data, timer;
  function reset() {
    clearTimeout(timer);
    data = {
      booted: false, loading: false, inventory: null, scans: [], scan: null, preferred: '',
      job: null, pollErrors: 0, pending: false, scanLoading: false, profileLoading: false, error: '', notice: '',
      liveCoverage: null, lastCoverageRead: 0, destination: '', resultFilters: null, submittedFilters: null,
      compose: 'new', priority: [], result: null, resultPage: 0, profile: null, profileTolerance: 0,
      targetAddress: {tensor: '', indices: ''}, search: filters(),
      draft: {name: '', examples: [blank()], precision: 'reference', strategy: 'auto', batch: '1', check: '0', preset: '', ...runDefaults()},
      resume: runDefaults(), request: 0, scope: checkedState()
    };
  }
  reset();

  function paint() { if (available()) render(); }
  function fail(error) {
    data.error = error;
    paint();
  }
  function busy() {
    return data.loading || data.pending || data.scanLoading || data.profileLoading ||
      active(data.job) || context().estimatesBusy;
  }
  function disabled() { return busy() ? 'disabled' : ''; }
  function storageKey() { return 'nwl.exact.selected.' + (state.server?.model?.name || 'model'); }
  function remember(id) {
    try { window.sessionStorage.setItem(storageKey(), id); } catch { /* optional storage */ }
  }
  function remembered() {
    try { return window.sessionStorage.getItem(storageKey()) || ''; }
    catch { return ''; }
  }
  function readRun(key) {
    try { return JSON.parse(window.sessionStorage.getItem('nwl.exact.run.' + key)); }
    catch { return null; }
  }
  function saveRun(key, settings) {
    try { window.sessionStorage.setItem('nwl.exact.run.' + key, JSON.stringify(settings)); }
    catch { /* optional storage */ }
  }
  function runSettings(values) {
    if (values.scope === 'priorities') return null;
    return Object.fromEntries(Object.keys(runDefaults()).map(key => [key, values[key]]));
  }
  function prepare(priority = [], destination = '') {
    data.inventory = data.inventory || context().inventory;
    data.destination = destination;
    const fallback = context().scan;
    if (priority.length) {
      // Deduplicate a result that can appear under multiple behaviors.
      data.priority = [...new Map(priority.map(row => [address(row), {
        tensor: row.tensor, indices: row.indices.slice()
      }])).values()].slice(0, 256);
      data.draft = {
        ...data.draft, name: fallback?.name ? (fallback.name + ' evidence').slice(0, 80) : 'Selected weight evidence',
        examples: fallback ? editingExamples(fallback.examples) : data.draft.examples, scope: 'priorities'
      };
      data.compose = 'new';
    } else if (!data.booted && fallback && !data.draft.name) {
      data.draft.name = (fallback.name + ' evidence').slice(0, 80);
      data.draft.examples = editingExamples(fallback.examples);
    }
  }

  function progressBar(done, total, label, css = '') {
    const measured = Number.isFinite(done) && Number.isFinite(total) && total > 0;
    return '<progress class="' + css + '" aria-label="' + esc(label) + '"' +
      (measured ? ' max="' + total + '" value="' + Math.min(total, Math.max(0, done)) + '"' : '') + '></progress>';
  }
  function input(bucket, field, label, value, attributes = '') {
    const id = 'exact-' + (bucket === 'draft' ? '' : bucket + '-') + (field === 'start' ? 'offset-start' : field);
    return '<label class="atlas-field" for="' + id + '">' + h(label) +
      '<input id="' + id + '" data-exact-field="' + field + '" data-exact-bucket="' + bucket + '" ' +
      'value="' + esc(value) + '" ' + attributes + '></label>';
  }
  function select(bucket, field, label, values, current, attributes = '') {
    const id = 'exact-' + (bucket === 'draft' ? '' : bucket + '-') + field;
    return '<label class="atlas-field" for="' + id + '">' + h(label) +
      '<select id="' + id + '" data-exact-field="' + field + '" data-exact-bucket="' + bucket + '" ' + attributes + '>' +
      values.map(([name, text]) => choice(name, text, current)).join('') + '</select></label>';
  }
  function coverage() {
    const scan = data.liveCoverage || data.scan;
    if (!scan) return '<section class="panel exact-section exact-start" aria-labelledby="exact-heading">' +
      '<div><h2 id="exact-heading" tabindex="-1">' + h('Exact analysis') + '</h2>' +
      '<p class="atlas-copy">' + h('See what changes when you set a single weight to zero. Start with examples of the behavior you want to study.') + '</p></div>' +
      '<div class="exact-number"><strong>' + (data.inventory?.coordinates == null ? '—' : count(data.inventory.coordinates)) +
      '</strong><span>' + h('checkpoint weights') + '</span></div></section>';
    const completed = scan.completed || 0, total = scan.total || 0;
    const rate = scan.rate;
    return '<section class="panel exact-section exact-coverage" aria-labelledby="exact-heading">' +
      '<header class="atlas-heading"><div><h2 id="exact-heading" tabindex="-1">' + h('Exact analysis') + '</h2>' +
      '<p class="atlas-copy">' + esc(scan.name) + '</p></div>' +
      '<span class="badge ' + (scan.complete ? 'accent' : 'neutral') + '">' +
        h(scan.complete ? 'Full coverage' : completed ? 'Partial coverage' : 'Ready to measure') + '</span></header>' +
      '<div class="exact-tally"><strong>' + count(completed) + '</strong><span>' +
        h('of {total} weight–example cases saved', {total: count(total)}) +
        '</span><span class="exact-percent">' + esc(percent(completed, total)) + '</span></div>' +
      progressBar(completed, total, t('Coverage across all weights and examples')) +
      '<dl class="exact-facts"><div><dt>' + h('Eligible weights') + '</dt><dd>' + count(scan.coordinates || 0) + '</dd></div>' +
      '<div><dt>' + h('Examples') + '</dt><dd>' + count(array(scan.examples).length) + '</dd></div>' +
      '<div><dt>' + h('Pending cases') + '</dt><dd>' + count(scan.pending ?? (total - completed)) + '</dd></div>' +
      '<div><dt>' + h('Stored evidence') + '</dt><dd>' + bytes(scan.storage_bytes || 0) + '</dd></div>' +
      (rate ? '<div><dt>' + h('Last run') + '</dt><dd>' + h('{rate} cases/sec', {rate: humanNumber(rate)}) + '</dd></div>' : '') + '</dl>' +
      (scan.execution ? '<p class="caption">' + h('Execution on {device} with {dtype}.', {
        device: scan.execution.device || t('the local device'), dtype: scan.execution.compute_dtype || t('checkpoint precision')
      }) + ' ' + h(scan.strategy === 'full' ? 'Independent full forwards.' : 'Uses exact formulas or runs the changed model.') +
        '</p>' : '') +
      (Number.isFinite(scan.eta_seconds) && !scan.complete ? '<p class="caption">' +
        h('At the last run’s rate, about {time} remain. Formula and forward speeds can differ substantially.', {time: duration(scan.eta_seconds)}) +
        '</p>' : '') +
      coverageDetails(scan) + '</section>';
  }
  function coverageDetails(scan) {
    const layers = array(scan.layers), cases = array(scan.by_example), excluded = array(scan.skipped);
    const counts = scan.counts || {};
    return '<details class="exact-disclosure" data-disclosure="exact-coverage"><summary>' + h('Coverage by layer and method') + '</summary>' +
      '<dl class="exact-facts exact-sources">' + Object.entries(sourceLabels)
        .filter(([source]) => source !== 'pending').map(([source, label]) =>
          '<div><dt>' + h(label) + '</dt><dd>' + count(counts[source] || 0) + '</dd></div>').join('') + '</dl>' +
      (scan.checked ? '<p class="caption">' + h('Full forward cross-checks {n} · Maximum absolute difference {error}', {
        n: count(scan.checked), error: humanNumber(scan.max_error)
      }) + '</p>' : '') +
      (scan.projected_bytes ? '<p class="caption">' + h('Full coverage budgets {size} for raw scores. Actual storage depends on the results and their indexes.', {
        size: bytes(scan.projected_bytes)
      }) + '</p>' : '') +
      (layers.length ? '<ul class="exact-layer-list" aria-label="' + h('Layer completion') + '">' + layers.map(item =>
        '<li><span>' + esc(layer(item.layer)) + '</span>' + progressBar(item.completed, item.total, layer(item.layer)) +
        '<span>' + count(item.completed) + ' / ' + count(item.total) + '</span></li>').join('') + '</ul>' : '') +
      (cases.length ? '<details><summary>' + h('Coverage by example') + '</summary><ul class="exact-layer-list">' + cases.map(item => {
        const label = t('Example {n}', {n: item.example_index + 1}) + ' · ' + (scan.examples[item.example_index]?.group || '');
        return '<li><span>' + esc(label) + '</span>' + progressBar(item.completed, item.total, label) +
          '<span>' + count(item.completed) + ' / ' + count(item.total) + '</span></li>';
      }).join('') + '</ul></details>' : '') +
      (excluded.length ? '<details><summary>' + h('Excluded checkpoint storage') + '</summary><ul class="exact-list">' +
        excluded.map(row => '<li><code>' + esc(row.tensor) + '</code> ' + count(row.count) +
          ' · ' + h((row.reason || 'unsupported').replaceAll('_', ' ')) + '</li>').join('') + '</ul></details>' : '') +
      '</details>';
  }
  function library() {
    if (!data.scans.length && !data.scan && !data.loading) return '';
    const saved = data.scans.length ? '<label class="atlas-field">' + h('Saved exact analyses') + '<select id="exact-scan" ' + disabled() +
      '><option value="">' + h('Choose an analysis') + '</option>' + data.scans.map(scan => choice(scan.id, scan.name +
         ' · ' + t('{completion} saved', {completion: percent(scan.completed, scan.total)}), data.scan?.id)).join('') + '</select></label>' : '';
    return '<div class="exact-library">' + saved + '<div class="atlas-actions">' +
      button('refresh', icon('refresh') + ' ' + h('Refresh saved analyses'), data.loading || active(data.job) ? 'disabled' : '', 'small ghost') +
      (data.scan ? button('new', h('New exact analysis'), data.compose === 'new' ? 'disabled' : '', 'small') : '') +
      '</div></div>';
  }
  function status() {
    const job = data.job;
    if (!job || (job.status === 'succeeded' && !data.notice)) return '';
    const running = active(job), searchJob = job.kind === 'atlas_exact_search';
    const titles = {
      queued: searchJob ? 'Search queued' : 'Analysis queued',
      running: job.cancel_requested ? 'Pausing' : searchJob ? 'Searching saved evidence' : 'Calculating exact effects',
      cancelled: searchJob ? 'Search stopped' : 'Analysis paused', failed: 'Run interrupted',
      succeeded: searchJob ? 'Search finished' : 'Run finished'
    };
    const p = job.progress || {};
    const progress = p.total_tasks > 0 && p.phase !== 'preflight';
    const stage = {head: 'Output formulas', tail: 'Final-layer formulas', direct: 'Model forwards', priority: 'Selected weights'}[p.method];
    const rate = progress && p.phase_rate > 0 ? p.phase_rate : null;
    const details = job.cancel_requested && running ? t('The current calculation is finishing. Saved results stay available.') :
      job.status === 'queued' ? t('Starts after the current model task completes.') :
      running && progress ? t(searchJob ? '{done} of {total} positions examined' : '{done} of {total} cases processed in this run',
        {done: count(p.completed_tasks), total: count(p.total_tasks)}) :
      running ? t('Opening the checkpoint and preparing the work.') :
      job.status === 'failed' ? (job.error ? errorText(job.error) : t('The process stopped. Check the settings and try again.')) :
      job.status === 'cancelled' ? t(searchJob ? 'Search the saved evidence again at any time.' :
        'Saved cases stay available. Continue from the same analysis when ready.') : noticeText(data.notice);
    return '<section class="atlas-status exact-status" aria-label="' + h('Exact analysis job') + '">' +
      '<div class="atlas-heading"><strong>' + h(titles[job.status] || 'Analysis status') + '</strong>' +
      '<div class="atlas-actions">' + (running ? button('pause', h(searchJob ? 'Stop search' :
        job.status === 'queued' ? 'Cancel queued analysis' : 'Pause analysis'),
        'id="exact-pause" ' + (job.cancel_requested ? 'disabled' : ''), 'small') :
        button('clear-job', h('Dismiss status'), '', 'small ghost')) +
      (data.pollErrors ? button('reconnect', h('Reconnect'), '', 'small') : '') + '</div></div>' +
      (running ? progressBar(progress ? p.completed_tasks : null, progress ? p.total_tasks : null, t('Current run progress')) : '') +
      '<p class="caption" role="status">' + esc(details) + '</p>' +
      (running && stage && !job.cancel_requested ? '<p class="caption">' + h(stage) +
        (rate ? ' · ' + h('{rate} cases/sec', {rate: humanNumber(rate)}) : '') + '</p>' : '') +
      (running && p.method === 'direct' && rate && !job.cancel_requested ? '<p class="caption">' +
        h('About {time} remaining at the current forward speed.', {time: duration((p.total_tasks - p.completed_tasks) / rate)}) + '</p>' : '') +
      '</section>';
  }
  function noticeText(notice) {
    if (!notice) return '';
    return [
      t('{n} new cases saved.', {n: count(notice.saved)}),
      notice.checked ? t('{n} full forward cross-checks recorded.', {n: count(notice.checked)}) : '',
      t(notice.complete ? 'All eligible cases are complete.' : 'Continue this analysis to cover more weights.')
    ].filter(Boolean).join(' ');
  }
  function scopedCases(settings, rows, resume) {
    const priority = resume ? [] : data.priority;
    const scope = settingsPayload(settings, rows.length, priority);
    const examples = scope.example_indices?.length ?? rows.length;
    if (scope.only_priority) return {cases: scope.priority.length * examples, examples};
    const scan = data.scan;
    const fallbackTotal = scan?.coordinates ?? data.inventory?.coordinates;
    const layout = array(scan?.tensors).find(row => row.tensor === scope.tensor || array(row.aliases).includes(scope.tensor));
    const coordinates = scope.tensor ? layout?.count : fallbackTotal;
    const start = scope.start ?? 0;
    const stop = scope.stop ?? coordinates;
    let cases = null;
    if (Number.isSafeInteger(stop)) {
      if (start >= stop || Number.isSafeInteger(coordinates) && stop > coordinates) {
        throw localError('Requested range is outside the scan layout.');
      }
      let width = BigInt(stop - start);
      const workers = BigInt(scope.worker_count || 1), worker = BigInt(scope.worker_index || 0);
      width = width * (worker + 1n) / workers - width * worker / workers;
      cases = Number(width * BigInt(examples));
    }
    if (scope.max_cases) cases = cases == null ? scope.max_cases : Math.min(scope.max_cases, cases);
    if (resume && Number.isFinite(scan?.pending)) cases = cases == null ? scan.pending : Math.min(cases, scan.pending);
    return {cases, examples};
  }
  function budgetContents(resume) {
    const settings = resume ? data.resume : data.draft;
    const rows = resume ? array(data.scan?.examples) : data.draft.examples;
    const strategy = resume ? data.scan?.strategy : data.draft.strategy;
    const method = settings.scope === 'analytic' ? 'Formulas only' : strategy === 'full' ?
      'Full model forward for every case' : 'Formulas and model replay';
    let estimate;
    try { estimate = scopedCases(settings, rows, resume); } catch (error) {
      return '<p class="exact-budget-note">' + esc(errorText(error)) + '</p>';
    }
    const cases = estimate.cases == null ? h('Depends on selected tensor') : count(estimate.cases);
    const storage = estimate.cases == null ? '—' : bytes(estimate.cases * 8);
    const capacity = Number.isFinite(data.inventory?.free_bytes) ? data.inventory.free_bytes : null;
    const checks = strategy !== 'full' && Number(resume ? data.scan?.verify_every : settings.check) > 0;
    const storageNote = capacity != null && estimate.cases * 8 > capacity ?
      '<p class="exact-budget-note exact-budget-warning">' + h('Raw score data could exceed the available disk space ({size}). Use a smaller scope or free space before starting.', {size: bytes(capacity)}) + '</p>' : '';
    return '<dl class="exact-budget-facts">' +
      '<div><dt>' + h('Maximum new cases') + '</dt><dd>' + cases + '</dd></div>' +
      '<div><dt>' + h('Raw score data') + '</dt><dd>' + storage + '</dd></div>' +
      '<div><dt>' + h('Examples') + '</dt><dd>' + count(estimate.examples) + '</dd></div>' +
      '</dl>' + storageNote + '<p class="exact-budget-note">' + h(method) + ' · ' +
      h(settings.scope === 'all' ?
        'Time depends on the model and examples. Use a small run to measure speed.' :
        'One case combines one weight and one example. Storage excludes bookkeeping.') + '</p>' +
      (checks ? '<p class="exact-budget-note">' +
        h('Cross-checks add full model passes within this run.') + '</p>' : '');
  }
  function updateBudget() {
    const budget = document.getElementById('exact-budget');
    if (budget) budget.innerHTML = budgetContents(data.compose === 'resume');
  }
  function runScope(bucket, settings, priority = []) {
    const scopes = [
      ['pilot', 'Small run with a case limit'], ['analytic', 'Formula coverage'], ['all', 'All eligible weights']
    ];
    if (priority.length) scopes.unshift(['priorities', 'Selected weights']);
    if ((bucket === 'resume' && data.scan?.strategy === 'full') || (bucket === 'draft' && settings.strategy === 'full')) {
      const i = scopes.findIndex(([key]) => key === 'analytic');
      if (i >= 0) scopes.splice(i, 1);
    }
    const text = {
      pilot: 'Save up to the chosen limit and continue later.',
      analytic: 'Calculate eligible effects by formula. Other cases stay available for a later run.',
      all: 'Process all eligible weights on the chosen examples. Large runs can be paused and resumed.',
      priorities: 'Calculate the selected weights on each chosen example.'
    }[settings.scope] || '';
    return '<div class="exact-grid">' +
      select(bucket, 'scope', 'Run scope', choices(scopes), settings.scope) +
      (settings.scope === 'pilot' ? input(bucket, 'cases', 'Maximum cases this run', settings.cases,
        'required type="number" min="1" max="9007199254740991" step="1"') : '') +
      (bucket === 'draft' ? select(bucket, 'precision', 'Model precision',
        choices([['reference', 'FP32 reference'], ['native', 'Checkpoint native'], ['current', 'Server default']]), settings.precision) : '') +
      '</div><p class="caption">' + h(text) + '</p>' +
      '<details class="exact-disclosure" data-disclosure="exact-advanced-' + bucket + '"><summary>' + h('Run settings') + '</summary>' +
      '<div class="exact-grid">' +
      (bucket === 'draft' ? select('draft', 'strategy', 'Calculation method',
          choices([['auto', 'Formulas and model replay'], ['full', 'Full model forward for every case']]), settings.strategy) +
        (settings.strategy === 'auto' ? input(bucket, 'batch', 'Independent variants per batch', settings.batch,
          'type="number" min="1" max="128" step="1" required') : '') +
        input(bucket, 'check', 'Cross-check every Nth coordinate', settings.check,
          'type="number" min="0" step="1" required') : '') +
      input(bucket, 'exampleSelection', 'Example numbers', settings.exampleSelection, placeholder('All examples', 'maxlength="768"')) +
      (settings.scope !== 'priorities' ? input(bucket, 'tensor', 'Limit to a tensor', settings.tensor,
          placeholder('Full checkpoint', 'maxlength="2048" list="exact-tensor-list"')) +
        input(bucket, 'start', 'Start offset (inclusive)', settings.start, 'type="number" min="0" step="1" placeholder="0"') +
        input(bucket, 'stop', 'End offset (exclusive)', settings.stop, placeholder('End', 'type="number" min="1" step="1"')) +
        input(bucket, 'workers', 'Total workers', settings.workers, 'required type="number" min="1" step="1"') +
        input(bucket, 'worker', 'This worker’s number', settings.worker, 'required type="number" min="1" step="1"') : '') +
      '</div><p class="caption">' + h('Enter example numbers as shown in the plan, separated by commas.') +
      (settings.scope !== 'priorities' ? ' ' + h('Offsets count from zero within the chosen tensor or across the checkpoint. Use matching run settings with different worker numbers to divide the range.') : '') +
      (bucket === 'draft' ? ' ' + h('Cross-checks run the full model independently. Enter 0 to skip them. Larger batches use more memory and can have different rounding.') : '') +
      '</p></details><section class="exact-budget" aria-labelledby="exact-budget-heading"><h3 id="exact-budget-heading">' +
      h('Run preview') + '</h3><div id="exact-budget">' + budgetContents(bucket === 'resume') + '</div></section>';
  }
  function plan() {
    if (!data.compose) return '';
    const resuming = data.compose === 'resume', draft = data.draft, scan = data.scan;
    const {scan: legacy, draft: existingDraft} = context();
    const exampleCount = draft.examples.length;
    const availablePresets = array(data.inventory?.presets);
    return '<section class="panel exact-section" aria-labelledby="exact-new-heading">' +
      '<div class="atlas-heading"><div><h2 id="exact-new-heading" tabindex="-1">' + h(resuming ? 'Continue analysis' : 'Plan an exact analysis') +
      '</h2><p class="atlas-copy">' + h(resuming ? 'The analysis skips cases that are already saved.' :
        'Choose an example preset or enter your own prompts and target continuations.') + '</p></div>' +
      (scan ? button('hide-plan', h('Close plan'), '', 'small ghost') : '') + '</div>' +
      '<form id="' + (resuming ? 'exact-resume-plan' : 'exact-plan') + '" class="exact-form">' +
      (resuming ? '' : '<div class="exact-grid">' +
        select('draft', 'preset', 'Example preset', [['', t('Choose examples')],
          ...availablePresets.map((value, i) => [i, t(value.name)])], draft.preset) +
        input('draft', 'name', 'Analysis name', draft.name, placeholder('Language and arithmetic', 'required maxlength="80"')) + '</div>' +
        (legacy || existingDraft?.examples.some(row => row.group && row.target) ?
          '<div class="atlas-actions">' + (legacy ? button('from-estimates', h('Use examples from {name}', {name: legacy.name}), '', 'small') : '') +
          (existingDraft?.examples.some(row => row.group && row.target) ?
            button('from-estimate-draft', h('Use examples from the estimate draft'), '', 'small') : '') + '</div>' : '') +
        '<details class="exact-disclosure" data-disclosure="exact-prompts"' +
        (!draft.examples.some(row => row.target) ? ' open' : '') + '><summary>' +
        h('Prompts and target continuations ({n})', {n: count(exampleCount)}) + '</summary>' +
        '<p class="caption">' + h('Keep any leading space that belongs to the continuation.') + '</p>' +
        (draft.examples.length > 4 ? '<p class="caption">' + h('Preset rows are editable. Edit a specific row by opening it below.') + '</p>' : '') +
        '<div class="exact-examples">' + draft.examples.map(exampleRow).join('') + '</div>' +
        '<div class="atlas-actions">' + button('add-example', h('Add example'), exampleCount >= maxExamples ? 'disabled' : '', 'small') +
          '<label class="atlas-field">' + h('Import examples as JSON') + '<input id="exact-import" type="file" accept=".json,application/json"></label></div>' +
        '</details>' +
        (data.priority.length ? '<details class="exact-disclosure" data-disclosure="exact-priority">' +
          '<summary>' + h('Selected weights ({n})', {n: count(data.priority.length)}) + '</summary><ul class="exact-list">' +
          data.priority.map(item => '<li><code>' + esc(address(item)) + '</code></li>').join('') + '</ul>' +
          '<p class="caption">' + h('Each selected weight is zeroed in a separate intervention.') + '</p></details>' : '')) +
      runScope(resuming ? 'resume' : 'draft', resuming ? data.resume : draft, resuming ? [] : data.priority) +
      '<div class="atlas-actions"><button type="submit" id="exact-start" class="primary" ' + disabled() + '>' +
      icon('play') + h(resuming ? 'Start next run' : 'Start exact analysis') + '</button>' +
      '</div></form></section>';
  }
  function exampleRow(row, index) {
    const suffix = String(index);
    return '<details class="exact-example"' + (data.draft.examples.length <= 2 ? ' open' : '') +
      ' data-disclosure="exact-prompt-' + suffix + '"><summary>' + h('Example {n}', {n: index + 1}) +
      (row.group ? ' · ' + esc(row.group) : '') + '</summary><div class="exact-example-fields">' +
      [['prompt', 'Prompt', 8192], ['target', 'Target continuation', 2048], ['group', 'Behavior', 80]]
        .map(([key, label, limit]) => {
          const attr = 'id="exact-example-' + suffix + '-' + key + '" data-exact-example="' + suffix +
            '" data-exact-part="' + key + '" maxlength="' + limit + '" aria-label="' + h('{field} {n}', {field: t(label), n: index + 1}) + '"';
          // HTML discards the first line feed immediately after a textarea tag.
          const text = row[key].startsWith('\n') ? '\n' + row[key] : row[key];
          return '<label class="atlas-field">' + h(label) + (key === 'group' ?
            '<input ' + attr + ' value="' + esc(row[key]) + '">' :
            '<textarea ' + attr + ' rows="2" spellcheck="false">' + esc(text) + '</textarea>') + '</label>';
        }).join('') +
      button('remove-example', h('Remove example'), 'data-index="' + suffix + '" ' +
        (data.draft.examples.length < 2 ? 'disabled' : ''), 'small ghost') + '</div></details>';
  }
  function savedExampleList(scan) {
    return '<details class="exact-disclosure" data-disclosure="exact-saved-examples"><summary>' +
      h('Saved examples ({n})', {n: count(scan.examples.length)}) + '</summary><ol class="exact-list">' + scan.examples.map(example =>
        '<li><strong>' + esc(example.group) + '</strong><span class="exact-preserve-space">' + esc(example.prompt || t('Empty prompt')) +
        '</span><span class="caption">' + h('Target') + '</span><code>' + esc(example.target) + '</code></li>').join('') +
      '</ol></details>';
  }
  function sourceHelp() {
    return t(sourceOptions.find(([value]) => value === data.search.source)?.[2] ?? sourceOptions[0][2]);
  }
  function filtersChanged() {
    const previous = data.resultFilters;
    return Boolean(previous && Object.keys(data.search).some(key => previous[key] !== data.search[key]));
  }
  function hasSearchFilters() {
    const defaults = filters();
    return Object.keys(defaults).some(key => defaults[key] !== data.search[key]);
  }
  function updateSearchPreview() {
    const hint = document.getElementById('exact-source-hint');
    if (hint) hint.textContent = sourceHelp();
    const changed = document.getElementById('exact-filters-changed');
    if (changed) changed.hidden = !filtersChanged();
    const reset = document.getElementById('exact-reset-filters');
    if (reset) reset.disabled = busy() || !hasSearchFilters();
  }
  function search() {
    const scan = data.scan;
    if (!scan) return '';
    const f = data.search, groups = [...new Set(scan.examples.map(r => r.group))];
    const layers = array(scan.layers).map(entry => [entry.layer, layer(entry.layer)]);
    return '<section class="panel exact-section" aria-labelledby="exact-search-heading">' +
      '<div class="atlas-heading"><div><h2 id="exact-search-heading" tabindex="-1">' + h('Search exact evidence') + '</h2>' +
      '<p class="atlas-copy">' + h('Search saved measurements by behavior, tensor, or coordinate.') + '</p></div>' +
      (!scan.complete ? button('continue', h('Continue analysis'), 'id="exact-continue" ' +
        (busy() || data.compose === 'resume' ? 'disabled' : ''), 'small') : '') + '</div>' +
      '<form id="exact-search" class="exact-form">' +
      input('search', 'query', 'Query or coordinate', f.query,
        placeholder('Korean politeness while preserving addition', 'type="search" maxlength="1024"')) +
      '<div class="exact-grid">' +
      select('search', 'target', 'Target behavior', [['', t('From query or all behaviors')], ...groups.map(g => [g, g])], f.target) +
      select('search', 'source', 'Evidence source', choices(sourceOptions), f.source, 'aria-describedby="exact-source-hint"') +
      select('search', 'direction', 'Effect of removal',
        choices([['any', 'Either direction'], ['negative', 'Lowers target score'], ['positive', 'Raises target score']]), f.direction) +
      '</div><p id="exact-source-hint" class="caption">' + esc(sourceHelp()) + '</p>' +
      '<details class="exact-disclosure" data-disclosure="exact-search-filters"><summary>' + h('Controls and search filters') + '</summary>' +
      '<div class="exact-grid">' +
      select('search', 'control', 'Keep behavior stable', [['', t('No control behavior')], ...groups.filter(g => g !== f.target).map(g => [g, g])], f.control) +
      (f.control ? input('search', 'ceiling', 'Largest allowed control change', f.ceiling, 'type="number" min="0" step="any" required') : '') +
      select('search', 'layer', 'Model layer', [['', t('All layers')], ...layers], f.layer) +
      input('search', 'tensor', 'Tensor name', f.tensor, 'maxlength="2048" list="exact-tensor-list"') +
      input('search', 'examples', 'Example numbers', f.examples, placeholder('All examples', 'maxlength="768"')) +
      input('search', 'minExamples', 'Minimum measured examples per target', f.minExamples, 'type="number" min="1" max="128" step="1" required') +
      input('search', 'minimum', 'Minimum effect size', f.minimum, 'type="number" min="0" step="any" required') +
      input('search', 'stability', 'Minimum direction agreement (%)', f.stability, 'type="number" min="0" max="100" step="any" required') +
      input('search', 'epsilon', 'Neutral tolerance', f.epsilon, 'type="number" min="0" step="any" required') +
      '</div><p class="caption">' + h('The control limit applies to every selected example in that behavior. Changes within the neutral tolerance have no assigned direction.') +
      '</p></details>' +
      '<div class="atlas-actions"><button type="submit" class="primary" ' +
        (busy() || !scan.completed ? 'disabled' : '') + '>' + icon('search') + h('Search exact evidence') + '</button>' +
      button('clear-filters', h('Reset search filters'), 'id="exact-reset-filters" ' +
        (busy() || !hasSearchFilters() ? 'disabled' : ''), 'small ghost') +
      (active(data.job) && data.job.kind === 'atlas_exact' ?
        '<span class="caption">' + h('Pause the current run to search saved cases.') + '</span>' :
        !scan.completed ? '<span class="caption">' + h('Save at least one case to search.') + '</span>' : '') + '</div></form>' +
      savedExampleList(scan) + results() + '</section>';
  }
  function results() {
    const result = data.result;
    if (!result) return '';
    const hits = array(result.hits);
    const size = 8, from = data.resultPage * size;
    const coverageText = h('{found} of {total} eligible weights have enough evidence for this search.', {
      found: count(result.searched || 0), total: count(result.total || 0)
    });
    const usedSource = data.resultFilters?.source;
    const sourceInfo = sourceOptions.find(([key]) => key === usedSource);
    return '<section class="exact-results" aria-labelledby="exact-hits-heading">' +
      '<header class="exact-result-heading"><h3 id="exact-hits-heading" tabindex="-1">' + h('Matching weights') + '</h3>' +
      (sourceInfo ? '<span class="badge neutral">' + h(sourceInfo[1]) + '</span>' : '') + '</header>' +
      '<p id="exact-filters-changed" class="info-note"' + (filtersChanged() ? '' : ' hidden') + '>' +
      h('Filters changed. Search again to update these results.') + '</p>' +
      '<p class="caption" role="status">' +
      coverageText + (result.matched != null ? ' ' + h('{n} matched.', {n: count(result.matched)}) : '') +
      (hits.length ? ' ' + h('Showing the top {n}.', {n: count(hits.length)}) : '') + '</p>' +
      (!hits.length ? '<p class="atlas-copy">' + h(result.searched ?
        'No saved effects match the filters. Adjust the filters or choose another behavior.' :
        'The selected examples need more evidence. Continue the analysis or widen the example or source filters.') + '</p>' +
        '<div class="atlas-actions">' + button('edit-filters', h('Review filters'), disabled(), 'small') +
        (!result.searched && usedSource && usedSource !== 'preferred' ?
          button('use-preferred', h('Use all saved evidence'), disabled(), 'small ghost') : '') + '</div>' :
        '<p class="caption">' + h('The signed score shows the strongest matching example. Open a weight to see what happened on each input.') + '</p>' +
        '<ol class="exact-hits" start="' + (from + 1) + '">' + hits.slice(from, from + size).map((hit, i) => {
          const source = sourceLabel(hit.source);
          return '<li><button type="button" class="atlas-result" data-exact="open-hit" data-index="' + (from + i) +
            '" aria-pressed="' + Boolean(data.profile && address(data.profile) === address(hit)) + '" ' + disabled() + '>' +
            '<code>' + esc(address(hit)) + '</code><span class="atlas-number ' + sign(hit.score) + '">' + signed(hit.score) +
            '</span><span class="atlas-result-meta">' + esc(source) + ' · ' + esc(layer(hit.layer)) +
            (hit.checked ? ' · ' + h('{n} paired checks', {n: count(hit.checked)}) : '') + '</span>' +
            array(hit.groups).map(group => '<span class="atlas-result-meta">' + esc(group.group) + ' · ' +
              (group.control ? h('Control · max {delta}', {delta: humanNumber(group.peak_abs)}) : h('Mean {delta}', {delta: signed(group.mean)}) +
                (Number.isFinite(group.stability) ? ' · ' + h('{n} direction agreement', {n: percent(group.stability, 1)}) : '')) +
              ' · ' + h('{done}/{total} examples', {done: count(group.observed), total: count(group.scheduled)}) + '</span>').join('') + '</button></li>';
        }).join('') + '</ol>' +
        (hits.length > size ? '<div class="atlas-actions">' + button('results-prev', h('Previous'), from < size ? 'disabled' : '', 'small') +
          button('results-next', h('Next'), from + size >= hits.length ? 'disabled' : '', 'small') +
          '<span class="caption">' + h('{start}–{end} of {total}', {
            start: count(from + 1), end: count(Math.min(hits.length, from + size)), total: count(hits.length)
          }) + '</span></div>' : '')) + '</section>';
  }
  function lookup() {
    if (!data.scan) return '';
    const p = data.profile;
    const pending = array(p?.observations).filter(row => row.source === 'pending').length;
    const checkable = array(p?.observations).filter(row =>
      row.direct == null && ['head', 'tail', 'batch', 'replay'].includes(row.source)).length;
    const observed = array(p?.observations).length - pending;
    return '<section class="panel exact-section" aria-labelledby="exact-profile-heading">' +
      '<h2 id="exact-profile-heading" tabindex="-1">' + h('Inspect a weight') + '</h2>' +
      '<form id="exact-lookup" class="exact-form"><div class="exact-grid">' +
      input('targetAddress', 'tensor', 'Tensor name', data.targetAddress.tensor, 'required maxlength="2048" list="exact-tensor-list"') +
      input('targetAddress', 'indices', 'Zero-based indices', data.targetAddress.indices, 'placeholder="752, 6305" maxlength="768"') +
      '</div><div class="atlas-actions"><button type="submit" ' + disabled() + '>' + h('Look up weight') + '</button>' +
      (p && openStudio && !state.server?.exact_running ? button('studio', h('Try in studio'), disabled(), 'small') : '') +
      (p && openWeight && !state.server?.exact_running ? button('open-weight', h('Open in Weights'), disabled(), 'small') : '') + '</div></form>' +
      (data.profileLoading ? '<p class="caption" role="status">' + h('Reading stored evidence…') + '</p>' : '') +
      (p ? '<div class="exact-coordinate" id="exact-profile-result" tabindex="-1">' +
        '<code>' + esc(address(p)) + '</code><p class="caption">' +
        h('Change in mean log probability per target token after zeroing this weight.') + '</p>' +
        '<p class="exact-coordinate-summary">' + h('{done} of {total} examples have evidence', {
          done: count(observed), total: count(array(p.observations).length)
        }) + '</p>' +
        '<div class="atlas-actions">' +
        (pending ? button('measure-coordinate', h('Measure this weight'), disabled() +
          ' aria-label="' + h('Measure this weight on {n} pending examples', {n: pending}) + '"') : '') +
        (checkable ? button('check-coordinate', h('Check with full model'), disabled() +
          ' aria-label="' + h('Check with full model on {n} examples', {n: checkable}) + '"') : '') + '</div>' +
        '<ul class="exact-observations">' + array(p.observations).map(observation).join('') + '</ul></div>' :
        '<p class="caption">' + h('Enter a tensor and its indices to check an individual weight, including cases still pending.') + '</p>') +
      '</section>';
  }
  function observation(row) {
    const index = row.example_index, example = data.scan.examples[index] || {};
    const pending = row.source === 'pending';
    const method = sourceLabel(row.source);
    const epsilon = data.profileTolerance;
    const opposite = row.direct != null && ((row.delta < -epsilon && row.direct > epsilon) ||
      (row.delta > epsilon && row.direct < -epsilon));
    return '<li><details data-disclosure="exact-observation-' + index + '"><summary>' +
      '<span>' + h('Example {n}', {n: index + 1}) + ' · ' + esc(example.group || '') + '</span>' +
      '<span class="caption">' + esc(method) +
      (row.direction === 'neutral' ? ' · ' + h('neutral') : '') + '</span><strong class="' +
      (row.direction === 'neutral' ? 'muted' : sign(row.delta)) + '">' +
      (pending ? h('Pending') : signed(row.delta)) + '</strong>' +
      (opposite ? '<span class="exact-rounding-warning">' + h('Direction differs in full replay') + '</span>' : '') + '</summary>' +
      '<div class="exact-observation-detail"><p class="caption">' + h('Prompt') + '</p><code>' + esc(example.prompt || '') +
      '</code><p class="caption">' + h('Target continuation') + '</p><code>' + esc(example.target || '') + '</code>' +
      (!pending ? '<dl class="exact-facts"><div><dt>' + h('Direction') + '</dt><dd>' + h(row.direction || 'neutral') + '</dd></div>' +
        (row.direct != null ? '<div><dt>' + h('Paired full forward') + '</dt><dd>' + signed(row.direct) +
          '</dd></div><div><dt>' + h('Absolute difference') + '</dt><dd>' + humanNumber(row.error) + '</dd></div>' : '') + '</dl>' +
        (opposite ? '<p class="caption exact-rounding-warning">' + h('Floating-point rounding can change the sign of scores near zero.') + '</p>' : '') :
        button('measure-example', h('Measure this example'), 'data-index="' + index + '" ' + disabled(), 'small')) +
      '</div></details></li>';
  }
  function view() {
    const tensors = array(data.scan?.tensors);
    return '<div id="exact-workspace" class="exact-workspace">' + library() + status() +
      (data.error ? '<div class="atlas-notice" role="alert"><span>' + esc(errorText(data.error)) + '</span>' +
        '<div class="atlas-actions">' + (data.error.localeKey ? '' :
          button('refresh', h('Refresh saved analyses'), active(data.job) ? 'disabled' : '', 'small')) +
        button('dismiss', h('Dismiss'), '', 'small ghost') + '</div></div>' : '') +
      coverage() + plan() + search() + lookup() +
      (tensors.length ? '<datalist id="exact-tensor-list">' +
        tensors.map(row => '<option value="' + esc(row.tensor) + '"></option>').join('') + '</datalist>' : '') +
      (data.loading ? '<p class="caption" role="status">' + h('Loading exact analyses…') + '</p>' : '') +
      '</div>';
  }

  async function read(path, owns) {
    for (let attempt = 0; attempt < 4 && owns(); attempt++) {
      try {
        return await api(path);
      } catch (error) {
        if (error.status !== 409 || !/experiment is using the model/i.test(error.message) || attempt === 3) throw error;
        await new Promise(resolve => setTimeout(resolve, 160 * (attempt + 1)));
      }
    }
    return null;
  }
  async function loadLibrary({selectId = '', findJob = true} = {}) {
    const current = data;
    if (current.loading) return;
    const owns = () => data === current;
    current.loading = true;
    current.booted = true;
    current.error = '';
    paint();
    try {
      if (findJob) {
        const {jobs} = await api('/jobs');
        if (!owns()) return;
        const found = array(jobs).find(job => kinds.includes(job.kind) && active(job) &&
          job.session_id === state.server?.session_id && job.model_revision === state.server?.model?.revision);
        if (found) {
          accept(found);
          return;
        }
      }
      if (!current.inventory) {
        const inventory = await read('/atlas', owns);
        if (!owns() || !inventory) return;
        current.inventory = inventory;
      }
      const library = await read('/exact', owns);
      if (!owns() || !library) return;
      current.scans = array(library.scans);
      const preferred = selectId || current.scan?.id || remembered();
      const chosen = current.scans.find(scan => scan.id === preferred) || current.scans[0];
      if (chosen) {
        await chooseScan(chosen.id, {keepPlan: data.priority.length > 0, focus: false});
      }
    } catch (error) {
      if (owns()) fail(error);
    } finally {
      if (owns()) {
        current.loading = false;
        paint();
      }
    }
  }
  async function chooseScan(id, {keepPlan = false, focus: moveFocus = true, run = null} = {}) {
    if (!id) return false;
    const current = data, serial = ++current.request;
    const owns = () => data === current && current.request === serial;
    const previous = current.scan;
    current.scanLoading = true;
    current.error = '';
    paint();
    try {
      const saved = await read(idPath(id), owns);
      if (!saved || !owns()) return false;
      if (previous?.id !== saved.id) {
        current.search = filters();
        current.result = null;
        current.resultFilters = null;
        current.resultPage = 0;
        current.profile = null;
        current.targetAddress = {tensor: '', indices: ''};
        current.resume = {...runDefaults(), ...readRun(id)};
      } else if (previous.completed !== saved.completed || previous.checked !== saved.checked) {
        current.result = null;
        current.resultFilters = null;
      }
      current.scan = {...saved, rate: run?.rate ?? (saved.id === previous?.id ? previous?.rate : null),
        eta_seconds: run?.eta_seconds ?? (saved.id === previous?.id ? previous?.eta_seconds : null)};
      current.scans = current.scans.some(scan => scan.id === saved.id)
        ? current.scans.map(scan => scan.id === saved.id ? saved : scan) : [saved, ...current.scans];
      if (!keepPlan) current.compose = '';
      remember(saved.id);
      return true;
    } catch (error) {
      if (owns()) fail(error);
      return false;
    } finally {
      if (owns()) {
        current.scanLoading = false;
        paint();
        if (available() && moveFocus) focus('exact-heading');
      }
    }
  }
  function enqueuePoll(id, wait = 950) {
    clearTimeout(timer);
    timer = setTimeout(() => void poll(id), wait);
  }
  async function poll(id) {
    const current = data;
    try {
      const next = await api('/jobs/' + encodeURIComponent(id));
      if (data === current && current.job?.id === id) accept(next);
    } catch (error) {
      if (data !== current || current.job?.id !== id) return;
      if (error.status === 404) {
        current.job = null;
        paint();
        void loadLibrary();
        return;
      }
      current.pollErrors += 1;
      fail(error);
      if (current.pollErrors < 3) enqueuePoll(id, 2200);
    }
  }
  async function liveCoverage(job, current) {
    if (!available() || job.kind !== 'atlas_exact' || !job.progress?.task_id ||
        Date.now() - current.lastCoverageRead < 5000) return;
    current.lastCoverageRead = Date.now();
    const id = job.progress.task_id;
    try {
      const snapshot = await api(idPath(id));
      if (data === current && current.job?.id === job.id && active(current.job)) {
        current.liveCoverage = snapshot;
        paint();
      }
    } catch {
      // Polling and pause remain available while a coverage snapshot is unavailable.
    }
  }
  function accept(job) {
    clearTimeout(timer);
    const current = data;
    const previous = current.job;
    current.job = job;
    if (current.pollErrors) current.error = '';
    current.pollErrors = 0;
    if (job.kind === 'atlas_exact') {
      const scanId = job.result?.id || job.progress?.task_id;
      if (scanId) {
        current.preferred = scanId;
        const settings = readRun(job.id);
        if (settings) {
          saveRun(scanId, settings);
          try { window.sessionStorage.removeItem('nwl.exact.run.' + job.id); } catch { /* optional storage */ }
        }
      }
    }
    if (active(job)) {
      enqueuePoll(job.id);
      void liveCoverage(job, current);
    } else if (previous?.status !== job.status || previous?.id !== job.id) {
      current.liveCoverage = null;
      void finish(job, current);
    }
    paint();
  }
  async function finish(job, current) {
    if (job.kind === 'atlas_exact_search') {
      if (job.status === 'succeeded' && job.result) {
        current.result = job.result;
        current.resultFilters = current.submittedFilters;
        current.resultPage = 0;
        paint();
        if (available()) focus('exact-hits-heading');
      }
      return;
    }
    const profile = current.profile;
    const id = job.result?.id || job.progress?.task_id || current.preferred || current.scan?.id;
    if (job.status === 'succeeded' && job.result) {
      current.notice = {
        saved: job.result.added ?? job.result.completed ?? 0,
        checked: job.result.checked_now || 0,
        complete: job.result.complete
      };
    }
    if (id) {
      const keepPlan = job.status === 'failed';
      await chooseScan(id, {focus: !profile && !keepPlan, keepPlan, run: job.result});
      if (data === current && current.scan?.id === id && profile) {
        await inspect(profile, false);
      }
      if (data === current && !current.inventory) {
        void loadLibrary({selectId: id, findJob: false});
      }
    } else if (data === current) {
      void loadLibrary({findJob: false});
    }
  }
  async function submitJob(kind, payload, settings = null) {
    if (busy()) return;
    const current = data;
    current.pending = true;
    current.notice = '';
    current.error = '';
    current.lastCoverageRead = 0;
    current.preferred = payload.scan_id || '';
    paint();
    try {
      if (!await readyToSubmit() || data !== current) return;
      const job = await api('/jobs', {
        kind, session_id: state.server.session_id, revision: state.server.model.revision, payload
      });
      if (data === current) {
        if (settings) saveRun(payload.scan_id || job.id, settings);
        accept(job);
      }
    } catch (error) {
      if (data === current) fail(error);
    } finally {
      if (data === current) {
        current.pending = false;
        paint();
      }
    }
  }
  function number(text, label, min = 0, max = Number.MAX_SAFE_INTEGER, integer = true) {
    const n = Number(text);
    if (!String(text).trim() || !Number.isFinite(n) || n < min || n > max || (integer && !Number.isSafeInteger(n))) {
      throw localError('Enter {field} between {min} and {max}.', {field: label, min, max});
    }
    return n;
  }
  function examplesNumbers(text, total) {
    if (!text.trim()) return undefined;
    if (!/^\d+(\s*,\s*\d+)*$/.test(text.trim())) throw localError('Separate example numbers with commas.');
    const indices = text.split(',').map(part => number(part, 'an example number', 1, total) - 1);
    if (new Set(indices).size !== indices.length) throw localError('Enter each example number once.');
    return indices;
  }
  function readAddress(text, indicesText) {
    const tensor = text.trim(), indices = indicesText.trim();
    if (!tensor) throw localError('Enter the checkpoint tensor name.');
    if (indices && !/^\d+(\s*,\s*\d+)*$/.test(indices)) throw localError('Separate zero-based weight indices with commas.');
    return {tensor, indices: indices ? indices.split(',').map(part => number(part, 'a weight index')) : []};
  }
  function settingsPayload(settings, exampleCount, priority = []) {
    const exampleIndices = examplesNumbers(settings.exampleSelection, exampleCount);
    const options = exampleIndices ? {example_indices: exampleIndices} : {};
    if (settings.scope === 'priorities') return {...options, priority, only_priority: true};
    if (settings.scope === 'pilot') options.max_cases = number(settings.cases, 'a case limit', 1);
    if (settings.scope === 'analytic') options.analytic_only = true;
    if (settings.tensor.trim()) options.tensor = settings.tensor.trim();
    if (settings.start.trim()) options.start = number(settings.start, 'a start offset');
    if (settings.stop.trim()) options.stop = number(settings.stop, 'an end offset', 1);
    if (options.stop != null && options.stop <= (options.start || 0)) {
      throw localError('The end offset must be greater than the start offset.');
    }
    const workerCount = number(settings.workers, 'a worker count', 1, 1000000);
    const worker = number(settings.worker, 'a worker number', 1, workerCount);
    if (workerCount > 1) {
      options.worker_count = workerCount;
      options.worker_index = worker - 1;
    }
    return options;
  }
  function start(isResume) {
    if (isResume) {
      if (!data.scan) return;
      const settings = settingsPayload(data.resume, data.scan.examples.length);
      return submitJob('atlas_exact', {scan_id: data.scan.id, ...settings}, runSettings(data.resume));
    }
    const draft = data.draft;
    const name = draft.name.trim();
    const examples = draft.examples.map(row => ({prompt: row.prompt, target: row.target, group: row.group.trim()}));
    if (!name) throw localError('Enter an analysis name.');
    const missing = examples.findIndex(row => !row.group || !row.target.trim());
    if (missing >= 0) {
      openExamples(missing);
      throw localError('Add a behavior and target continuation to example {n}.', {n: missing + 1});
    }
    const options = settingsPayload(draft, examples.length, data.priority);
    return submitJob('atlas_exact', {
      name, examples, strategy: draft.strategy, precision: draft.precision,
      batch_size: draft.strategy === 'auto' ? number(draft.batch, 'a batch size', 1, 128) : 1,
      verify_every: number(draft.check, 'a cross-check interval'), ...options
    }, runSettings(draft));
  }
  function searchSaved() {
    if (!data.scan || busy()) return;
    const f = data.search, q = {
      scan_id: data.scan.id, query: f.query.trim(), source: f.source,
      epsilon: number(f.epsilon, 'a neutral tolerance', 0, Number.MAX_VALUE, false),
      layer: f.layer, tensor: f.tensor.trim(), limit: 32,
      min_effect: number(f.minimum, 'a minimum effect', 0, Number.MAX_VALUE, false),
      min_stability: number(f.stability, 'direction agreement', 0, 100, false) / 100,
      min_examples: number(f.minExamples, 'a minimum example count', 1, 128)
    };
    if (f.target) q.targets = [f.target];
    if (f.control) q.preserve = {[f.control]: number(f.ceiling, 'a control limit', 0, Number.MAX_VALUE, false)};
    if (f.direction !== 'any') q.direction = f.direction;
    const indices = examplesNumbers(f.examples, data.scan.examples.length);
    if (indices) q.example_indices = indices;
    data.submittedFilters = {...f};
    return submitJob('atlas_exact_search', q);
  }
  async function inspect(coordinate, moveFocus = true) {
    const current = data;
    if (!current.scan) return;
    const id = current.scan.id, serial = ++current.request;
    const owns = () => data === current && current.request === serial && current.scan?.id === id;
    current.targetAddress = {tensor: coordinate.tensor, indices: coordinate.indices.join(', ')};
    current.profileLoading = true;
    current.error = '';
    paint();
    try {
      const epsilon = number(current.search.epsilon, 'a neutral tolerance', 0, Number.MAX_VALUE, false);
      const params = new URLSearchParams({tensor: coordinate.tensor, indices: coordinate.indices.join(','), epsilon});
      const profile = await read(idPath(id) + '/profile?' + params, owns);
      if (profile && owns()) {
        current.profile = profile;
        current.profileTolerance = epsilon;
        paint();
        if (available() && moveFocus) focus('exact-profile-result');
      }
    } catch (error) {
      if (owns()) fail(error);
    } finally {
      if (owns()) {
        current.profileLoading = false;
        paint();
      }
    }
  }
  async function importExamples(file) {
    if (!file) return;
    const current = data;
    try {
      if (file.size > 4 * 1024 * 1024) throw localError('Choose an examples file smaller than 4 MB.');
      const raw = await file.text();
      let json;
      try { json = JSON.parse(raw); } catch {
        throw localError('The examples file contains invalid JSON.');
      }
      const rows = Array.isArray(json) ? json : json?.examples;
      if (!Array.isArray(rows) || rows.length < 1 || rows.length > maxExamples ||
          rows.some(row => !row || typeof row.prompt !== 'string' || row.prompt.length > 8192 ||
            typeof row.target !== 'string' || !row.target.trim() || row.target.length > 2048 ||
            typeof row.group !== 'string' || !row.group.trim() || row.group.length > 80)) {
        throw localError('Provide 1–128 examples with prompt, target and group fields.');
      }
      if (current !== data) return;
      current.draft.examples = editingExamples(rows);
      current.draft.preset = '';
      if (!current.draft.name) current.draft.name = (typeof json?.name === 'string' ? json.name : 'Imported examples').slice(0, 80);
      current.error = '';
      paint();
    } catch (error) {
      if (current === data) fail(error);
    }
  }
  function openExamples(index = null) {
    state.disclosures ||= {};
    const keys = ['exact-prompts'];
    if (index != null) keys.push('exact-prompt-' + index);
    for (const key of keys) {
      state.disclosures[key] = true;
      const details = document.querySelector('[data-disclosure="' + key + '"]');
      if (details) details.open = true;
    }
  }
  function click(control) {
    const key = control.dataset.exact, idx = Number(control.dataset.index);
    if (key === 'refresh') return loadLibrary();
    if (key === 'dismiss') data.error = '';
    if (key === 'clear-job') {
      data.job = null;
      data.notice = '';
    }
    if (key === 'reconnect' && data.job) return poll(data.job.id);
    if (key === 'pause' && active(data.job)) {
      const current = data, id = data.job.id;
      return api('/jobs/' + encodeURIComponent(id) + '/cancel', {}).then(job => {
        if (data === current && data.job?.id === id) accept(job);
      });
    }
    if (key === 'new') {
      data.compose = 'new';
      data.priority = [];
      data.draft.scope = 'pilot';
    }
    if (key === 'hide-plan') data.compose = '';
    if (key === 'continue' && data.scan) data.compose = 'resume';
    if (key === 'clear-filters' || key === 'use-preferred') {
      if (key === 'clear-filters') data.search = filters();
      else data.search.source = 'preferred';
      paint();
      return focus(key === 'clear-filters' ? 'exact-search-query' : 'exact-search-source');
    }
    if (key === 'edit-filters') {
      state.disclosures ||= {};
      state.disclosures['exact-search-filters'] = true;
      const details = document.querySelector('[data-disclosure="exact-search-filters"]');
      if (details) details.open = true;
      return focus('exact-search-control');
    }
    if (key === 'from-estimates' || key === 'from-estimate-draft') {
      const origin = key === 'from-estimates' ? context().scan : context().draft;
      if (origin?.examples.length) {
        data.draft.examples = editingExamples(origin.examples);
        data.draft.name = (origin.name ? origin.name + ' evidence' : 'Weight evidence').slice(0, 80);
        data.draft.preset = '';
        openExamples();
      }
    }
    if (key === 'add-example' && data.draft.examples.length < maxExamples) {
      data.draft.examples.push({...blank(), group: data.draft.examples.at(-1)?.group || ''});
      const next = data.draft.examples.length - 1;
      openExamples(next);
      paint();
      return focus('exact-example-' + next + '-prompt');
    }
    if (key === 'remove-example' && data.draft.examples.length > 1) {
      data.draft.examples.splice(idx, 1);
      const next = Math.min(idx, data.draft.examples.length - 1);
      openExamples(next);
      paint();
      return focus('exact-example-' + next + '-prompt');
    }
    if (key === 'open-hit') {
      const hit = data.result?.hits[idx];
      if (hit) return inspect(hit);
    }
    if (key === 'results-prev' || key === 'results-next') {
      data.resultPage = Math.max(0, data.resultPage + (key === 'results-prev' ? -1 : 1));
      paint();
      return focus('exact-hits-heading');
    }
    if (['measure-coordinate', 'measure-example', 'check-coordinate'].includes(key)) {
      if (!data.profile || !data.scan) return;
      const {tensor, indices} = data.profile;
      return submitJob('atlas_exact', {scan_id: data.scan.id, priority: [{tensor, indices}], only_priority: true,
        ...(key === 'check-coordinate' ? {verify_priority: true} : {}),
        ...(key === 'measure-example' ? {example_indices: [idx]} : {})});
    }
    if (key === 'studio' && data.profile) return openStudio(data.profile, data.scan.examples);
    if (key === 'open-weight' && data.profile) return openWeight(data.profile);
    paint();
    if (key === 'new' || key === 'continue') focus('exact-new-heading');
  }
  function keepInput(element) {
    const bucket = element.dataset.exactBucket, field = element.dataset.exactField;
    if (bucket && field) {
      data[bucket][field] = element.value;
      if (bucket === 'draft' || bucket === 'resume') updateBudget();
      if (bucket === 'search') updateSearchPreview();
    }
    const index = element.dataset.exactExample, part = element.dataset.exactPart;
    if (part) data.draft.examples[Number(index)][part] = element.value;
  }
  function bind() {
    if (!available()) return;
    if (data.scope !== checkedState()) reset();
    if (!data.booted && !data.loading) void loadLibrary();
    const main = document.getElementById('exact-workspace');
    if (!main) return;
    const disclosures = state.disclosures || {};
    if (!Object.hasOwn(disclosures, 'exact-prompts') && !data.draft.examples.some(row => row.target)) {
      const prompts = main.querySelector('[data-disclosure="exact-prompts"]');
      if (prompts) prompts.open = true;
    }
    if (data.draft.examples.length <= 2) {
      for (let i = 0; i < data.draft.examples.length; i++) {
        if (Object.hasOwn(disclosures, 'exact-prompt-' + i)) continue;
        const row = main.querySelector('[data-disclosure="exact-prompt-' + i + '"]');
        if (row) row.open = true;
      }
    }
    if (data.destination === 'search' && !data.loading && !data.scanLoading) {
      const target = data.scan ? 'exact-search-query' : 'exact-new-heading';
      if (document.getElementById(target)) {
        data.destination = '';
        focus(target);
      }
    }
  }
  document.addEventListener('click', event => {
    const control = event.target.closest?.('#exact-workspace [data-exact]');
    if (!control || control.disabled || !available()) return;
    event.preventDefault();
    const current = data;
    try {
      Promise.resolve(click(control)).catch(error => { if (data === current) fail(error); });
    } catch (error) {
      if (data === current) fail(error);
    }
  });
  document.addEventListener('input', event => {
    if (event.target.closest?.('#exact-workspace')) keepInput(event.target);
  });
  document.addEventListener('change', event => {
    const element = event.target;
    if (!element.closest?.('#exact-workspace')) return;
    keepInput(element);
    if (element.id === 'exact-scan' && element.value) void chooseScan(element.value);
    if (element.id === 'exact-import') void importExamples(element.files?.[0]);
    if (element.id === 'exact-preset' && element.value !== '') {
      const preset = data.inventory?.presets?.[Number(element.value)];
      if (!preset) return;
      data.draft.examples = editingExamples(preset.examples);
      data.draft.name ||= preset.name;
      paint();
    }
    if (element.id === 'exact-search-target' && data.search.target === data.search.control) {
      data.search.control = '';
      paint();
    }
    if (element.id === 'exact-strategy' && data.draft.strategy === 'full' && data.draft.scope === 'analytic') {
      data.draft.scope = 'pilot';
    }
    if (['exact-scope', 'exact-resume-scope', 'exact-search-control', 'exact-search-target', 'exact-strategy'].includes(element.id)) paint();
  });
  document.addEventListener('submit', event => {
    const id = event.target.id;
    if (!['exact-plan', 'exact-resume-plan', 'exact-search', 'exact-lookup'].includes(id)) return;
    event.preventDefault();
    const current = data;
    try {
      const operation = id === 'exact-search' ? searchSaved() :
        id === 'exact-lookup' ? inspect(readAddress(data.targetAddress.tensor, data.targetAddress.indices)) :
          start(id === 'exact-resume-plan');
      Promise.resolve(operation).catch(error => { if (data === current) fail(error); });
    } catch (error) {
      if (data === current) fail(error);
    }
  });
  window.addEventListener('pagehide', () => clearTimeout(timer));
  window.addEventListener('pageshow', event => {
    if (event.persisted && active(data.job)) enqueuePoll(data.job.id, 0);
  });
  return {reset, prepare, view, bind};
};
