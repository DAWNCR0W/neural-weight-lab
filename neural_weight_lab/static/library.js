/* Download a pinned model snapshot, then open, convert, or manage the local copy. */
window.NWLLibrary = function ({api, state, esc, icon, render, toast, openModel, loadModels, convertModel}) {
  const t = window.NWLI18n?.translator('library') ?? ((key, values) => {
    if (!values) return key;
    return key.replace(/\{(\w+)\}/g, (token, name) => values[name] ?? token);
  });
  const text = (key, values) => esc(t(key, values));
  const locale = () => window.NWLI18n?.locale || 'en';
  const $ = id => document.getElementById('library-' + id);
  const list = items => Array.isArray(items) ? items : [];
  const status = {queued: 'Queued', running: 'Downloading', succeeded: 'Ready', failed: 'Failed', cancelled: 'Cancelled'};
  const active = job => job?.status === 'queued' || job?.status === 'running';
  const button = (key, label, attributes = '', style = '') =>
    '<button type="button" data-library="' + key + '" class="' + style + '" ' + attributes + '>' + label + '</button>';
  const available = () => state.tab === 'library';
  const modelsDir = () => String(state.server?.models_dir ?? '');
  const scope = () => modelsDir() + '/' + String(state.server?.session_id ?? '');
  const disabled = expression => expression ? 'disabled' : '';
  let d, token = '', timer, visible = false;

  function reset() {
    clearTimeout(timer);
    token = '';
    const saved = d?.directory === modelsDir() ? d : null;
    d = {
      scope: scope(), directory: modelsDir(), pane: saved?.pane ?? (list(state.models).length ? 'local' : 'hub'),
      query: saved?.query ?? '', searchedQuery: saved?.publicResults ? saved.searchedQuery : '',
      matches: saved?.publicResults ? saved.matches : [], searchPending: false,
      hasSearched: Boolean(saved?.publicResults && saved.hasSearched), publicResults: Boolean(saved?.publicResults),
      searchSeq: 0, searchError: '',
      repo: '', revision: 'main', gguf: '', plan: null, planPending: false, planSeq: 0, planError: '', tokenRevision: 0,
      local: [], localPath: saved?.localPath ?? '', localQuery: saved?.localQuery ?? '', revealLocal: '',
      localFormat: saved?.localFormat ?? '', localPending: false, localError: '', confirmTrash: '', openPending: false,
      jobs: [], jobsPending: false, jobsError: '', jobsVersion: 0, focusedJob: '', operations: new Set(), initialized: false,
    };
  }
  function ensure() {
    if (!d || d.scope !== scope()) reset();
  }
  function safeError(error) {
    const message = String(error?.rawMessage || error?.message || error || '');
    const masked = token ? message.replaceAll(token, '[redacted]') : message;
    return masked.replace(/\bBearer\s+[\w.-]+/gi, 'Bearer [redacted]').replace(/\bhf_[a-zA-Z0-9_-]+\b/g, '[redacted]');
  }
  function auth() {
    return token ? {'X-HF-Token': token} : {};
  }
  function paint(focus = '') {
    if (!available()) return;
    render();
    if (focus) $(focus)?.focus();
  }
  const heading = id => 'id="library-' + id + '" tabindex="-1"';
  const path = value => esc(String(value ?? ''));
  const count = number => new Intl.NumberFormat(locale()).format(number || 0);
  function bytes(value) {
    if (!Number.isFinite(value) || value < 0) return t('Unknown size');
    let n = value;
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
    let unit = 0;
    while (n >= 1024 && unit < units.length - 1) {
      n /= 1024;
      unit += 1;
    }
    return new Intl.NumberFormat(locale(), {maximumFractionDigits: unit ? 2 : 0}).format(n) + ' ' + units[unit];
  }
  function repoLink(repo, label) {
    return '<a href="https://huggingface.co/' + path(String(repo).split('/').map(encodeURIComponent).join('/')) +
      '" target="_blank" rel="noopener noreferrer">' + text(label) + '</a>';
  }
  function flag(model) {
    return (model.private ? '<span class="badge neutral">' + text('Private') + '</span>' : '') +
      (model.gated ? '<span class="badge warn">' + text('Gated') + '</span>' : '');
  }
  function notice(message) {
    if (!message) return '';
    const managed = /^The managed (.+) directory is (unavailable or is a symbolic link|a symbolic link)\.$/.exec(message);
    const localized = managed ? t('The managed {name} directory is ' + managed[2] + '.', {name: managed[1]}) : t(message);
    return '<p class="library-error callout warning" role="alert">' + esc(localized) + '</p>';
  }
  function progress(max, position, label) {
    return '<progress aria-label="' + text(label) + '"' +
      (Number.isFinite(max) && max > 0 ? ' max="' + max + '" value="' + Math.min(max, Math.max(0, position || 0)) + '"' : '') +
      '></progress>';
  }
  function authPanel() {
    return '<details class="library-disclosure" id="library-auth" data-disclosure="library-token">' +
      '<summary>' + text('Access token') + (token ? ' <span class="badge neutral">' + text('Token set for this page') + '</span>' : '') + '</summary>' +
      '<div class="library-form-row"><label for="library-token">' + text('Hugging Face access token') +
      '<input id="library-token" type="password" autocomplete="off" spellcheck="false" maxlength="1024" aria-describedby="library-token-hint"></label>' +
      button('clear-token', text('Clear token'), disabled(!token), 'small ghost') + '</div>' +
      '<p class="caption" id="library-token-hint">' + text('Only required for private or gated models. Kept in memory until you clear it or switch checkpoints.') +
      '</p></details>';
  }
  function hubPane() {
    return '<section class="panel library-section" aria-labelledby="library-hub-heading">' +
      '<div><h2 ' + heading('hub-heading') + '>' + text('Find a Hugging Face model') + '</h2>' +
      '<p class="caption">' + text('Search by model name or paste a repository ID.') + '</p></div>' +
      '<form id="library-search" class="library-form-row"><label for="library-query">' + text('Model name or repository ID') +
      '<input id="library-query" type="search" maxlength="160" placeholder="Qwen2.5, SmolLM2, Llama" value="' + esc(d.query) +
      '" autocomplete="off" spellcheck="false"></label><button class="primary" type="submit" ' + disabled(d.searchPending) + '>' +
      icon('search') + text('Search Hub') + '</button>' +
      button('popular', text('Browse popular models'), disabled(d.searchPending), 'small ghost') + '</form>' + authPanel() +
      '<details class="library-disclosure" id="library-direct-panel" data-disclosure="library-direct-repo"><summary>' +
      text('Review a repository directly') + '</summary><form id="library-review" class="library-form-row">' +
      '<label for="library-repo">' + text('Repository ID') + '<input id="library-repo" value="' + esc(d.repo) +
      '" placeholder="Qwen/Qwen2.5-0.5B-Instruct" maxlength="255" required autocomplete="off" spellcheck="false"></label>' +
      '<label for="library-revision">' + text('Revision') + '<input id="library-revision" value="' + esc(d.revision) +
      '" placeholder="main" maxlength="128" autocomplete="off" spellcheck="false"></label>' +
      '<button type="submit" ' + disabled(d.planPending) + '>' + text('Review download') + '</button></form></details>' +
      notice(d.searchError) + notice(d.planError) +
      (d.planPending ? '<p class="caption" role="status">' + text('Checking repository files…') + '</p>' : '') +
      renderPlan() + searchResults() + '</section>';
  }
  function searchResults() {
    if (d.searchPending && !d.hasSearched)
      return '<p class="caption" role="status">' + text('Searching Hugging Face…') + '</p>';
    if (!d.hasSearched) return '';
    const description = d.searchedQuery
      ? text('{n} results for {query}', {n: count(d.matches.length), query: d.searchedQuery})
      : text('{n} models', {n: count(d.matches.length)});
    return '<div class="library-results" aria-busy="' + d.searchPending + '"><div class="library-results-heading">' +
      '<h3 ' + heading('results-heading') + '>' + text(d.searchedQuery ? 'Search results' : 'Popular models') + '</h3>' +
      '<p class="caption" role="status">' + description + '</p></div>' +
      (!d.matches.length ? '<p class="caption">' + text('No models matched. Search by publisher or repository name.') +
        '</p>' + button('focus-search', text('Edit search'), '', 'small') : '<ul class="library-list">' +
      d.matches.map((model, i) => '<li class="library-model-row"><div><strong>' + path(model.id) + '</strong>' +
        '<div class="library-meta">' + flag(model) + (model.pipeline_tag ? '<span>' + esc(model.pipeline_tag) + '</span>' : '') +
        (Number.isFinite(model.downloads) ? '<span>' + text('{n} downloads', {n: count(model.downloads)}) + '</span>' : '') +
        (Number.isFinite(model.likes) ? '<span>' + text('{n} likes', {n: count(model.likes)}) + '</span>' : '') + '</div></div>' +
        button('review', text('Review files'), 'data-index="' + i + '" data-repo="' + path(model.id) + '" aria-label="' +
          text('Review files {repo}', {repo: model.id}) + '" ' + disabled(d.planPending || d.operations.has('download')), 'small') +
        '</li>').join('') + '</ul>') + '</div>';
  }
  function renderPlan() {
    const plan = d.plan;
    if (!plan) return '';
    const hasGGUF = list(plan.gguf_files).length > 0, isGGUF = plan.kind === 'gguf';
    const downloading = d.jobs.some(j => j.destination === plan.destination && active(j));
    const busy = d.planPending || downloading || d.operations.has('download');
    const options = ['<option value="">' + text('Automatic') + '</option>', ...list(plan.gguf_files).map(file =>
      '<option value="' + path(file.path) + '"' + (d.gguf === file.path ? ' selected' : '') + '>' +
      path(file.path) + (file.bytes != null ? ' (' + esc(bytes(file.bytes)) + ')' : '') + '</option>')];
    const metadata = '<dl class="library-facts">' +
      '<div><dt>' + text(plan.unknown_sizes ? 'Known size' : 'Download size') + '</dt><dd>' + esc(bytes(plan.bytes)) + '</dd></div>' +
      '<div><dt>' + text('Free disk space') + '</dt><dd>' + esc(bytes(plan.free_bytes)) + '</dd></div>' +
      (plan.commit ? '<div class="library-commit"><dt>' + text('Commit') + '</dt><dd><code><bdi>' +
        path(plan.commit) + '</bdi></code></dd></div>' : '') +
      (plan.destination ? '<div class="library-destination"><dt>' + text('Destination') + '</dt><dd><code>' + path(plan.destination) +
        '</code></dd></div>' : '') + '</dl>';
    return '<div class="library-plan" id="library-plan" tabindex="-1" aria-labelledby="library-plan-heading">' +
      '<div class="library-heading"><div><h3 ' + heading('plan-heading') + '>' + text('Download review') + '</h3>' +
      '<p class="library-id"><bdi>' + path(plan.repo_id) + '</bdi></p>' +
      '<div class="library-meta">' + flag(plan) + (plan.kind ? '<span class="badge accent">' + (isGGUF ? 'GGUF' : 'SafeTensors') +
        '</span>' : '') + repoLink(plan.repo_id, 'Repository on Hugging Face') + '</div></div>' +
      button('close-plan', text('Close review'), disabled(d.planPending || d.operations.has('download')), 'small ghost') + '</div>' +
      metadata +
      (plan.unknown_sizes ? '<p class="caption">' + text('includes files with unknown size') + '</p>' : '') +
      (plan.installed ? '<p class="caption">' + text('This checkpoint is already in the local library.') + '</p>' : '') +
      (plan.in_trash ? '<p class="caption">' + text('This checkpoint is in the trash. Restore it from your local library.') + '</p>' : '') +
      (plan.requires_token && !token ? '<p class="caption">' + text('Request repository access on Hugging Face, then set a read token and review the files again.') + '</p>' : '') +
      (isGGUF ? '<p class="caption">' + text('This GGUF file can be stored locally. Native analysis requires a supported SafeTensors checkpoint.') + '</p>' : '') +
      (plan.reason && !plan.ready ? notice(safeError(plan.reason)) : '') +
      (planStale() ? '<p class="caption">' + text('Review the files again after changing download settings.') + '</p>' : '') +
      '<details class="library-disclosure" id="library-plan-options" data-disclosure="library-plan-options"><summary>' +
      text('Change revision or file') + '</summary>' +
      '<form id="library-plan-update" class="library-form-row"><label for="library-plan-revision">' + text('Revision') +
      '<input id="library-plan-revision" value="' + esc(d.revision) + '" placeholder="main" maxlength="128" autocomplete="off" spellcheck="false"></label>' +
      (hasGGUF ? '<label for="library-gguf">' + text('Select a GGUF file') + '<select id="library-gguf">' + options.join('') + '</select></label>' : '') +
      '<button type="submit" ' + disabled(busy) + '>' + text('Review files') + '</button></form></details>' +
      (plan.files?.length ? '<details class="library-disclosure library-plan-files" data-disclosure="library-plan-files"><summary>' +
      text('Files to download') + ' (' + count(plan.files.length) + ')</summary><ul class="library-files">' +
      list(plan.files).map(file => '<li><code>' + path(file.path) + '</code><span>' + esc(bytes(file.bytes)) + '</span></li>').join('') +
      '</ul></details>' : '') +
      '<div class="library-actions">' + (plan.installed || plan.in_trash
        ? button('show-plan-local', text('Open local library'), '', 'primary')
        : button('download', icon('down') + text(isGGUF ? 'Download GGUF file' : 'Download checkpoint'),
          disabled(!plan.ready || busy || planStale()), 'primary')) + '</div></div>';
  }
  function localModels() {
    const managed = list(d.local).filter(item => !item.trashed);
    const managedPaths = new Set(managed.flatMap(record => [record.path, conversionPath(record)]).map(path => path.replaceAll('\\', '/')));
    const unmanaged = list(state.models).filter(record => !managedPaths.has(record.path.replaceAll('\\', '/'))).map(record => ({
      ...record, kind: record.kind || (/\.gguf$/i.test(record.path) ? 'gguf' : 'safetensors')
    }));
    return [...managed.map(record => ({...record, managed: true})), ...unmanaged]
      .sort((a, b) => Number(isInUse(b)) - Number(isInUse(a)));
  }
  function isInUse(model) {
    const source = state.server?.model?.source?.replaceAll('\\', '/');
    if (!source) return false;
    const directory = modelsDir().replaceAll('\\', '/').replace(/\/$/, '');
    const absolutePath = directory + '/' + model.path.replaceAll('\\', '/');
    return source === absolutePath || source.startsWith(absolutePath + '/');
  }
  function localMatches(models) {
    const query = d.localQuery.trim().toLowerCase();
    return models.filter(row => {
      if (row.path === d.revealLocal) return true;
      if (d.localFormat && row.kind !== d.localFormat) return false;
      return !query || [row.repo_id, row.name, row.path, row.gguf_file]
        .some(value => String(value ?? '').toLowerCase().includes(query));
    });
  }
  function localResults(models = localModels()) {
    const found = localMatches(models);
    if (!models.length) {
      return d.localPending ? '' : '<div class="library-empty"><h3>' + text('No checkpoints yet') +
        '</h3><p class="caption">' + text('Download a model, use the demo, or open your own model below.') +
        '</p>' + button('hub', text('Find and download'), '', 'small') + '</div>';
    }
    return '<p class="caption library-result-count" role="status">' +
      text('{shown} of {total} models', {shown: count(found.length), total: count(models.length)}) + '</p>' +
      (found.length ? '<ul class="library-list">' + found.map(localRow).join('') + '</ul>' :
        '<div class="library-empty"><p>' + text('No local models match these filters.') + '</p>' +
        button('clear-local-filter', text('Clear filters'), '', 'small') + '</div>');
  }
  function localFilters(models) {
    if (!models.length) return '';
    return '<div class="library-form-row library-filter">' +
      '<label for="library-local-filter">' + text('Filter local models') + '<input type="search" id="library-local-filter" ' +
      'placeholder="' + text('Name or path') + '" autocomplete="off" value="' + path(d.localQuery) + '"></label>' +
      '<label for="library-local-format">' + text('Format') + '<select id="library-local-format">' +
      [['', text('All formats')], ['safetensors', 'SafeTensors'], ['gguf', 'GGUF']].map(([value, label]) =>
        '<option value="' + value + '"' + (value === d.localFormat ? ' selected' : '') + '>' + label + '</option>').join('') +
      '</select></label></div>';
  }
  function refreshLocalResults() {
    const results = $('local-results');
    if (!results) return;
    state.disclosures ||= {};
    for (const disclosure of results.querySelectorAll('details[data-disclosure]')) {
      state.disclosures[disclosure.dataset.disclosure] = disclosure.open;
    }
    results.innerHTML = localResults();
    for (const disclosure of results.querySelectorAll('details[data-disclosure]')) {
      disclosure.open = Boolean(state.disclosures[disclosure.dataset.disclosure]);
    }
  }
  function localPane() {
    const models = localModels(), trashed = list(d.local).filter(item => item.trashed);
    return '<section class="panel library-section" aria-labelledby="library-local-heading">' +
      '<div class="library-heading"><h2 ' + heading('local-heading') + '>' + text('On this machine') + '</h2>' +
      '<div class="library-actions">' + button('focus-path', icon('folder') + text('Open a local path'), '', 'small') +
      button('refresh-local', icon('refresh') + text('Refresh'), disabled(d.localPending), 'small ghost') + '</div></div>' +
      notice(d.localError) +
      (d.localPending ? '<p class="caption" role="status">' + text('Loading local models…') + '</p>' : '') +
      localFilters(models) + '<div id="library-local-results">' + localResults(models) + '</div>' +
      (trashed.length ? '<details class="library-disclosure" id="library-trash" data-disclosure="library-trash">' +
      '<summary>' + text('Recently removed') + ' (' + count(trashed.length) + ')</summary>' +
      '<p class="caption">' + text('Trash keeps the checkpoint files so they can be restored.') + '</p><ul class="library-list">' +
      trashed.map(item => '<li class="library-model-row"><div><strong>' + esc(item.repo_id || item.path) + '</strong>' +
      '<p class="caption">' + path(item.path) + '</p></div>' +
      button('restore', text('Restore'), 'data-id="' + path(item.trash_id) + '" ' + disabled(d.operations.has('restore:' + item.trash_id)), 'small') +
      '</li>').join('') + '</ul></details>' : '') +
      '<div class="library-open"><h3>' + text('Open a local path') + '</h3><p class="caption">' +
      text('Enter a path under the models directory. Open a SafeTensors checkpoint or choose a GGUF file to convert.') +
      (state.server?.models_dir ? ' <code>' + path(state.server.models_dir) + '</code>' : '') + '</p>' +
      '<form id="library-open-path" class="library-form-row"><label for="library-local-path">' + text('Relative model path') +
      '<input id="library-local-path" value="' + path(d.localPath) + '" maxlength="1024" placeholder="publisher/checkpoint" required></label>' +
      '<button type="submit" id="library-open-path-button" class="primary" ' + disabled(d.openPending) + '>' +
      icon('folder') + text('Open checkpoint') + '</button>' +
      (typeof convertModel === 'function' ? button('convert-path', text('Convert format'), 'id="library-convert-path-button"', 'small ghost') : '') +
      '</form>' + (d.openPending ? '<p class="caption" role="status">' + text('Opening checkpoint…') + '</p>' : '') + '</div></section>';
  }
  function openPath(model) {
    return model?.kind === 'gguf' ? '' : model?.path || '';
  }
  function localRow(model, index) {
    const isGGUF = model.kind === 'gguf';
    const inUse = isInUse(model);
    const converting = typeof convertModel === 'function';
    const title = model.repo_id || model.name || model.path;
    const location = conversionPath(model), target = 'data-index="' + index + '" data-path="' + path(model.path) + '"';
    return '<li class="library-model-row' + (inUse ? ' library-in-use' : '') + '"><div class="library-row-body"><strong><bdi>' +
      path(title) + '</bdi></strong>' +
      (isGGUF && model.gguf_file ? '<code><bdi>' + path(model.gguf_file) + '</bdi></code>' : '') +
      '<div class="library-meta"><span>' + text(model.managed ? 'Managed download' : 'Local checkpoint') + '</span><span>' +
      (isGGUF ? 'GGUF' : 'SafeTensors') + '</span>' +
      (Number.isFinite(model.bytes) ? '<span>' + esc(bytes(model.bytes)) + '</span>' : '') +
      (inUse ? '<span class="badge accent">' + text('In use') + '</span>' : '') + '</div>' +
      (location !== title || model.commit ? '<details class="library-location" data-disclosure="library-location-' + path(model.path) +
        '"><summary>' + text('Local file location') + '</summary><code><bdi>' + path(location) + '</bdi></code>' +
        (model.commit ? '<span class="caption">' + text('Commit') + '</span><code><bdi>' + path(model.commit) + '</bdi></code>' : '') +
        '</details>' : '') + '</div>' +
      '<div class="library-actions">' + (openPath(model) ? button('open', text('Open'), target + ' ' + disabled(d.openPending), 'small') : '') +
      (converting ? button('convert', text(isGGUF ? 'Convert GGUF' : 'Convert format'), target, isGGUF ? 'small' : 'small ghost') : '') +
      (model.managed ? button('trash', text('Move to trash'), target + ' ' + disabled(d.operations.has('trash:' + model.path) || inUse) +
        (inUse ? ' title="' + text('Close or switch models before moving this checkpoint to trash.') + '"' : ''), 'small ghost') : '') +
      '</div>' + (d.confirmTrash === model.path ? '<div class="library-trash-confirm" role="group" aria-labelledby="library-trash-warning">' +
      '<p id="library-trash-warning">' + text('Move this downloaded checkpoint to the library trash? It can be restored later.') + '</p>' +
      '<strong><bdi>' + path(title) + '</bdi></strong>' +
      '<div class="library-actions">' +
      button('confirm-trash', text('Move to trash'), 'id="library-confirm-trash" ' + target + ' ' + disabled(d.operations.has('trash:' + model.path)), 'small') +
      button('dismiss-trash', text('Close review'), '', 'small ghost') + '</div></div>' : '') + '</li>';
  }
  function transfers() {
    const current = d.jobs.filter(job => active(job) || job.id === d.focusedJob);
    if (!current.length && !d.jobsError) return '';
    return '<section class="panel library-section library-transfers" id="library-active-transfers" aria-labelledby="library-jobs-heading">' +
      '<div class="library-heading"><h2 ' + heading('jobs-heading') + '>' + text('Downloads') + '</h2>' +
      '<div class="library-actions">' +
      button('refresh-jobs', icon('refresh') + text('Refresh'), 'id="library-refresh-jobs" ' + disabled(d.jobsPending), 'small ghost') +
      (d.focusedJob && current.some(job => job.id === d.focusedJob && !active(job)) ?
        button('hide-transfer', text('Hide status'), '', 'small ghost') : '') + '</div></div>' +
      notice(d.jobsError) + '<ul class="library-list">' + current.map(transfer).join('') + '</ul></section>';
  }
  function history() {
    const previous = d.jobs.filter(job => !active(job) && job.id !== d.focusedJob);
    return previous.length ? '<details class="panel library-section library-transfers" data-disclosure="library-history">' +
      '<summary>' + text('Download history') + ' (' + count(previous.length) + ')</summary><ul class="library-list">' +
      previous.map(transfer).join('') + '</ul></details>' : '';
  }
  function transfer(job) {
    const isActive = active(job), cancelled = job.cancel_requested && isActive;
    const finished = job.status === 'succeeded', bytesKnown = Number.isFinite(job.bytes_total) && job.bytes_total > 0;
    const model = list(d.local).find(row => row.path === job.destination && !row.trashed);
    return '<li class="library-transfer" data-library-job="' + path(job.id) + '"><div class="library-heading"><div><strong><bdi>' +
      path(job.repo_id) + '</bdi></strong>' +
      '<div class="library-meta"><span class="badge ' + (finished ? 'accent' : job.status === 'failed' ? 'warn' : 'neutral') + '">' +
      text(cancelled ? 'Waiting to cancel' : status[job.status] || 'Queued') + '</span>' +
      (job.files_total ? '<span data-library-files>' + esc(fileProgress(job)) + '</span>' : '') + '</div></div>' +
      '<div class="library-actions">' +
      (isActive ? button('cancel', text('Cancel download'), 'data-id="' + path(job.id) +
      '" ' + disabled(cancelled || d.operations.has('cancel:' + job.id)), 'small') :
      finished ? button('local', text('Show local models'), '', 'small') : '') +
      (!isActive && !finished ? button('review-job', text('Review files'), 'data-id="' + path(job.id) + '"', 'small ghost') : '') +
      (finished && model && openPath(model) ? button('open-download', text('Open checkpoint'), 'data-id="' + path(job.id) + '" ' +
        disabled(d.openPending), 'small ghost') : '') + '</div></div>' +
      (isActive ? progress(bytesKnown ? job.bytes_total : job.files_total, bytesKnown ? job.bytes_done : job.files_done, 'Download activity') +
        '<div class="library-transfer-summary"><span data-library-bytes>' + esc(byteProgress(job)) +
        '</span><code class="library-current-file" ' + (job.current_file ? '' : 'hidden') + '><bdi>' +
        path(job.current_file) + '</bdi></code></div>' : '') +
      (cancelled ? '<p class="caption">' + text('Waiting for the server to confirm cancellation.') + '</p>' : '') +
      (job.error && job.status === 'failed' ? notice(safeError(job.error)) : '') +
      (job.status === 'cancelled' ? '<p class="caption">' + text('Download stopped. Review the files before trying again.') + '</p>' : '') +
      '</li>';
  }
  function fileProgress(job) {
    return t('{done} / {total} files', {done: count(job.files_done), total: count(job.files_total)});
  }
  function byteProgress(job) {
    return bytes(job.bytes_done) + (job.bytes_total > 0 ? ' / ' + bytes(job.bytes_total) : '');
  }
  function syncTransfers() {
    const refresh = $('refresh-jobs');
    if (refresh) refresh.disabled = false;
    for (const row of document.querySelectorAll?.('#library-active-transfers [data-library-job]') || []) {
      const job = d.jobs.find(item => item.id === row.dataset.libraryJob);
      if (!job) continue;
      const files = row.querySelector('[data-library-files]');
      if (files) files.textContent = fileProgress(job);
      const size = row.querySelector('[data-library-bytes]');
      if (size) size.textContent = byteProgress(job);
      const current = row.querySelector('.library-current-file');
      if (current) {
        current.hidden = !job.current_file;
        current.querySelector('bdi').textContent = job.current_file || '';
      }
      const meter = row.querySelector('progress');
      if (meter && meter.hasAttribute('max')) meter.value = job.bytes_total > 0 ? job.bytes_done : job.files_done;
    }
  }
  function view() {
    ensure();
    const activity = transfers();
    return '<div id="library-root" class="model-library" lang="' + esc(locale()) + '">' +
      '<div class="library-heading"><div><h1 ' + heading('heading') + '>' + text('Model library') + '</h1>' +
      '<p class="caption">' + text('Find a model on Hugging Face or open a checkpoint from this computer.') + '</p></div>' +
      '<div class="library-actions"><button type="button" class="small" data-action="demo">' +
      icon('play') + text('Open demo') + '</button></div></div>' +
      '<nav class="library-mode" aria-label="' + text('Model sources') + '">' +
      button('hub', icon('search') + text('Find and download'), 'id="library-hub" aria-pressed="' + (d.pane === 'hub') + '"') +
      button('local', icon('folder') + text('On this machine'), 'id="library-local" aria-pressed="' + (d.pane === 'local') + '"') +
      (activity ? button('focus-downloads', icon('down') + text('View downloads'), 'aria-controls="library-active-transfers"', 'ghost') : '') +
      '</nav><div class="library-workspace' + (activity ? ' library-has-transfers' : '') + '">' +
      '<div class="library-main-pane">' + (d.pane === 'hub' ? hubPane() : localPane()) + '</div>' + activity + '</div>' + history() + '</div>';
  }

  function repository(value) {
    let repo = value.trim();
    if (/^https?:/i.test(repo)) {
      const url = new URL(repo);
      if (url.protocol !== 'https:' || url.host !== 'huggingface.co' || url.username || url.password) {
        throw new Error('Enter a Hugging Face repository ID such as Qwen/Qwen2.5-0.5B-Instruct.');
      }
      repo = url.pathname.split('/').filter(Boolean).slice(0, 2).map(decodeURIComponent).join('/');
    }
    if (!/^[a-z\d][a-z\d._-]*\/[a-z\d][a-z\d._-]*$/i.test(repo) || repo.length > 192 ||
        repo.includes('..') || repo.includes('--') || repo.endsWith('.git')) {
      throw new Error('Enter a Hugging Face repository ID such as Qwen/Qwen2.5-0.5B-Instruct.');
    }
    return repo;
  }
  function asRepository(query) {
    try { return repository(query); }
    catch { return ''; }
  }
  async function search(query = d.query.trim()) {
    if (d.searchPending) return;
    const current = d, serial = ++current.searchSeq;
    const owns = () => current === d && current.searchSeq === serial;
    const exactRepo = query ? asRepository(query) : '';
    if (exactRepo) {
      // A direct ID works even if Hub search does not include the repository.
      return review(exactRepo, 'main');
    }
    current.searchPending = true;
    current.searchError = '';
    const headers = auth();
    paint();
    try {
      const params = new URLSearchParams({q: query, limit: '20'});
      const response = await api('/hub/search?' + params, undefined, headers);
      if (!owns()) return;
      current.matches = list(response.models);
      current.searchedQuery = query;
      current.hasSearched = true;
      current.publicResults = !headers['X-HF-Token'] && current.matches.every(model => !model.private);
    } catch (error) {
      if (owns()) current.searchError = safeError(error);
    } finally {
      if (owns()) {
        current.searchPending = false;
        if (current.pane === 'hub') paint(!current.searchError ? 'results-heading' : '');
      }
    }
  }
  function planStale() {
    return Boolean(d.plan && (d.planToken !== d.tokenRevision || (d.planRevision !== (d.revision.trim() || 'main')) ||
      d.planFile !== d.gguf));
  }
  async function review(repo, revision, gguf = '') {
    const current = d, serial = ++current.planSeq;
    const owns = () => current === d && current.planSeq === serial;
    current.pane = 'hub';
    current.repo = repo;
    current.revision = revision.trim() || 'main';
    current.gguf = gguf;
    current.planPending = true;
    current.planError = '';
    const credentials = current.tokenRevision;
    const requested = current.revision;
    paint();
    try {
      const result = await api('/hub/plan', {repo_id: repo, revision: requested, ...(gguf ? {gguf_file: gguf} : {})}, auth());
      if (!owns()) return;
      current.plan = result;
      current.planToken = credentials;
      current.planRevision = requested;
      current.planFile = gguf;
      if (!result.ready && !gguf && result.gguf_files?.length) reveal('library-plan-options');
      if (result.requires_token && !token) reveal('library-token');
    } catch (error) {
      if (!owns()) return;
      current.planError = safeError(error);
      current.plan = null;
      reveal('library-direct-repo');
    } finally {
      if (owns()) {
        current.planPending = false;
        if (current.pane === 'hub') paint(!current.planError ? 'plan-heading' : '');
      }
    }
  }
  function nextPoll(delay = 1500) {
    clearTimeout(timer);
    if (available() && d.jobs.some(active) && !document.hidden) timer = setTimeout(() => void refreshJobs(), delay);
  }
  function mergeJob(job) {
    if (job?.id) {
      d.jobsVersion += 1;
      d.jobs = [job, ...d.jobs.filter(row => row.id !== job.id)];
    }
  }
  async function refreshJobs() {
    const current = d;
    if (current.jobsPending) return;
    current.jobsPending = true;
    const version = current.jobsVersion;
    let changed = false;
    try {
      const response = await api('/hub/jobs');
      if (d !== current || current.jobsVersion !== version) return;
      const jobs = list(response.jobs);
      const structure = rows => JSON.stringify(rows.map(job =>
        [job.id, job.status, job.cancel_requested, job.error, job.files_total, job.bytes_total]));
      changed = Boolean(current.jobsError) || structure(jobs) !== structure(current.jobs);
      const newlyFinished = jobs.some(row => row.status === 'succeeded' &&
        !current.jobs.some(previous => previous.id === row.id && previous.status === 'succeeded'));
      const activeBye = jobs.some(row => !active(row) && current.jobs.some(previous => previous.id === row.id && active(previous)));
      current.jobs = jobs;
      current.jobsError = '';
      if (newlyFinished) void refreshLocal({showBusy: false});
      if (activeBye && current.plan) {
        const installed = jobs.some(row => row.destination === current.plan.destination && row.status === 'succeeded');
        if (installed) current.plan = {...current.plan, installed: true, ready: false};
      }
    } catch (error) {
      if (d === current) {
        const message = safeError(error) || 'Download monitoring is temporarily unavailable. Refresh downloads to reconnect.';
        changed = message !== current.jobsError;
        current.jobsError = message;
      }
    } finally {
      if (d === current) {
        current.jobsPending = false;
        if (changed) paint();
        else if (available()) syncTransfers();
        nextPoll(current.jobsError ? 6500 : 1500);
      }
    }
  }
  async function refreshLocal({showBusy = true} = {}) {
    const current = d;
    if (current.localPending) return;
    current.localPending = true;
    if (showBusy) {
      current.localError = '';
      paint();
    }
    const [inventory, modelList] = await Promise.allSettled([api('/hub/library'), loadModels()]);
    if (d !== current) return;
    current.localPending = false;
    if (inventory.status === 'fulfilled') {
      current.local = list(inventory.value.models);
      if (current.plan?.destination) {
        const file = current.local.find(row => row.path === current.plan.destination || row.original_path === current.plan.destination);
        if (file) current.plan = {...current.plan, installed: !file.trashed, in_trash: Boolean(file.trashed), ready: false};
      }
    }
    const failure = [inventory, modelList].find(result => result.status === 'rejected');
    if (failure) current.localError = safeError(failure.reason);
    paint();
  }
  async function operation(key, errorField, request, onSuccess) {
    const current = d;
    if (current.operations.has(key)) return;
    current.operations.add(key);
    current[errorField] = '';
    paint();
    try {
      const answer = await request();
      if (current === d) await onSuccess(answer);
    } catch (error) {
      if (current === d) current[errorField] = safeError(error);
    } finally {
      if (current === d) {
        current.operations.delete(key);
        paint();
      }
    }
  }
  function download() {
    if (!d.plan?.ready || d.planPending || planStale()) return;
    const plan = d.plan;
    return operation('download', 'planError', () => api('/hub/download', {plan_id: plan.plan_id}, auth()), response => {
      mergeJob(response.job);
      d.focusedJob = response.job?.id || '';
      nextPoll(100);
      paint('jobs-heading');
    });
  }
  function cancel(id) {
    const job = d.jobs.find(row => row.id === id);
    if (!active(job) || job.cancel_requested) return;
    return operation('cancel:' + id, 'jobsError', () => api('/hub/jobs/' + encodeURIComponent(id) + '/cancel', {}), response => {
      mergeJob(response.job);
      nextPoll(100);
    });
  }
  function relativeInput(value) {
    let relative = value.trim().replaceAll('\\', '/');
    const base = String(state.server?.models_dir || '').replaceAll('\\', '/').replace(/\/+$/, '');
    if (base && relative.startsWith(base + '/')) relative = relative.slice(base.length + 1);
    else if (base && relative === base) relative = '.';
    if (!relative || relative.startsWith('/') || /^[A-Za-z]:/.test(relative) || relative.split('/').includes('..')) {
      throw new Error('Pass a relative checkpoint path without parent-directory steps.');
    }
    return relative;
  }
  async function openLocal(value) {
    if (d.openPending || state.busy) return;
    const current = d;
    const target = relativeInput(value);
    if (/\.gguf$/i.test(target) && typeof convertModel === 'function') {
      return routeConversion(target);
    }
    current.openPending = true;
    current.localError = '';
    paint();
    try {
      await openModel(target);
    } catch (error) {
      if (current === d) current.localError = safeError(error);
    } finally {
      if (current === d) {
        current.openPending = false;
        paint();
      }
    }
  }
  function routeConversion(value) {
    if (typeof convertModel === 'function') return convertModel(relativeInput(value));
  }
  function selectPane(pane) {
    const changed = d.pane !== pane;
    d.pane = pane;
    d.confirmTrash = '';
    paint(changed ? (pane === 'hub' ? 'hub-heading' : 'local-heading') : '');

    if (pane === 'local') return refreshLocal();
  }
  async function showPlanLocal() {
    if (!d.plan?.destination) return selectPane('local');
    const current = d;
    const inTrash = d.plan.in_trash;
    if (inTrash) reveal('library-trash');
    // An existing user filter should survive. When it excludes this model, show
    // the exact row alongside its current match rather than silently clearing it.
    d.revealLocal = d.plan.destination;
    await selectPane('local');
    if (d !== current || d.pane !== 'local' || !available()) return;
    if (inTrash) $('trash')?.querySelector('summary')?.focus();
    else focusLocal(d.revealLocal);
  }
  function focusLocal(modelPath) {
    const node = Array.from($('local-results')?.querySelectorAll('button[data-path]') || [])
      .find(button => button.dataset.path === modelPath && !button.disabled);
    (node || $('local-heading'))?.focus();
  }
  function reveal(key) {
    state.disclosures ||= {};
    state.disclosures[key] = true;
    const mounted = document.querySelector('[data-disclosure="' + key + '"]');
    if (mounted) mounted.open = true;
  }
  function moveToTrash(model) {
    if (!model?.managed || d.confirmTrash !== model.path) return;
    return operation('trash:' + model.path, 'localError', () => api('/hub/trash', {path: model.path}), async () => {
      d.confirmTrash = '';
      await refreshLocal();
      reveal('library-trash');
      paint();
      $('trash')?.querySelector('summary')?.focus();
      toast(t('Moved to library trash'));
    });
  }
  function restore(id) {
    if (!id || !d.local.some(row => row.trashed && row.trash_id === id)) return;
    return operation('restore:' + id, 'localError', () => api('/hub/restore', {trash_id: id}), async answer => {
      d.revealLocal = answer?.model?.path || '';
      await refreshLocal();
      focusLocal(d.revealLocal);
      toast(t('Restored checkpoint'));
    });
  }
  function onClick(node) {
    const value = node.dataset.library;
    const row = () => node.dataset.path
      ? localModels().find(model => model.path === node.dataset.path) : localModels()[Number(node.dataset.index)];
    const job = () => d.jobs.find(item => item.id === node.dataset.id);
    switch (value) {
      case 'hub': case 'local':
        return selectPane(value);
      case 'show-plan-local':
        return showPlanLocal();
      case 'focus-path':
        return $('local-path')?.focus();
      case 'focus-downloads':
        return $('jobs-heading')?.focus();
      case 'focus-search':
        return $('query')?.focus();
      case 'popular':
        return search('');
      case 'clear-local-filter':
        d.localQuery = '';
        d.localFormat = '';
        d.revealLocal = '';
        return paint('local-filter');
      case 'review': {
        const model = node.dataset.repo ? d.matches.find(row => row.id === node.dataset.repo) : d.matches[Number(node.dataset.index)];
        return model && review(model.id, 'main');
      }
      case 'review-job': {
        const download = job();
        return download && review(download.repo_id, download.revision || download.commit || 'main', download.gguf_file || '');
      }
      case 'close-plan': {
        const repo = d.plan?.repo_id;
        d.plan = null;
        d.planError = '';
        d.gguf = '';
        paint();
        const reviewButton = Array.from(document.querySelectorAll?.('#library-root [data-library="review"]') || [])
          .find(item => item.dataset.repo === repo);
        return (reviewButton || $('query'))?.focus();
      }
      case 'download':
        return download();
      case 'cancel':
        return cancel(node.dataset.id);
      case 'refresh-jobs':
        return refreshJobs();
      case 'hide-transfer':
        d.focusedJob = '';
        return paint(d.pane === 'hub' ? 'hub-heading' : 'local-heading');
      case 'refresh-local':
        return refreshLocal();
      case 'open':
        return row() && openLocal(row().path);
      case 'open-download':
        return job() && openLocal(job().destination);
      case 'convert':
        return row() && routeConversion(conversionPath(row()));
      case 'convert-path':
        return routeConversion(d.localPath);
      case 'trash': {
        const model = row();
        if (model) {
          d.confirmTrash = model.path;
          paint('confirm-trash');
        }
        return;
      }
      case 'confirm-trash':
        return moveToTrash(row());
      case 'dismiss-trash':
        d.confirmTrash = '';
        return paint('local-heading');
      case 'restore':
        return restore(node.dataset.id);
      case 'clear-token':
        changeToken('');
        return paint('token');
    }
  }
  function changeToken(value) {
    if (token === value) return;
    token = value;
    d.tokenRevision += 1;
    if (d.plan) reveal('library-plan-options');
    const clear = document.querySelector('#library-auth [data-library="clear-token"]');
    if (clear) clear.disabled = !token;
  }
  function conversionPath(model) {
    return model.kind === 'gguf' && model.gguf_file ? model.path + '/' + model.gguf_file : model.path;
  }
  function updateOpenPath() {
    const field = $('local-path');
    const isGGUF = /\.gguf$/i.test(d.localPath.trim()) && typeof convertModel === 'function';
    const cta = $('open-path-button');
    if (cta && cta.dataset.gguf !== String(isGGUF)) {
      cta.dataset.gguf = String(isGGUF);
      cta.innerHTML = icon(isGGUF ? 'sliders' : 'folder') + text(isGGUF ? 'Convert GGUF' : 'Open checkpoint');
    }
    const conversion = $('convert-path-button');
    if (conversion) {
      conversion.hidden = isGGUF;
      conversion.disabled = !field?.value.trim() || d.openPending;
    }
  }
  function bind() {
    ensure();
    if (!available()) {
      visible = false;
      clearTimeout(timer);
      return;
    }
    const authInput = $('token');
    if (authInput && authInput.value !== token) authInput.value = token;
    updateOpenPath();
    if (!visible || !d.initialized) {
      visible = true;
      d.initialized = true;
      void refreshJobs();
      void refreshLocal({showBusy: d.pane === 'local'});

    }
  }
  function keepInput(element) {
    switch (element.id) {
      case 'library-query': d.query = element.value; break;
      case 'library-repo': d.repo = element.value; break;
      case 'library-revision': case 'library-plan-revision': d.revision = element.value; break;
      case 'library-gguf': d.gguf = element.value; break;
      case 'library-local-path': d.localPath = element.value; updateOpenPath(); break;
      case 'library-local-filter':
        if (d.localQuery !== element.value) {
          d.localQuery = element.value;
          d.revealLocal = '';
          refreshLocalResults();
        }
        break;
      case 'library-local-format':
        if (d.localFormat !== element.value) {
          d.localFormat = element.value;
          d.revealLocal = '';
          refreshLocalResults();
        }
        break;
      case 'library-token': changeToken(element.value.trim()); break;
    }
    if (d.plan && planStale()) {
      const launch = document.querySelector('#library-plan [data-library="download"]');
      if (launch) launch.disabled = true;
    }
  }
  function failure(error, area = d.pane) {
    if (area === 'local') d.localError = safeError(error);
    else d.planError = safeError(error);
    paint();
  }
  document.addEventListener('input', event => {
    if (event.target.closest?.('#library-root')) keepInput(event.target);
  });
  document.addEventListener('change', event => {
    if (!event.target.closest?.('#library-root')) return;
    keepInput(event.target);
  });
  document.addEventListener('click', event => {
    const node = event.target.closest?.('#library-root [data-library]');
    if (!node || node.disabled || !available()) return;
    event.preventDefault();
    const current = d;
    try { Promise.resolve(onClick(node)).catch(error => { if (d === current) failure(error); }); }
    catch (error) { if (d === current) failure(error); }
  });
  document.addEventListener('submit', event => {
    if (!available() || !event.target.closest?.('#library-root')) return;
    const form = event.target.id;
    if (!['library-search', 'library-open-path', 'library-review', 'library-plan-update'].includes(form)) return;
    event.preventDefault();
    const current = d;
    try {
      let result;
      if (form === 'library-search') result = search();
      if (form === 'library-open-path') result = openLocal(d.localPath);
      if (form === 'library-review') result = review(repository(d.repo), d.revision);
      if (form === 'library-plan-update' && d.plan) result = review(d.plan.repo_id, d.revision, d.gguf);
      Promise.resolve(result).catch(error => { if (d === current) failure(error); });
    } catch (error) {
      if (d === current) failure(error);
    }
  });
  window.addEventListener('pagehide', () => clearTimeout(timer));
  document.addEventListener('visibilitychange', () => {
    if (available() && document.hidden) clearTimeout(timer);
    if (available() && !document.hidden) void refreshJobs();
  });
  return {view, bind, chooseHub:()=>{ensure();d.pane='hub';}};
};
