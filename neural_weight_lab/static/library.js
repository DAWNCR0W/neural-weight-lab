/* Download a pinned model snapshot, then open, convert, or manage the local copy. */
window.NWLLibrary = function ({api, state, esc, icon, render, renderShell=render, toast, openModel, loadModels, convertModel}) {
  const korean = {
    "Model library": "\ubaa8\ub378 \ub77c\uc774\ube0c\ub7ec\ub9ac",
    "Find and download": "\ubaa8\ub378 \ucc3e\uae30 \ubc0f \ub2e4\uc6b4\ub85c\ub4dc",
    "On this machine": "\uc774 \ucef4\ud4e8\ud130\uc758 \ubaa8\ub378",
    "Open demo": "\ub370\ubaa8 \uc5f4\uae30",
    "Find a model on Hugging Face or open a checkpoint from this computer.": "Hugging Face\uc5d0\uc11c \ubaa8\ub378\uc744 \ucc3e\uac70\ub098 \uc774 \ucef4\ud4e8\ud130\uc758 \uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \uc5ec\uc138\uc694.",
    "Find a Hugging Face model": "Hugging Face \ubaa8\ub378 \ucc3e\uae30",
    "Search by model name or paste a repository ID.": "\ubaa8\ub378 \uc774\ub984 \ub610\ub294 \uc800\uc7a5\uc18c ID\ub97c \uc785\ub825\ud558\uc138\uc694.",
    "Model name or repository ID": "\ubaa8\ub378 \uc774\ub984 \ub610\ub294 \uc800\uc7a5\uc18c ID",
    "Search Hub": "\ubaa8\ub378 \uac80\uc0c9",
    "Popular models": "\uc778\uae30 \ubaa8\ub378",
    "Search results": "\uac80\uc0c9 \uacb0\uacfc",
    "Searching Hugging Face…": "Hugging Face\uc5d0\uc11c \uac80\uc0c9 \uc911\uc785\ub2c8\ub2e4\u2026",
    "No models matched. Search by publisher or repository name.": "\uc77c\uce58\ud558\ub294 \ubaa8\ub378\uc774 \uc5c6\uc2b5\ub2c8\ub2e4. \uac8c\uc2dc\uc790 \ub610\ub294 \uc800\uc7a5\uc18c \uc774\ub984\uc73c\ub85c \uac80\uc0c9\ud558\uc138\uc694.",
    "Review files": "\ud30c\uc77c \ud655\uc778",
    "Review a repository directly": "\uc800\uc7a5\uc18c \uc9c1\uc811 \uc9c0\uc815",
    "Repository ID": "\uc800\uc7a5\uc18c ID",
    "Revision": "\ub9ac\ube44\uc804",
    "Review download": "\ub2e4\uc6b4\ub85c\ub4dc \uac80\ud1a0",
    "Access token": "\uc811\uadfc \ud1a0\ud070",
    "Hugging Face access token": "Hugging Face \uc811\uadfc \ud1a0\ud070",
    "Only required for private or gated models. Kept in memory until you clear it or switch checkpoints.": "\ube44\uacf5\uac1c \ub610\ub294 \uc811\uadfc \uc81c\ud55c \ubaa8\ub378\uc5d0\ub9cc \ud544\uc694\ud569\ub2c8\ub2e4. \uc9c0\uc6b0\uac70\ub098 \uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \ubc14\uafc0 \ub54c\uae4c\uc9c0 \uba54\ubaa8\ub9ac\uc5d0\ub9cc \ubcf4\uad00\ud569\ub2c8\ub2e4.",
    "Clear token": "\ud1a0\ud070 \uc9c0\uc6b0\uae30",
    "Token set for this page": "\uc774 \ud398\uc774\uc9c0\uc5d0 \ud1a0\ud070\uc774 \uc124\uc815\ub418\uc5b4 \uc788\uc2b5\ub2c8\ub2e4.",
    "Gated": "\uc811\uadfc \uc81c\ud55c",
    "Private": "\ube44\uacf5\uac1c",
    "downloads": "\ub2e4\uc6b4\ub85c\ub4dc",
    "likes": "\uc88b\uc544\uc694",
    "Repository on Hugging Face": "Hugging Face \uc800\uc7a5\uc18c",
    "Checking repository files…": "\uc800\uc7a5\uc18c \ud30c\uc77c\uc744 \ud655\uc778\ud558\ub294 \uc911\uc785\ub2c8\ub2e4\u2026",
    "Download review": "\ub2e4\uc6b4\ub85c\ub4dc \uac80\ud1a0",
    "Files and destination are checked before starting the transfer.": "\uc804\uc1a1 \uc804\uc5d0 \ud30c\uc77c\uacfc \uc800\uc7a5 \uacbd\ub85c\ub97c \ud655\uc778\ud569\ub2c8\ub2e4.",
    "Change revision or file": "\ub9ac\ube44\uc804 \ub610\ub294 \ud30c\uc77c \ubc14\uafb8\uae30",
    "Download format": "\ub2e4\uc6b4\ub85c\ub4dc \ud615\uc2dd",
    "Automatic": "\uc790\ub3d9 \uc120\ud0dd",
    "Select a GGUF file": "GGUF \ud30c\uc77c \uc120\ud0dd",
    "Free disk space": "\ub0a8\uc740 \ub514\uc2a4\ud06c \uacf5\uac04",
    "Download size": "\ub2e4\uc6b4\ub85c\ub4dc \ud06c\uae30",
    "Known size": "\ud655\uc778\ub41c \ud06c\uae30",
    "Commit": "\ucee4\ubc0b",
    "Destination": "\uc800\uc7a5 \uacbd\ub85c",
    "Files to download": "\ub2e4\uc6b4\ub85c\ub4dc\ud560 \ud30c\uc77c",
    "Download checkpoint": "\uccb4\ud06c\ud3ec\uc778\ud2b8 \ub2e4\uc6b4\ub85c\ub4dc",
    "Download GGUF file": "GGUF \ud30c\uc77c \ub2e4\uc6b4\ub85c\ub4dc",
    "This GGUF file can be stored locally. Native analysis requires a supported SafeTensors checkpoint.": "GGUF \ud30c\uc77c\uc744 \uc774 \ucef4\ud4e8\ud130\uc5d0 \ubcf4\uad00\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4. \uac00\uc911\uce58 \ubd84\uc11d\uc740 \uc9c0\uc6d0\ub418\ub294 SafeTensors \uccb4\ud06c\ud3ec\uc778\ud2b8\uc5d0\uc11c \uc2e4\ud589\ud569\ub2c8\ub2e4.",
    "Request repository access on Hugging Face, then set a read token and review the files again.": "Hugging Face\uc5d0\uc11c \uc800\uc7a5\uc18c \uc811\uadfc\uc744 \uc2b9\uc778\ubc1b\uc740 \ub4a4 \uc77d\uae30 \ud1a0\ud070\uc744 \uc124\uc815\ud558\uace0 \ub2e4\uc2dc \ud655\uc778\ud558\uc138\uc694.",
    "This checkpoint is already in the local library.": "\uc774 \uccb4\ud06c\ud3ec\uc778\ud2b8\ub294 \uc774\ubbf8 \ub85c\uceec \ub77c\uc774\ube0c\ub7ec\ub9ac\uc5d0 \uc788\uc2b5\ub2c8\ub2e4.",
    "This checkpoint is in the trash. Restore it from your local library.": "\uc774 \uccb4\ud06c\ud3ec\uc778\ud2b8\ub294 \ud734\uc9c0\ud1b5\uc5d0 \uc788\uc2b5\ub2c8\ub2e4. \ub85c\uceec \ub77c\uc774\ube0c\ub7ec\ub9ac\uc5d0\uc11c \ubcf5\uc6d0\ud558\uc138\uc694.",
    "Close review": "\uac80\ud1a0 \ub2eb\uae30",
    "This model is not ready to download.": "\uc774 \ubaa8\ub378\uc740 \uc544\uc9c1 \ub2e4\uc6b4\ub85c\ub4dc\ud560 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "Unknown size": "\ud06c\uae30 \ubbf8\ud655\uc778",
    "includes files with unknown size": "\ud06c\uae30\ub97c \ud655\uc778\ud558\uc9c0 \ubabb\ud55c \ud30c\uc77c\uc774 \uc788\uc2b5\ub2c8\ub2e4.",
    "Downloads": "\ub2e4\uc6b4\ub85c\ub4dc \ub0b4\uc5ed",
    "Download history": "\ub2e4\uc6b4\ub85c\ub4dc\u0020\uae30\ub85d",
    "Hide status": "\ub2e4\uc6b4\ub85c\ub4dc\u0020\uc0c1\ud0dc\u0020\uc228\uae30\uae30",
    "Cancel download": "\ub2e4\uc6b4\ub85c\ub4dc \ucde8\uc18c",
    "Waiting to cancel": "\ucde8\uc18c\ud558\ub294 \uc911",
    "Queued": "\ub300\uae30 \uc911",
    "Downloading": "\ub2e4\uc6b4\ub85c\ub4dc \uc911",
    "Ready": "\uc644\ub8cc",
    "Cancelled": "\ucde8\uc18c\ub428",
    "Failed": "\uc2e4\ud328",
    "Download stopped. Review the files before trying again.": "\ub2e4\uc6b4\ub85c\ub4dc\uac00 \uc911\ub2e8\ub418\uc5c8\uc2b5\ub2c8\ub2e4. \ub2e4\uc2dc \uc2dc\ub3c4\ud558\uae30 \uc804\uc5d0 \ud30c\uc77c\uc744 \ud655\uc778\ud558\uc138\uc694.",
    "Show local models": "\ub85c\uceec \ubaa8\ub378 \ubcf4\uae30",
    "Refresh": "\uc0c8\ub85c \uace0\uce68",
    "No checkpoints yet": "\ub2e4\uc6b4\ub85c\ub4dc\ub41c \uccb4\ud06c\ud3ec\uc778\ud2b8\uac00 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "Download a model, use the demo, or open your own model below.": "\ubaa8\ub378\uc744 \ub2e4\uc6b4\ub85c\ub4dc\ud558\uac70\ub098 \ub370\ubaa8\ub97c \uc5f4\uac70\ub098 \uc544\ub798\uc5d0\uc11c \uc9c1\uc811 \ubaa8\ub378\uc744 \uc5ec\uc138\uc694.",
    "Open checkpoint": "\uccb4\ud06c\ud3ec\uc778\ud2b8 \uc5f4\uae30",
    "Open": "\uc5f4\uae30",
    "Convert format": "\ud615\uc2dd \ubcc0\ud658",
    "Convert GGUF": "GGUF \ubcc0\ud658",
    "Move to trash": "\ud734\uc9c0\ud1b5\uc73c\ub85c \uc774\ub3d9",
    "Move this downloaded checkpoint to the library trash? It can be restored later.": "\ub2e4\uc6b4\ub85c\ub4dc\ud55c \uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \ud734\uc9c0\ud1b5\uc5d0 \uc62e\uae38\uae4c\uc694? \ub098\uc911\uc5d0 \ubcf5\uc6d0\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
    "Restore": "\ubcf5\uc6d0",
    "Recently removed": "\ucd5c\uadfc \uc0ad\uc81c\ud55c \ubaa8\ub378",
    "Restored checkpoint": "\uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \ubcf5\uc6d0\ud588\uc2b5\ub2c8\ub2e4.",
    "Moved to library trash": "\ub77c\uc774\ube0c\ub7ec\ub9ac \ud734\uc9c0\ud1b5\uc73c\ub85c \uc62e\uacbc\uc2b5\ub2c8\ub2e4.",
    "Trash keeps the checkpoint files so they can be restored.": "\ud734\uc9c0\ud1b5\uc5d0 \uc788\ub294 \uccb4\ud06c\ud3ec\uc778\ud2b8 \ud30c\uc77c\uc740 \ub2e4\uc2dc \ubcf5\uc6d0\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
    "In use": "\uc0ac\uc6a9 \uc911",
    "Close or switch models before moving this checkpoint to trash.": "\ud604\uc7ac \ubaa8\ub378\uc744 \ub2eb\uac70\ub098 \ub2e4\ub978 \ubaa8\ub378\uc744 \uc5f0 \ub4a4 \ud734\uc9c0\ud1b5\uc73c\ub85c \uc62e\uae30\uc138\uc694.",
    "Managed download": "\ub77c\uc774\ube0c\ub7ec\ub9ac \ub2e4\uc6b4\ub85c\ub4dc",
    "Local checkpoint": "\ub85c\uceec \uccb4\ud06c\ud3ec\uc778\ud2b8",
    "Loading local models…": "\ub85c\uceec \ubaa8\ub378\uc744 \uc77d\ub294 \uc911\uc785\ub2c8\ub2e4\u2026",
    "Open a local path": "\ub85c\uceec \uacbd\ub85c\uc5d0\uc11c \uc5f4\uae30",
    "Enter a SafeTensors file or checkpoint folder under the configured models directory.": "\uc124\uc815\ub41c \ubaa8\ub378 \ub514\ub809\ud130\ub9ac \uc544\ub798\uc758 SafeTensors \ud30c\uc77c \ub610\ub294 \uccb4\ud06c\ud3ec\uc778\ud2b8 \ud3f4\ub354\ub97c \uc785\ub825\ud558\uc138\uc694.",
    "Relative model path": "\ubaa8\ub378 \uc0c1\ub300 \uacbd\ub85c",
    "Enter a path under the configured models directory.": "\uc124\uc815\ub41c \ubaa8\ub378 \ub514\ub809\ud130\ub9ac \uc544\ub798\uc758 \uacbd\ub85c\ub97c \uc785\ub825\ud558\uc138\uc694.",
    "Opening checkpoint…": "\uccb4\ud06c\ud3ec\uc778\ud2b8\ub97c \uc5ec\ub294 \uc911\uc785\ub2c8\ub2e4\u2026",
    "Pass a relative checkpoint path without parent-directory steps.": "\uc0c1\uc704 \ud3f4\ub354 \uc774\ub3d9 \uc5c6\uc774 \uccb4\ud06c\ud3ec\uc778\ud2b8\uc758 \uc0c1\ub300 \uacbd\ub85c\ub97c \uc785\ub825\ud558\uc138\uc694.",
    "Model files are being listed.": "\ubaa8\ub378 \ud30c\uc77c \ubaa9\ub85d\uc744 \uc77d\ub294 \uc911\uc785\ub2c8\ub2e4.",
    "Download monitoring is temporarily unavailable. Refresh downloads to reconnect.": "\ub2e4\uc6b4\ub85c\ub4dc \uc0c1\ud0dc\ub97c \uac00\uc838\uc62c \uc218 \uc5c6\uc2b5\ub2c8\ub2e4. \uc0c8\ub85c \uace0\uce68\ud558\uc5ec \ub2e4\uc2dc \uc5f0\uacb0\ud558\uc138\uc694.",
    "files": "\ud30c\uc77c",
    "Waiting for the server to confirm cancellation.": "\uc11c\ubc84\uc758 \ucde8\uc18c \ud655\uc778\uc744 \uae30\ub2e4\ub9ac\ub294 \uc911\uc785\ub2c8\ub2e4.",
    "Packing or verifying the local files.": "\ub85c\uceec \ud30c\uc77c\uc744 \uc815\ub9ac\ud558\uac70\ub098 \uac80\uc99d\ud558\ub294 \uc911\uc785\ub2c8\ub2e4.",
    "Open local library": "\ub85c\uceec \ub77c\uc774\ube0c\ub7ec\ub9ac \uc5f4\uae30",
    "Choose a GGUF file before starting this download.": "\ub2e4\uc6b4\ub85c\ub4dc\ub97c \uc2dc\uc791\ud558\uae30 \uc804\uc5d0 GGUF \ud30c\uc77c\uc744 \uc120\ud0dd\ud558\uc138\uc694.",
    "Hugging Face page": "Hugging Face \ud398\uc774\uc9c0",
    "Review the files again after changing download settings.": "\ub2e4\uc6b4\ub85c\ub4dc \uc124\uc815\uc744 \ubc14\uafb8\uba74 \ud30c\uc77c\uc744 \ub2e4\uc2dc \ud655\uc778\ud574 \uc8fc\uc138\uc694.",
    "English": "English",
    "Korean": "\ud55c\uad6d\uc5b4",
    "Download activity": "\ub2e4\uc6b4\ub85c\ub4dc \uc0c1\ud0dc",
    "Model sources": "\ubaa8\ub378 \uc800\uc7a5 \uc704\uce58",
    "Enter a Hugging Face repository ID such as Qwen/Qwen2.5-0.5B-Instruct.": "\uc608\uc2dc\ucc98\ub7fc Hugging Face \uc800\uc7a5\uc18c ID\ub97c \uc785\ub825\ud558\uc138\uc694. Qwen/Qwen2.5-0.5B-Instruct"
  };
  const t = english => ko ? korean[english] || english : english;
  const text = english => esc(t(english));
  const $ = id => document.getElementById('library-' + id);
  const list = items => Array.isArray(items) ? items : [];
  const status = {queued: 'Queued', running: 'Downloading', succeeded: 'Ready', failed: 'Failed', cancelled: 'Cancelled'};
  const active = job => job?.status === 'queued' || job?.status === 'running';
  const button = (key, label, attributes = '', style = '') =>
    '<button type="button" data-library="' + key + '" class="' + style + '" ' + attributes + '>' + label + '</button>';
  const available = () => state.tab === 'library';
  const scope = () => String(state.server?.models_dir ?? '') + '/' + String(state.server?.session_id ?? '');
  const disabled = expression => expression ? 'disabled' : '';
  let d, token = '', timer, visible = false;
  let ko = location.hash === '#library-ko' || (location.hash !== '#library-en' && navigator.language?.startsWith('ko'));

  function reset() {
    clearTimeout(timer);
    token = '';
    d = {
      scope: scope(), pane: list(state.models).length ? 'local' : 'hub',
      query: '', searchedQuery: '', matches: [], searchPending: false, hasSearched: false, searchSeq: 0, searchError: '',
      repo: '', revision: 'main', gguf: '', plan: null, planPending: false, planSeq: 0, planError: '', tokenRevision: 0,
      local: [], localPath: '', localPending: false, localError: '', confirmTrash: '', openPending: false,
      jobs: [], jobsPending: false, jobsError: '', jobsVersion: 0, focusedJob: '', operations: new Set(), initialized: false,
    };
  }
  function ensure() {
    if (!d || d.scope !== scope()) reset();
  }
  function safeError(error) {
    const message = String(error?.message || error || '');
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
  const count = number => new Intl.NumberFormat(ko ? 'ko-KR' : 'en-US').format(number || 0);
  function bytes(value) {
    if (!Number.isFinite(value) || value < 0) return t('Unknown size');
    let n = value;
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
    let unit = 0;
    while (n >= 1024 && unit < units.length - 1) {
      n /= 1024;
      unit += 1;
    }
    return new Intl.NumberFormat(ko ? 'ko-KR' : 'en-US', {maximumFractionDigits: unit ? 2 : 0}).format(n) + ' ' + units[unit];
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
    return message ? '<p class="library-error callout warning" role="alert">' + esc(message) + '</p>' : '';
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
      icon('search') + text('Search Hub') + '</button></form>' + authPanel() +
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
    if (!d.hasSearched) return '<p class="caption">' + (ko ? '\ube44\uc6cc \ub450\uace0 \uac80\uc0c9\ud558\uba74 \uc778\uae30 \ubaa8\ub378\uc744 \ubcfc \uc218 \uc788\uc2b5\ub2c8\ub2e4.' : 'Search with an empty field to see popular models.') + '</p>';
    if (!d.matches.length) return '<p class="caption" role="status">' + text('No models matched. Search by publisher or repository name.') + '</p>';
    return '<div class="library-results" aria-busy="' + d.searchPending + '"><h3 ' + heading('results-heading') + '>' +
      text(d.searchedQuery ? 'Search results' : 'Popular models') + '</h3><ul class="library-list">' +
      d.matches.map((model, i) => '<li class="library-model-row"><div><strong>' + esc(model.id) + '</strong>' +
        '<div class="library-meta">' + flag(model) + (model.pipeline_tag ? '<span>' + esc(model.pipeline_tag) + '</span>' : '') +
        (Number.isFinite(model.downloads) ? '<span>' + count(model.downloads) + ' ' + text('downloads') + '</span>' : '') +
        (Number.isFinite(model.likes) ? '<span>' + count(model.likes) + ' ' + text('likes') + '</span>' : '') + '</div></div>' +
        button('review', text('Review files'), 'data-index="' + i + '" aria-label="' + text('Review files') + ' ' + esc(model.id) +
          '" ' + disabled(d.planPending || d.operations.has('download')), 'small') + '</li>').join('') + '</ul></div>';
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
      (plan.commit ? '<div><dt>' + text('Commit') + '</dt><dd><code title="' + path(plan.commit) + '">' +
        path(plan.commit.slice(0, 12)) + '</code></dd></div>' : '') +
      (plan.destination ? '<div class="library-destination"><dt>' + text('Destination') + '</dt><dd><code>' + path(plan.destination) +
        '</code></dd></div>' : '') + '</dl>';
    return '<div class="library-plan" id="library-plan" tabindex="-1" aria-labelledby="library-plan-heading">' +
      '<div class="library-heading"><div><h3 ' + heading('plan-heading') + '>' + text('Download review') + '</h3>' +
      '<p class="library-id">' + path(plan.repo_id) + '</p>' +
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
        ? button('local', text('Open local library'), '', 'primary')
        : button('download', icon('down') + text(isGGUF ? 'Download GGUF file' : 'Download checkpoint'),
          disabled(!plan.ready || busy || planStale()), 'primary')) + '</div></div>';
  }
  function localModels() {
    const managed = list(d.local).filter(item => !item.trashed);
    const managedPaths = new Set(managed.flatMap(record => [record.path, conversionPath(record)]).map(path => path.replaceAll('\\', '/')));
    const unmanaged = list(state.models).filter(record => !managedPaths.has(record.path.replaceAll('\\', '/'))).map(record => ({
      ...record, kind: record.kind || (/\.gguf$/i.test(record.path) ? 'gguf' : 'safetensors')
    }));
    return [...managed.map(record => ({...record, managed: true})), ...unmanaged];
  }
  function localPane() {
    const models = localModels(), trashed = list(d.local).filter(item => item.trashed);
    return '<section class="panel library-section" aria-labelledby="library-local-heading">' +
      '<div class="library-heading"><h2 ' + heading('local-heading') + '>' + text('On this machine') + '</h2>' +
      button('refresh-local', icon('refresh') + text('Refresh'), disabled(d.localPending), 'small ghost') + '</div>' +
      notice(d.localError) +
      (d.localPending ? '<p class="caption" role="status">' + text('Loading local models…') + '</p>' : '') +
      (models.length ? '<ul class="library-list">' + models.map(localRow).join('') + '</ul>' :
      (!d.localPending ? '<div class="library-empty"><h3>' + text('No checkpoints yet') + '</h3><p class="caption">' +
        text('Download a model, use the demo, or open your own model below.') + '</p>' +
        button('hub', text('Find and download'), '', 'small') + '</div>' : '')) +
      (trashed.length ? '<details class="library-disclosure" id="library-trash" data-disclosure="library-trash">' +
      '<summary>' + text('Recently removed') + ' (' + count(trashed.length) + ')</summary>' +
      '<p class="caption">' + text('Trash keeps the checkpoint files so they can be restored.') + '</p><ul class="library-list">' +
      trashed.map(item => '<li class="library-model-row"><div><strong>' + esc(item.repo_id || item.path) + '</strong>' +
      '<p class="caption">' + path(item.path) + '</p></div>' +
      button('restore', text('Restore'), 'data-id="' + path(item.trash_id) + '" ' + disabled(d.operations.has('restore:' + item.trash_id)), 'small') +
      '</li>').join('') + '</ul></details>' : '') +
      '<div class="library-open"><h3>' + text('Open a local path') + '</h3><p class="caption">' +
      text('Enter a SafeTensors file or checkpoint folder under the configured models directory.') +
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
    const source = state.server?.model?.source?.replaceAll('\\', '/');
    const directory = String(state.server?.models_dir || '').replaceAll('\\', '/').replace(/\/$/, '');
    const absolutePath = directory + '/' + model.path.replaceAll('\\', '/');
    const inUse = source === absolutePath || source?.startsWith(absolutePath + '/');
    const converting = typeof convertModel === 'function';
    const title = model.repo_id || model.name || model.path;
    const target = 'data-index="' + index + '"';
    return '<li class="library-model-row"><div class="library-row-body"><strong>' + esc(title) + '</strong><code>' +
      path(model.path + (isGGUF && model.gguf_file ? '/' + model.gguf_file : '')) + '</code>' +
      '<div class="library-meta"><span>' + text(model.managed ? 'Managed download' : 'Local checkpoint') + '</span><span>' +
      (isGGUF ? 'GGUF' : 'SafeTensors') + '</span>' +
      (Number.isFinite(model.bytes) ? '<span>' + esc(bytes(model.bytes)) + '</span>' : '') +
      (inUse && state.server?.model ? '<span class="badge accent">' + text('In use') + '</span>' : '') + '</div></div>' +
      '<div class="library-actions">' + (openPath(model) ? button('open', text('Open'), target + ' ' + disabled(d.openPending), 'small') : '') +
      (converting ? button('convert', text(isGGUF ? 'Convert GGUF' : 'Convert format'), target, 'small ghost') : '') +
      (model.managed ? button('trash', text('Move to trash'), target + ' ' + disabled(d.operations.has('trash:' + model.path) || inUse) +
        (inUse ? ' title="' + text('Close or switch models before moving this checkpoint to trash.') + '"' : ''), 'small ghost') : '') +
      '</div>' + (d.confirmTrash === model.path ? '<div class="library-trash-confirm" role="group" aria-labelledby="library-trash-warning">' +
      '<p id="library-trash-warning">' + text('Move this downloaded checkpoint to the library trash? It can be restored later.') + '</p>' +
      '<div class="library-actions">' +
      button('confirm-trash', text('Move to trash'), 'id="library-confirm-trash" ' + target + ' ' + disabled(d.operations.has('trash:' + model.path)), 'small') +
      button('dismiss-trash', text('Close review'), '', 'small ghost') + '</div></div>' : '') + '</li>';
  }
  function transfers() {
    const current = d.jobs.filter(job => active(job) || job.id === d.focusedJob);
    if (!current.length && !d.jobsError) return '';
    return '<section class="panel library-section library-transfers" aria-labelledby="library-jobs-heading">' +
      '<div class="library-heading"><h2 ' + heading('jobs-heading') + '>' + text('Downloads') + '</h2>' +
      '<div class="library-actions">' +
      button('refresh-jobs', icon('refresh') + text('Refresh'), disabled(d.jobsPending), 'small ghost') +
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
    const currentFile = job.current_file ? '<code class="library-current-file">' + path(job.current_file) + '</code>' : '';
    const finished = job.status === 'succeeded', bytesKnown = Number.isFinite(job.bytes_total) && job.bytes_total > 0;
    const model = list(d.local).find(row => row.path === job.destination && !row.trashed);
    return '<li class="library-transfer"><div class="library-heading"><div><strong>' + path(job.repo_id) + '</strong>' +
      '<div class="library-meta"><span class="badge ' + (finished ? 'accent' : job.status === 'failed' ? 'warn' : 'neutral') + '">' +
      text(cancelled ? 'Waiting to cancel' : status[job.status] || 'Queued') + '</span>' +
      (job.files_total ? '<span>' + count(job.files_done) + ' / ' + count(job.files_total) + ' ' + text('files') + '</span>' : '') + '</div></div>' +
      '<div class="library-actions">' +
      (isActive ? button('cancel', text('Cancel download'), 'data-id="' + path(job.id) +
      '" ' + disabled(cancelled || d.operations.has('cancel:' + job.id)), 'small') :
      finished ? button('local', text('Show local models'), '', 'small') : '') +
      (!isActive && !finished ? button('review-job', text('Review files'), 'data-id="' + path(job.id) + '"', 'small ghost') : '') +
      (finished && model && openPath(model) ? button('open-download', text('Open checkpoint'), 'data-id="' + path(job.id) + '" ' +
        disabled(d.openPending), 'small ghost') : '') + '</div></div>' +
      (isActive ? progress(bytesKnown ? job.bytes_total : job.files_total, bytesKnown ? job.bytes_done : job.files_done, 'Download activity') +
        '<div class="library-transfer-summary"><span>' + esc(bytes(job.bytes_done)) + (bytesKnown ? ' / ' + esc(bytes(job.bytes_total)) : '') +
        '</span>' + currentFile + '</div>' : '') +
      (cancelled ? '<p class="caption">' + text('Waiting for the server to confirm cancellation.') + '</p>' : '') +
      (job.error && job.status === 'failed' ? notice(safeError(job.error)) : '') +
      (job.status === 'cancelled' ? '<p class="caption">' + text('Download stopped. Review the files before trying again.') + '</p>' : '') +
      '</li>';
  }
  function view() {
    ko=state.uiKo??ko;
    ensure();
    return '<div id="library-root" class="model-library" lang="' + (ko ? 'ko' : 'en') + '">' +
      '<div class="library-heading"><div><h1 ' + heading('heading') + '>' + text('Model library') + '</h1>' +
      '<p class="caption">' + text('Find a model on Hugging Face or open a checkpoint from this computer.') + '</p></div>' +
      '<div class="library-actions">' + button('language', ko ? 'English' : text('Korean'), 'aria-label="' +
      (ko ? 'Use English' : '\ud55c\uad6d\uc5b4\ub85c \ubcf4\uae30') + '"', 'small ghost') +
      '<button type="button" class="small" data-action="demo">' + icon('play') + text('Open demo') + '</button></div></div>' +
      '<nav class="library-mode" aria-label="' + text('Model sources') + '">' +
      button('hub', icon('search') + text('Find and download'), 'id="library-hub" aria-pressed="' + (d.pane === 'hub') + '"') +
      button('local', icon('folder') + text('On this machine'), 'id="library-local" aria-pressed="' + (d.pane === 'local') + '"') +
      '</nav>' + transfers() + (d.pane === 'hub' ? hubPane() : localPane()) + history() + '</div>';
  }

  function repository(value) {
    let repo = value.trim();
    if (/^https?:/i.test(repo)) {
      const url = new URL(repo);
      if (url.protocol !== 'https:' || url.host !== 'huggingface.co' || url.username || url.password) {
        throw new Error(t('Enter a Hugging Face repository ID such as Qwen/Qwen2.5-0.5B-Instruct.'));
      }
      repo = url.pathname.split('/').filter(Boolean).slice(0, 2).map(decodeURIComponent).join('/');
    }
    if (!/^[a-z\d][a-z\d._-]*\/[a-z\d][a-z\d._-]*$/i.test(repo) || repo.length > 192 ||
        repo.includes('..') || repo.includes('--') || repo.endsWith('.git')) {
      throw new Error(t('Enter a Hugging Face repository ID such as Qwen/Qwen2.5-0.5B-Instruct.'));
    }
    return repo;
  }
  function asRepository(query) {
    try { return repository(query); }
    catch { return ''; }
  }
  async function search() {
    const current = d, serial = ++current.searchSeq, query = current.query.trim();
    const owns = () => current === d && current.searchSeq === serial;
    const exactRepo = query ? asRepository(query) : '';
    if (exactRepo) {
      // A direct ID works even if Hub search does not include the repository.
      return review(exactRepo, 'main');
    }
    current.searchPending = true;
    current.searchError = '';
    paint();
    try {
      const params = new URLSearchParams({q: query, limit: '20'});
      const response = await api('/hub/search?' + params, undefined, auth());
      if (!owns()) return;
      current.matches = list(response.models);
      current.searchedQuery = query;
      current.hasSearched = true;
    } catch (error) {
      if (owns()) current.searchError = safeError(error);
    } finally {
      if (owns()) {
        current.searchPending = false;
        paint(query && !current.searchError && current.matches.length ? 'results-heading' : '');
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
        paint(!current.planError ? 'plan-heading' : '');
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
    try {
      const response = await api('/hub/jobs');
      if (d !== current || current.jobsVersion !== version) return;
      const jobs = list(response.jobs);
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
      if (d === current) current.jobsError = safeError(error) || t('Download monitoring is temporarily unavailable. Refresh downloads to reconnect.');
    } finally {
      if (d === current) {
        current.jobsPending = false;
        paint();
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
      throw new Error(t('Pass a relative checkpoint path without parent-directory steps.'));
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

    if (pane === 'local') void refreshLocal();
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
    return operation('restore:' + id, 'localError', () => api('/hub/restore', {trash_id: id}), async () => {
      await refreshLocal();
      toast(t('Restored checkpoint'));
    });
  }
  function onClick(node) {
    const value = node.dataset.library;
    const row = () => localModels()[Number(node.dataset.index)];
    const job = () => d.jobs.find(item => item.id === node.dataset.id);
    switch (value) {
      case 'language':
        state.uiKo=ko=!ko;
        return renderShell();
      case 'hub': case 'local':
        return selectPane(value);
      case 'review': {
        const model = d.matches[Number(node.dataset.index)];
        return model && review(model.id, 'main');
      }
      case 'review-job': {
        const download = job();
        return download && review(download.repo_id, download.revision || download.commit || 'main', download.gguf_file || '');
      }
      case 'close-plan':
        d.plan = null;
        d.planError = '';
        d.gguf = '';
        return paint('hub-heading');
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
