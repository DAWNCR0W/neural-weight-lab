/* Workbench history contains only a view name and the local session marker. */
window.NWLRoutes = function ({state, setTab, action}) {
  const all = new Set([
    'start', 'library', 'convert', 'studio', 'explorer', 'atlas', 'influence',
    'compare', 'edit', 'analysis', 'research', 'experiments', 'history'
  ]);
  const modelOptional = new Set(['start', 'library', 'convert', 'experiments']);
  const marker = 'nwlRouteSession';
  let shown = null;
  let pending = false;
  let traversing = false;
  let timer = null;
  const session = () => state.server?.session_id ?? null;
  const available = tab => all.has(tab) && (Boolean(state.server?.model) || modelOptional.has(tab));

  function parse(hash) {
    if (!hash || hash === '#') return 'start';
    if (hash === '#atlas-exact') return 'atlas';
    const tab = hash.slice(1);
    if (all.has(tab)) return tab;
    return /^(studio|library|convert)(?:-(?:en|ko|ja|zh-CN|es))?(?:-example)?$/i.exec(tab)?.[1].toLowerCase();
  }

  function destination() {
    const hash = window.location.hash;
    const tab = parse(hash);
    const savedSession = window.history.state?.[marker];
    const current = savedSession === undefined || savedSession === session();
    const keep = current && available(tab);
    return {tab: keep ? tab : 'start', hash: keep ? hash : '#start', keep};
  }

  function hashFor(tab) {
    if (tab === 'atlas') {
      try {
        if (window.sessionStorage.getItem('nwl.atlas.mode') === 'exact') return '#atlas-exact';
      } catch { /* Optional preference. */ }
    }
    return '#' + tab;
  }

  function write(method, hash) {
    const entry = {[marker]: session()};
    try {
      if (hash === undefined) window.history[method](entry, '');
      else {
        // A shared language is a visit override. Carry only that normalized
        // choice so reloading another tool cannot restore a different locale.
        const locale = window.NWLI18n?.linkLocale;
        const query = locale ? '?lang=' + encodeURIComponent(locale) : '';
        window.history[method](entry, '', window.location.pathname + query + hash);
      }
    } catch { /* The workbench still navigates if browser history is unavailable. */ }
    shown = {tab: state.tab, session: session(), hash: window.location.hash};
  }

  function settle(keep) {
    if (!keep) write('replaceState', hashFor(state.tab));
    else if (window.history.state?.[marker] !== session()) write('replaceState');
    else shown = {tab: state.tab, session: session(), hash: window.location.hash};
  }

  function sync() {
    if (!state.server || !available(state.tab)) return;
    if (!shown) {
      const target = destination();
      settle(target.keep && target.tab === state.tab);
      return;
    }
    if (shown.session !== session()) {
      pending = false;
      clearRetry();
      settle(false);
      return;
    }
    if (pending || traversing) return;
    if (shown.tab !== state.tab) {
      write('pushState', hashFor(state.tab));
    } else if (parse(window.location.hash) === state.tab) {
      // Atlas can replace the current fragment to show the active mode.
      settle(true);
    }
  }

  function clearRetry() {
    if (timer !== null) window.clearTimeout(timer);
    timer = null;
  }

  async function traverse() {
    if (!shown || traversing || !pending) return;
    if (state.busy) {
      if (timer === null) timer = window.setTimeout(() => {
        timer = null;
        void traverse();
      }, 80);
      return;
    }
    clearRetry();
    if (shown.session !== session()) {
      sync();
      return;
    }

    pending = false;
    traversing = true;
    const target = destination();
    const before = session();
    try {
      const modeChanged = target.tab === 'atlas' && shown.hash !== target.hash;
      if (state.tab !== target.tab || modeChanged) {
        // Subview restoration is delegated to the atlas. Deep-link examples
        // are a boot operation and never run during Back/Forward.
        await action(() => setTab(target.tab, target.hash));
      }
    } finally {
      traversing = false;
      if (before !== session()) sync();
      else if (pending) {
        // Both popstate and hashchange can report the same traversal. Track
        // what finished rendering before processing the latest address.
        shown = {tab: state.tab, session: session(), hash: target.hash};
        void traverse();
      } else {
        settle(target.keep && parse(window.location.hash) === state.tab);
      }
    }
  }

  function onTraversal(event) {
    if (!shown) return;
    // A delayed hashchange for the last URL we rendered must not supersede
    // a newer in-app action. Always process popstate, even for matching hashes.
    if (event.type === 'hashchange' && window.location.hash === shown.hash &&
        window.history.state?.[marker] === shown.session) return;
    pending = true;
    void traverse();
  }

  window.addEventListener('popstate', onTraversal);
  window.addEventListener('hashchange', onTraversal);
  window.addEventListener('pagehide', () => {
    pending = false;
    clearRetry();
  });
  return {sync, initial: () => destination().tab};
};
