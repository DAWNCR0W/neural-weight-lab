/* Offline locale selection. Only application-authored labels pass through a
   dictionary. Captured text, prompts, weights and protocol identifiers do not. */
window.NWLI18n = (() => {
  const languages = Object.freeze({
    en: 'English', ko: '한국어', ja: '日本語', 'zh-CN': '简体中文', es: 'Español'
  });
  const order = Object.keys(languages);
  const catalogs = new Map();
  const key = 'nwl-language';
  const normalize = tag => {
    const base = String(tag || '').toLowerCase().split(/[-_]/)[0];
    if (base === 'zh') return 'zh-CN';
    return order.includes(base) ? base : null;
  };
  const detect = () => {
    for (const tag of [...(navigator.languages || []), navigator.language]) {
      const resolved = normalize(tag);
      if (resolved) return resolved;
    }
    return 'en';
  };
  const link = new URL(location.href);
  const route = /^#(studio|library|convert)(?:-(ko|en|ja|zh-CN|es))?(-example)?$/i.exec(link.hash);
  const requested = normalize(link.searchParams.get('lang')) || normalize(route?.[2]);
  let saved;
  try { saved = normalize(localStorage.getItem(key)); } catch { /* private browsing */ }
  let preference = requested || saved || 'auto';
  let locale = preference === 'auto' ? detect() : preference;
  function select(choice) {
    if (choice !== 'auto' && !order.includes(choice)) return;
    preference = choice;
    locale = choice === 'auto' ? detect() : choice;
    document.documentElement.lang = locale;
    try {
      if (choice === 'auto') localStorage.removeItem(key);
      else localStorage.setItem(key, choice);
    } catch { /* Switching still works in this tab. */ }
    // Do not let an old deep link override the user's next selection on reload.
    if (requested) {
      const url = new URL(location.href);
      url.searchParams.delete('lang');
      if (route?.[2] && url.hash === route[0]) url.hash = route[1] + (route[3] || '');
      try { history.replaceState(history.state, '', url); } catch { /* optional */ }
    }
  }
  function register(domain, messages) {
    if (catalogs.has(domain)) throw new Error('Duplicate translation domain ' + domain);
    catalogs.set(domain, new Map(Object.entries(messages)));
  }
  function translator(domain) {
    return (source, values) => {
      const index = order.indexOf(locale) - 1;
      const label = index < 0 ? source : catalogs.get(domain)?.get(source)?.[index] ?? source;
      if (!values || typeof values !== 'object' || typeof label !== 'string') return label;
      return label.replace(/\{([a-zA-Z][\w]*)\}/g, (literal, name) =>
        Object.hasOwn(values, name) ? String(values[name]) : literal);
    };
  }
  document.documentElement.lang = locale;
  return Object.freeze({languages, register, translator, select, detect,
    get preference() {return preference;}, get locale() {return locale;},
    route:route ? route[1].toLowerCase() : '', example:!!route?.[3]});
})();
