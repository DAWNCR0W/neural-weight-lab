/* Offline locale selection. Only application-authored labels pass through a
   dictionary. Captured text, prompts, weights and protocol identifiers do not. */
window.NWLI18n = (() => {
  const languages = Object.freeze({
    en: 'English', ko: '한국어', ja: '日本語', 'zh-CN': '简体中文', es: 'Español'
  });
  const englishNames = Object.freeze({ko: 'Korean', ja: 'Japanese', 'zh-CN': 'Simplified Chinese', es: 'Spanish'});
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
  const parseRoute = hash => /^#(studio|library|convert)(?:-(ko|en|ja|zh-CN|es))?(-example)?$/i.exec(hash);
  const link = new URL(location.href);
  const route = parseRoute(link.hash);
  let linkLocale = normalize(link.searchParams.get('lang')) || normalize(route?.[2]);
  let saved;
  try { saved = normalize(localStorage.getItem(key)); } catch { /* private browsing */ }
  let preference = linkLocale || saved || 'auto';
  let locale = preference === 'auto' ? detect() : preference;
  let selectedInApp = false;
  function clearLinkLocale() {
    const url = new URL(location.href);
    const hashRoute = parseRoute(url.hash);
    if (!normalize(url.searchParams.get('lang')) && !hashRoute?.[2]) return;
    url.searchParams.delete('lang');
    if (hashRoute?.[2]) url.hash = hashRoute[1].toLowerCase() + (hashRoute[3] ? '-example' : '');
    try { history.replaceState(history.state, '', url); } catch { /* optional */ }
  }
  function clearOldLink() {
    if (selectedInApp) clearLinkLocale();
  }
  for (const event of ['popstate', 'hashchange']) window.addEventListener(event, clearOldLink);
  function select(choice) {
    if (choice !== 'auto' && !order.includes(choice)) return;
    selectedInApp = true;
    linkLocale = null;
    preference = choice;
    locale = choice === 'auto' ? detect() : choice;
    document.documentElement.lang = locale;
    try {
      if (choice === 'auto') localStorage.removeItem(key);
      else localStorage.setItem(key, choice);
    } catch { /* Switching still works in this tab. */ }
    // Back and Forward can revisit an older localized URL after a manual choice.
    clearLinkLocale();
  }
  const optionLabel = code => locale === 'en' && englishNames[code]
    ? englishNames[code] + ' (' + languages[code] + ')' : languages[code];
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
  return Object.freeze({languages, optionLabel, register, translator, select, detect,
    get preference() {return preference;}, get locale() {return locale;},
    get linkLocale() {return linkLocale;},
    route:route ? route[1].toLowerCase() : '', example:!!route?.[3]});
})();
