/** Locale selection, catalog integrity, and interpolation at a real HTML boundary. */
import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import vm from 'node:vm';
import { Window } from 'happy-dom';

const staticRoot = new URL('../../neural_weight_lab/static/', import.meta.url);
const readSource = name => readFile(new URL(name, staticRoot), 'utf8');
const runtimeSource = await readSource('i18n.js');
const localeOrder = ['en', 'ko', 'ja', 'zh-CN', 'es'];
const storageKey = 'nwl-language';

function createBrowser({
  href = 'http://127.0.0.1:8765/',
  languages = ['en-US'],
  language = languages[0],
  saved,
  storageUnavailable = false,
} = {}) {
  const values = new Map(saved === undefined ? [] : [[storageKey, saved]]);
  const listeners = new Map();
  const windowListeners = new Map();
  const location = { href };
  const document = {
    documentElement: { lang: '' },
    hidden: false,
    getElementById: () => null,
    addEventListener: (event, handler) => listeners.set(event, handler),
  };
  const history = {
    state: { preserved: true },
    replaceState(state, _title, next) {
      assert.equal(state, history.state);
      location.href = String(next);
    },
  };
  const localStorage = {
    getItem(key) {
      if (storageUnavailable) throw new Error('Storage unavailable');
      return values.get(key) ?? null;
    },
    setItem(key, value) {
      if (storageUnavailable) throw new Error('Storage unavailable');
      values.set(key, String(value));
    },
    removeItem(key) {
      if (storageUnavailable) throw new Error('Storage unavailable');
      values.delete(key);
    },
  };
  const context = vm.createContext({
    window: { addEventListener(event, handler) { windowListeners.set(event, handler); } },
    URL, URLSearchParams, document, location, history, localStorage,
    navigator: { languages, language }, setTimeout, clearTimeout,
  });
  const evaluate = (source, filename) => vm.runInContext(source, context, { filename });
  evaluate(runtimeSource, 'i18n.js');
  return { document, location, listeners, windowListeners, values, window: context.window, evaluate };
}

{
  const browser = createBrowser({ languages: ['fr-FR', 'zh-Hant-TW', 'es-AR'] });
  const i18n = browser.window.NWLI18n;
  assert.deepEqual(Object.keys(i18n.languages), localeOrder);
  assert.equal(i18n.preference, 'auto');
  assert.equal(i18n.locale, 'zh-CN');
  assert.equal(i18n.linkLocale, null);
  assert.equal(browser.document.documentElement.lang, 'zh-CN');
  assert.equal(browser.values.has(storageKey), false);
  i18n.select('es');
  assert.equal(i18n.preference, 'es');
  assert.equal(i18n.locale, 'es');
  assert.equal(browser.document.documentElement.lang, 'es');
  assert.equal(browser.values.get(storageKey), 'es');
  const reopened = createBrowser({ saved: browser.values.get(storageKey), language: 'ja-JP' });
  assert.equal(reopened.window.NWLI18n.locale, 'es');
  i18n.select('invalid-language');
  assert.equal(i18n.locale, 'es');
  assert.equal(browser.values.get(storageKey), 'es');
  i18n.select('auto');
  assert.equal(i18n.locale, 'zh-CN');
  assert.equal(browser.values.has(storageKey), false);
}

{
  const browser = createBrowser({
    href: 'http://127.0.0.1:8765/?keep=yes&lang=ko-KR#studio-ja-example',
    saved: 'es',
  });
  const i18n = browser.window.NWLI18n;
  assert.equal(i18n.locale, 'ko');
  assert.equal(i18n.linkLocale, 'ko');
  assert.equal(i18n.route, 'studio');
  assert.equal(i18n.example, true);
  assert.equal(browser.values.get(storageKey), 'es');
  i18n.select('en');
  assert.equal(i18n.linkLocale, null);
  assert.equal(browser.location.href, 'http://127.0.0.1:8765/?keep=yes#studio-example');
  assert.equal(browser.values.get(storageKey), 'en');
  browser.location.href = 'http://127.0.0.1:8765/?keep=older&lang=ja-JP#library-ko';
  browser.windowListeners.get('popstate')();
  assert.equal(browser.location.href, 'http://127.0.0.1:8765/?keep=older#library');
  assert.equal(i18n.locale, 'en');
  assert.equal(i18n.linkLocale, null);
  const revisited = createBrowser({ href: browser.location.href, saved: browser.values.get(storageKey) });
  assert.equal(revisited.window.NWLI18n.locale, 'en');

  browser.location.href = 'http://127.0.0.1:8765/?keep=older#studio-ko-example';
  browser.windowListeners.get('hashchange')();
  assert.equal(browser.location.href, 'http://127.0.0.1:8765/?keep=older#studio-example');
  assert.equal(i18n.locale, 'en');
  const fromHash = createBrowser({ href: 'http://127.0.0.1:8765/#library-zh-CN', saved: 'es' });
  assert.equal(fromHash.window.NWLI18n.locale, 'zh-CN');
  assert.equal(fromHash.window.NWLI18n.linkLocale, 'zh-CN');
  assert.equal(fromHash.window.NWLI18n.route, 'library');
  fromHash.window.NWLI18n.select('auto');
  assert.equal(fromHash.window.NWLI18n.linkLocale, null);
  assert.equal(fromHash.window.NWLI18n.preference, 'auto');
  assert.equal(fromHash.values.has(storageKey), false);
  assert.equal(fromHash.location.href, 'http://127.0.0.1:8765/#library');
  const fromLanguage = createBrowser({ languages: [], language: 'es-MX', storageUnavailable: true });
  assert.equal(fromLanguage.window.NWLI18n.locale, 'es');
  fromLanguage.window.NWLI18n.select('ja');
  assert.equal(fromLanguage.document.documentElement.lang, 'ja');
  fromLanguage.window.NWLI18n.select('auto');
  assert.equal(fromLanguage.document.documentElement.lang, 'es');
  const fallback = createBrowser({ languages: ['fr-FR', 'de-DE'], saved: 'unsupported' });
  assert.equal(fallback.window.NWLI18n.locale, 'en');
}

{
  const { window: { NWLI18n: i18n } } = createBrowser();
  const source = '{name} counted {n} values. {name}';
  i18n.register('fixture', {
    [source]: [
      '{name} counted {n} values. {name}',
      '{name} counted {n} values. {name}',
      '{name} counted {n} values. {name}',
      '{n} valores de {name}. {name}',
    ],
  });
  const translate = i18n.translator('fixture');
  assert.equal(translate(source, { name: 'test', n: 0 }), 'test counted 0 values. test');
  i18n.select('es');
  assert.equal(translate(source, { name: '{n}', n: 0 }), '0 valores de {n}. {n}');
  assert.equal(translate(source, Object.create({ n: 42 })), '{n} valores de {name}. {name}');
  assert.equal(translate('Unknown {label}', { label: '5 × 7' }), 'Unknown 5 × 7');
  assert.equal(i18n.translator('unknown')('Input text'), 'Input text');
  assert.throws(() => i18n.register('fixture', {}), /Duplicate translation domain/);
}

const html = await readSource('index.html');
const scripts = [...html.matchAll(/\bsrc=(["'])\/static\/([\w-]+\.js)\1/g)]
  .map(([, , file]) => file);
{
  const page = new Window({
    url: 'http://127.0.0.1:8765/?keep=yes&lang=ko#start',
    settings: { disableCSSFileLoading: true, disableJavaScriptFileLoading: true },
  });
  try {
    const responses = {
      '/api/state': { model: null, session_id: 'picker-test', version: 'test' },
      '/api/models': { models: [] },
    };
    page.fetch = async path => {
      assert.ok(Object.hasOwn(responses, path), 'Unexpected picker API request: ' + path);
      return { ok: true, json: async () => responses[path] };
    };
    page.document.write(html.replace(/<script[^>]*>[\s\S]*?<\/script>/g, ''));
    for (const file of scripts) page.eval(await readSource(file));
    await page.happyDOM.whenAsyncComplete();

    const picker = () => page.document.querySelector('#nwl-language');
    const current = () => page.document.querySelector('#nwl-current-language');
    assert.equal(picker().tagName, 'SELECT');
    assert.equal(picker().value, 'ko');
    assert.equal(current().lang, 'ko');
    assert.equal(current().textContent, page.NWLI18n.languages.ko);
    assert.ok(page.document.querySelector('.language-picker > .icon'));
    assert.ok(page.document.querySelector('.language-chevron > .icon'));
    picker().focus();
    picker().value = 'en';
    picker().dispatchEvent(new page.Event('change', { bubbles: true }));

    assert.equal(page.document.documentElement.lang, 'en');
    assert.equal(current().lang, 'en');
    assert.equal(current().textContent, 'English');
    assert.equal(page.document.querySelector('.language-compact').textContent, 'EN');
    assert.equal(picker().value, 'en');
    assert.equal(picker().getAttribute('aria-label'), 'Language');
    assert.equal(page.document.activeElement, picker());
    assert.deepEqual(Array.from(picker().options, option => option.value), ['auto', ...localeOrder]);
    assert.deepEqual(Array.from(picker().options, option => option.textContent.split(' (')[0]),
      ['Automatic', 'English', 'Korean', 'Japanese', 'Simplified Chinese', 'Spanish']);
    assert.equal(page.localStorage.getItem(storageKey), 'en');
    assert.equal(page.location.search, '?keep=yes');
  } finally {
    await page.happyDOM.close();
  }
}
const localeScripts = scripts.filter(file => /^i18n(?:-[\w-]+)?\.js$/.test(file));
assert.equal(localeScripts[0], 'i18n.js', 'The locale runtime must load before the catalogs');
assert.equal(new Set(localeScripts).size, localeScripts.length, 'Locale assets must load only once');

const checkoutCatalogs = (await readdir(staticRoot)).filter(file => /^i18n-[\w-]+\.js$/.test(file));
const filesInPage = localeScripts.slice(1);
const catalogProblems = [];
for (const file of checkoutCatalogs) {
  if (!filesInPage.includes(file)) catalogProblems.push(file + ' is missing from index.html');
}
for (const file of filesInPage) {
  if (!checkoutCatalogs.includes(file)) catalogProblems.push(file + ' is referenced by index.html and missing from disk');
}
assert.ok(filesInPage.length, 'The workbench must load translations');

const browser = createBrowser({ language: 'es-MX' });
const i18n = browser.window.NWLI18n;
const placeholderNames = text => [...new Set(
  Array.from(text.matchAll(/\{([a-zA-Z]\w*)\}/g), ([, name]) => name),
)].sort().join(',');
const catalogs = new Map();
let catalogFile = '';
browser.window.NWLI18n = {
  ...i18n,
  register(domain, messages) {
    assert.ok(Object.keys(messages).length, catalogFile + ' must register a nonempty catalog');
    catalogs.set(domain, messages);
    for (const [source, localized] of Object.entries(messages)) {
      const label = `${catalogFile}: ${JSON.stringify(source)}`;
      if (!Array.isArray(localized) || localized.length !== localeOrder.length - 1) {
        catalogProblems.push(label + ' must provide four translations');
        continue;
      }
      for (const [index, locale] of localeOrder.slice(1).entries()) {
        const translated = localized[index];
        if (typeof translated !== 'string' || !translated.trim()) {
          catalogProblems.push(`${label} has no ${locale} translation`);
        } else if (placeholderNames(source) !== placeholderNames(translated)) {
          catalogProblems.push(`${label} changes named placeholders for ${locale}`);
        }
      }
    }
    i18n.register(domain, messages);
  },
};
for (const file of filesInPage.filter(name => checkoutCatalogs.includes(name))) {
  catalogFile = file;
  const before = catalogs.size;
  browser.evaluate(await readSource(file), file);
  if (catalogs.size === before) catalogProblems.push(file + ' registers no translations');
}
const literalContext = vm.createContext({});
for (const file of scripts.filter(name => !localeScripts.includes(name))) {
  const source = await readSource(file);
  // Check direct literal lookups as well as the catalog shape. Dynamic
  // messages and unknown diagnostics retain the runtime fallback.
  const bindings = source.matchAll(/const (\w+)\s*=\s*[\w.]+\??\.translator\(['"]([\w-]+)['"]\)/g);
  for (const [, binding, domain] of bindings) {
    const messages = catalogs.get(domain);
    if (!messages) {
      catalogProblems.push(`${file} uses an unregistered locale domain ${domain}`);
      continue;
    }
    const calls = source.matchAll(/\b(\w+)\(\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')\s*[,)]/g);
    for (const [, name, literal] of calls) {
      if (name !== binding) continue;
      // Only a matched quoted string is parsed, including JS escapes such as \xb7.
      const key = vm.runInContext(literal, literalContext);
      if (!Object.hasOwn(messages, key)) {
        catalogProblems.push(`${file} uses a missing ${domain} translation for ${literal}`);
      }
    }
  }
}

// Exercise the real formatter and renderer together. A translated accessible
// name interpolates a model identifier supplied by the API.
browser.evaluate(await readSource('library.js'), 'library.js');
const modelId = 'org/<img src="fixture" data-injected="1"> {repo} & 4';
const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
const library = browser.window.NWLLibrary({
  api: async url => {
    assert.match(url, /^\/hub\/search\?/);
    return { models: [{ id: modelId }] };
  },
  state: { tab: 'library', models: [] },
  esc: escapeHtml,
  icon: () => '',
  render() {},
});
library.view();
const submit = browser.listeners.get('submit');
submit({ target: { id: 'library-search', closest: () => true }, preventDefault() {} });
await new Promise(resolve => setImmediate(resolve));
const view = library.view();
const translatedName = i18n.translator('library')('Review files {repo}', { repo: modelId });
assert.ok(catalogs.has('library'), 'The library renderer must load with its locale catalog');
assert.ok(translatedName.includes(modelId), 'Interpolation preserves model text and braces');
assert.ok(view.includes(`aria-label="${escapeHtml(translatedName)}"`));
assert.ok(view.includes(`<strong>${escapeHtml(modelId)}</strong>`));
assert.ok(!view.includes('<img'), 'A model identifier cannot inject markup into a translated label');
assert.ok(!view.includes('data-injected="1"'), 'A model identifier cannot inject an attribute');

assert.deepEqual(catalogProblems, [], 'Locale catalog integrity');
const size = [...catalogs.values()].reduce((count, entries) => count + Object.keys(entries).length, 0);
console.log(`Locale contracts passed for ${catalogs.size} catalogs and ${size} message keys.`);
