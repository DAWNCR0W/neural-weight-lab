/** Same-document workbench history, including rapid browser traversal. */
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';

const source = await readFile(new URL('../../neural_weight_lab/static/routes.js', import.meta.url), 'utf8');
const origin = 'http://127.0.0.1:8765';
const cycle = () => new Promise(resolve => setImmediate(resolve));

function setup(path = '/', {model = true, beforeSet} = {}) {
  const entries = [{url: new URL(path, origin), state: null}];
  const state = {tab: 'start', busy: false, server: {session_id: model ? 'session-one' : null, model}};
  const calls = [];
  const storage = new Map();
  const handlers = new Map();
  const timers = new Map();
  let timer = 0;
  let position = 0;

  function write(value, next) {
    return {url: next === undefined ? entries[position].url : new URL(next, entries[position].url), state: value};
  }
  function dispatch(type) {
    for (const callback of handlers.get(type) || []) callback({type});
  }
  function step(direction) {
    const previous = entries[position].url.hash;
    const next = position + direction;
    if (next < 0 || next >= entries.length) return;
    position = next;
    dispatch('popstate');
    if (previous !== entries[position].url.hash) dispatch('hashchange');
  }

  const history = {
    get state() { return entries[position].state; },
    pushState(value, _title, url) {
      const entry = write(value, url);
      entries.splice(++position, entries.length, entry);
    },
    replaceState(value, _title, url) { entries[position] = write(value, url); },
    back() { step(-1); },
    forward() { step(1); },
  };
  const window = {
    get location() { return entries[position].url; },
    history,
    sessionStorage: {getItem: key => storage.get(key)},
    addEventListener(type, callback) {
      if (!handlers.has(type)) handlers.set(type, []);
      handlers.get(type).push(callback);
    },
    setTimeout(callback) {
      timers.set(++timer, callback);
      return timer;
    },
    clearTimeout(id) { timers.delete(id); },
  };
  vm.runInNewContext(source, {window}, {filename: 'routes.js'});
  const routes = window.NWLRoutes({
    state,
    async setTab(tab, hash) {
      calls.push([tab, hash]);
      if (beforeSet) await beforeSet(tab);
      state.tab = tab;
      routes.sync();
    },
    async action(navigate) {
      assert.equal(state.busy, false);
      state.busy = true;
      try { await navigate(); }
      finally { state.busy = false; }
    },
  });
  const visit = tab => {
    state.tab = tab;
    routes.sync();
  };
  return {
    entries, state, window, history, routes, visit, calls, storage, timers, dispatch,
    runTimers() {
      const callbacks = [...timers.values()];
      timers.clear();
      callbacks.forEach(callback => callback());
    },
  };
}

{
  const h = setup('/?lang=ja&private=omitted#studio-ko-example');
  h.window.NWLI18n = {linkLocale: 'ja'};
  assert.equal(h.routes.initial(), 'studio');
  h.state.prompt = ' model input < & > ';
  h.visit('studio');
  assert.equal(h.window.location.hash, '#studio-ko-example');
  assert.equal(h.window.location.search, '?lang=ja&private=omitted');
  assert.equal(h.entries.length, 1);
  h.visit('explorer');
  h.visit('history');
  h.routes.sync();
  assert.deepEqual(h.entries.map(entry => entry.url.hash), ['#studio-ko-example', '#explorer', '#history']);
  assert.equal(h.entries[1].url.search, '?lang=ja');
  assert.equal(h.entries[2].url.search, '?lang=ja');
  assert.deepEqual(Object.keys(h.history.state), ['nwlRouteSession']);
  assert.equal(JSON.stringify(h.entries).includes(h.state.prompt), false);
  h.history.back();
  await cycle();
  h.history.back();
  await cycle();
  h.history.forward();
  await cycle();
  assert.deepEqual(h.calls, [
    ['explorer', '#explorer'], ['studio', '#studio-ko-example'], ['explorer', '#explorer'],
  ]);
  assert.equal(h.entries.length, 3, 'Traversing history never creates more entries');
  assert.equal(h.state.prompt, ' model input < & > ');
  assert.equal(h.window.location.hash, '#explorer');
}

{
  const h = setup('/#library-en');
  h.window.NWLI18n = {linkLocale: 'en'};
  h.visit('library');
  h.visit('convert');
  assert.equal(h.window.location.search, '?lang=en');
  h.window.NWLI18n.linkLocale = null;
  h.visit('start');
  assert.equal(h.window.location.search, '', 'A manual choice ends the override');
}

{
  const h = setup('/#history');
  assert.equal(h.routes.initial(), 'history');
  h.visit('history');
  assert.equal(h.entries.length, 1);
  const empty = setup('/#explorer', {model: false});
  assert.equal(empty.routes.initial(), 'start');
  empty.visit('start');
  assert.equal(empty.window.location.hash, '#start');
  empty.visit('library');
  empty.visit('experiments');
  empty.history.back();
  await cycle();
  empty.history.back();
  await cycle();
  assert.deepEqual(empty.calls, [['library', '#library'], ['start', '#start']]);
  assert.equal(setup('/#library-zh-CN', {model: false}).routes.initial(), 'library');
  assert.equal(setup('/#unexpected', {model: false}).routes.initial(), 'start');
}

{
  const h = setup();
  h.visit('start');
  h.visit('atlas');
  h.storage.set('nwl.atlas.mode', 'exact');
  h.history.replaceState(null, '', '#atlas-exact');
  h.routes.sync();
  assert.equal(h.history.state.nwlRouteSession, h.state.server.session_id);
  assert.deepEqual(h.entries.map(entry => entry.url.hash), ['', '#atlas-exact']);
  h.visit('history');
  h.history.back();
  await cycle();
  assert.deepEqual(h.calls, [['atlas', '#atlas-exact']]);
  assert.equal(h.window.location.hash, '#atlas-exact');
  assert.equal(h.entries.length, 3);
}

{
  const h = setup();
  ['start', 'studio', 'explorer', 'history'].forEach(h.visit);
  h.state.busy = true;
  h.history.back();
  h.history.back();
  h.routes.sync();
  assert.equal(h.timers.size, 1);
  assert.deepEqual(h.calls, []);
  assert.equal(h.window.location.hash, '#studio');
  h.state.busy = false;
  h.runTimers();
  await cycle();
  assert.deepEqual(h.calls, [['studio', '#studio']]);
  assert.equal(h.entries.length, 4);
}

{
  const h = setup();
  ['start', 'studio', 'explorer', 'history'].forEach(h.visit);
  h.state.busy = true;
  h.history.back();
  h.state.server.session_id = 'session-two';
  h.visit('start');
  h.state.busy = false;
  assert.equal(h.timers.size, 0);
  h.history.back();
  await cycle();
  assert.deepEqual(h.calls, []);
  assert.equal(h.state.tab, 'start');
  assert.equal(h.window.location.hash, '#start');
  assert.equal(h.history.state.nwlRouteSession, 'session-two');
}

{
  let release;
  const delayed = new Promise(resolve => { release = resolve; });
  const h = setup('/', {beforeSet: tab => tab === 'explorer' ? delayed : undefined});
  ['start', 'studio', 'explorer', 'history'].forEach(h.visit);
  h.history.back();
  h.history.back();
  release();
  await cycle();
  assert.deepEqual(h.calls, [['explorer', '#explorer'], ['studio', '#studio']]);
  assert.equal(h.window.location.hash, '#studio');
  assert.equal(h.state.tab, 'studio');
  assert.equal(h.entries.length, 4);
}

{
  const h = setup();
  ['start', 'atlas', 'explorer'].forEach(h.visit);
  h.state.busy = true;
  h.dispatch('hashchange');
  h.visit('atlas');
  h.state.busy = false;
  h.runTimers();
  await cycle();
  assert.equal(h.window.location.hash, '#atlas');
  assert.equal(h.state.tab, 'atlas', 'Delayed hashchange cannot reverse a newer navigation');
  assert.deepEqual(h.calls, []);
}

console.log('Workbench Back/Forward, deep links, and session guards passed');
