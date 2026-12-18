// agen1's browser. The Python side sends one JSON request a line on stdin and gets one JSON reply a
// line on stdout. Each agent has its own tab. With "show", a window with an address bar shows the
// tabs, and the user can open their own.
//
// What agents cannot do is decided here, not in their prompts: no private addresses, sign-ins,
// form posts, downloads, uploads, or permissions, and nothing on a page that asks for a human.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const { app, BaseWindow, WebContentsView, ipcMain, session } = require('electron');
const { privateAddress, privateHost } = require('./hosts.js');

const options = { show: false, allowLocal: false, blockedHosts: [], search: 'https://duckduckgo.com/?q={query}', ...JSON.parse(process.env.AGEN1_BROWSER_OPTIONS || '{}') };
const PAGE_SCRIPT = fs.readFileSync(path.join(__dirname, 'page.js'), 'utf8');
const WORLD = 1717;
const LOAD_TIMEOUT = 25000;
const SAME_HOST_PAUSE = 1000;
const MAX_AGENT_TABS = 8;
const BAR = 76;
const USER = 'you';

const tabs = new Map();
const lastVisit = new Map();
let window = null;
let bar = null;
let current = null;

const pause = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
const send = (message) => process.stdout.write(`${JSON.stringify(message)}\n`);

// --- What may be opened ------------------------------------------------------------------------

async function refusal(url, ses) {
  let parsed;
  try { parsed = new URL(url); } catch { return 'it is not a valid address'; }
  if (['data:', 'blob:', 'about:'].includes(parsed.protocol)) return '';
  if (!['http:', 'https:', 'ws:', 'wss:'].includes(parsed.protocol)) return `${parsed.protocol} addresses are not opened`;
  if (options.blockedHosts.includes(parsed.hostname)) return `${parsed.hostname} belongs to this computer's own services`;
  if (options.allowLocal) return '';
  if (privateHost(parsed.hostname)) return `${parsed.hostname} is on this computer or its private network`;
  try {
    // A public name can point at a private address.
    const { endpoints } = await ses.resolveHost(parsed.hostname);
    if (endpoints.some((endpoint) => privateAddress(endpoint.address))) return `${parsed.hostname} points to a private network address`;
  } catch { /* An unknown name fails when it is requested; behind a proxy, names are resolved there. */ }
  return '';
}

function guarded(name, agents) {
  const ses = session.fromPartition(name);
  ses.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  ses.setPermissionCheckHandler(() => false);
  ses.setDevicePermissionHandler(() => false);
  if (!agents) return ses;
  ses.webRequest.onBeforeRequest((details, callback) => {
    const tab = [...tabs.values()].find((t) => t.contents.id === details.webContentsId);
    const top = details.resourceType === 'mainFrame';
    if (top && details.method !== 'GET') {
      if (tab) tab.refused = 'it would submit a form, and agen1 only reads';
      callback({ cancel: true });
      return;
    }
    refusal(details.url, ses).then((reason) => {
      if (reason && top && tab) tab.refused = reason;
      callback({ cancel: Boolean(reason) });
    }, () => callback({ cancel: true }));
  });
  // Papers and data files are fetched by the tools that can read them, not shown in a viewer here.
  ses.webRequest.onHeadersReceived((details, callback) => {
    const header = Object.entries(details.responseHeaders || {}).find(([key]) => key.toLowerCase() === 'content-type');
    const type = header ? String(header[1][0]).split(';')[0].trim().toLowerCase() : '';
    const tab = [...tabs.values()].find((t) => t.contents.id === details.webContentsId);
    const file = details.resourceType === 'mainFrame' && details.statusCode < 300 && type && !/^text\/|html|xml|json/.test(type);
    if (file && tab) tab.download = { url: details.url, type };
    callback({ cancel: Boolean(file) });
  });
  ses.on('will-download', (event, item, contents) => {
    event.preventDefault();
    const tab = [...tabs.values()].find((t) => t.contents === contents);
    if (tab) tab.download = { url: item.getURL(), type: item.getMimeType() };
  });
  return ses;
}

// --- Tabs ----------------------------------------------------------------------------------------

function layout() {
  if (!window) return;
  const { width, height } = window.getContentBounds();
  if (bar) bar.setBounds({ x: 0, y: 0, width, height: BAR });
  for (const tab of tabs.values()) {
    const top = bar ? BAR : 0;
    tab.view.setBounds({ x: 0, y: top, width, height: Math.max(100, height - top) });
    tab.view.setVisible(!bar || tab === current);
  }
}

function showState() {
  if (!bar || bar.webContents.isDestroyed()) return;
  bar.webContents.send('state', {
    tabs: [...tabs.values()].map((t) => ({ name: t.name, title: t.contents.getTitle() || 'New tab', current: t === current, agent: t.agent })),
    url: current ? current.contents.getURL() : '', loading: Boolean(current && current.contents.isLoading()), agent: Boolean(current && current.agent),
    back: Boolean(current && current.contents.navigationHistory.canGoBack()), forward: Boolean(current && current.contents.navigationHistory.canGoForward()),
  });
}

function closeTab(tab) {
  tabs.delete(tab.name);
  window.contentView.removeChildView(tab.view);
  tab.contents.close();
  if (current === tab) current = [...tabs.values()].at(-1) || null;
  layout();
  showState();
}

function makeTab(name, agent) {
  if (agent) {
    const old = [...tabs.values()].filter((t) => t.agent).sort((a, b) => a.used - b.used);
    if (old.length >= MAX_AGENT_TABS) closeTab(old[0]);
  }
  const view = new WebContentsView({
    webPreferences: {
      partition: agent ? 'agents' : 'you', sandbox: true, contextIsolation: true, nodeIntegration: false, webviewTag: false,
      backgroundThrottling: false, autoplayPolicy: 'document-user-activation-required', spellcheck: false,
    },
  });
  const contents = view.webContents;
  const tab = { name, view, contents, agent, used: Date.now(), status: 0, refused: '', download: null, blocked: false };
  if (agent) contents.setAudioMuted(true);
  contents.setWindowOpenHandler(({ url }) => {
    // New windows open in the same tab; addresses are checked like any other.
    if (/^https?:/.test(url)) setImmediate(() => contents.loadURL(url).catch(() => {}));
    return { action: 'deny' };
  });
  contents.on('will-navigate', (event) => { if (!/^https?:/.test(event.url)) event.preventDefault(); });
  contents.on('did-navigate', (_event, _url, status) => { tab.status = status; });
  contents.on('login', (event, _details, _info, callback) => { event.preventDefault(); callback(); });
  // A page cannot hold its tab with "Leave site?".
  contents.on('will-prevent-unload', (event) => event.preventDefault());
  for (const event of ['did-navigate', 'did-navigate-in-page', 'page-title-updated', 'did-start-loading', 'did-stop-loading']) contents.on(event, showState);
  tabs.set(name, tab);
  window.contentView.addChildView(view);
  if (!current || !agent) current = tab;
  layout();
  showState();
  return tab;
}

// gesture: what the agent does counts as a visitor's action, so that Back returns to the page before it.
const run = (tab, code, gesture = false) => tab.contents.executeJavaScriptInIsolatedWorld(WORLD, [{ code: `${PAGE_SCRIPT}\n${code}` }], gesture);

async function settled(tab, deadline) {
  // A click may start loading a moment later.
  await pause(150);
  while (tab.contents.isLoading() && Date.now() < deadline) await pause(100);
  // Pages built by scripts keep changing after they load: wait until the text stands still.
  let last = -1;
  let still = 0;
  const patience = Math.min(deadline, Date.now() + 6000);
  while (still < 3 && Date.now() < patience && !tab.refused && !tab.download) {
    const size = await Promise.race([run(tab, 'agen1.size()').catch(() => -1), pause(2000).then(() => -1)]);
    still = size === last && size > 0 ? still + 1 : 0;
    last = size;
    await pause(200);
  }
}

async function state(tab, limit = 200000) {
  if (tab.refused) {
    const reason = tab.refused;
    tab.refused = '';
    throw new Error(`The browser did not open the page: ${reason}`);
  }
  if (tab.download) {
    const file = tab.download;
    tab.download = null;
    return { file: file.url, type: file.type };
  }
  const page = await run(tab, `agen1.state(${Number(limit)})`);
  tab.blocked = page.blocked || [401, 403, 429].includes(tab.status);
  return { ...page, status: tab.status, blocked: tab.blocked };
}

async function open(tab, url) {
  if (!/^https?:\/\//i.test(url)) throw new Error('Give a full http:// or https:// address');
  const reason = await refusal(url, tab.contents.session);
  if (reason) throw new Error(`The browser did not open the page: ${reason}`);
  const { hostname } = new URL(url);
  const turn = Math.max(Date.now(), (lastVisit.get(hostname) || 0) + SAME_HOST_PAUSE);
  lastVisit.set(hostname, turn);
  await pause(turn - Date.now());
  Object.assign(tab, { refused: '', download: null, status: 0, blocked: false });
  const deadline = Date.now() + LOAD_TIMEOUT;
  let problem = null;
  const loading = tab.contents.loadURL(url).catch((error) => { problem = error; });
  await Promise.race([loading, pause(LOAD_TIMEOUT)]);
  // ERR_ABORTED: the page redirected itself, or turned out to be a file. What is there now counts.
  if (problem && !tab.refused && !tab.download && problem.code !== 'ERR_ABORTED') throw new Error(`The page did not load: ${problem.code || problem.message}`);
  if (!tab.refused && !tab.download) await settled(tab, deadline);
}

// --- Requests from Python ----------------------------------------------------------------------

async function handle({ op, tab: name, args = {} }) {
  if (op === 'ping') return { version: app.getVersion(), electron: process.versions.electron, chrome: process.versions.chrome };
  if (op === 'close') {
    if (tabs.has(name)) closeTab(tabs.get(name));
    return { closed: true };
  }
  const opens = op === 'open' || op === 'search';
  const tab = tabs.get(name) || (opens ? makeTab(name, true) : null);
  if (!tab) throw new Error('No page is open; open one first');
  tab.used = Date.now();
  if (op === 'open') await open(tab, args.url);
  else if (op === 'search') {
    await open(tab, options.search.replace('{query}', encodeURIComponent(args.query)));
    const found = await run(tab, `agen1.results(${Number(args.limit) || 10})`);
    tab.blocked = found.blocked || [401, 403, 429].includes(tab.status);
    return { ...found, status: tab.status, blocked: tab.blocked };
  } else if (op === 'back') {
    if (!tab.contents.navigationHistory.canGoBack()) throw new Error('There is no earlier page');
    tab.contents.navigationHistory.goBack();
    await settled(tab, Date.now() + LOAD_TIMEOUT);
  } else if (['click', 'type', 'scroll'].includes(op)) {
    if (tab.blocked && op !== 'scroll') throw new Error('This page asks for a human visitor, and agen1 does not get past such checks. Open another source');
    const call = {
      click: () => `agen1.click(${Number(args.element)})`,
      type: () => `agen1.type(${Number(args.element)}, ${JSON.stringify(String(args.text))}, ${Boolean(args.submit)})`,
      scroll: () => `agen1.scroll(${JSON.stringify(args.direction)})`,
    }[op]();
    // Errors come back as values: Electron hides the message of one thrown in a page.
    const done = await run(tab, `(() => { try { return { value: ${call} }; } catch (error) { return { error: error.message }; } })()`, true);
    if (done.error) throw new Error(done.error);
    await settled(tab, Date.now() + LOAD_TIMEOUT);
  } else if (op !== 'read') throw new Error(`Unknown request ${op}`);
  return state(tab, args.limit);
}

// --- The window ------------------------------------------------------------------------------------

function address(text) {
  const value = text.trim();
  if (/^https?:\/\//i.test(value)) return value;
  if (/^[\w-]+(\.[\w-]+)+(:\d+)?(\/\S*)?$/.test(value)) return `https://${value}`;
  return options.search.replace('{query}', encodeURIComponent(value));
}

function makeBar() {
  bar = new WebContentsView({ webPreferences: { preload: path.join(__dirname, 'bar-preload.js'), sandbox: true, contextIsolation: true, nodeIntegration: false } });
  window.contentView.addChildView(bar);
  bar.webContents.on('will-navigate', (event) => event.preventDefault());
  bar.webContents.on('did-finish-load', showState);
  bar.webContents.loadFile(path.join(__dirname, 'bar.html'));
  const actions = {
    go: (text) => {
      // Typing an address while an agent's tab is shown opens it in the user's own tab instead.
      const tab = current && !current.agent ? current : makeTab(`${USER}-${Date.now()}`, false);
      current = tab;
      tab.contents.loadURL(address(String(text))).catch(() => {});
      layout();
    },
    new: () => { makeTab(`${USER}-${Date.now()}`, false); },
    select: (name) => { if (tabs.has(name)) { current = tabs.get(name); layout(); } },
    close: (name) => { if (tabs.has(name)) closeTab(tabs.get(name)); },
    back: () => { if (current && !current.agent) current.contents.navigationHistory.goBack(); },
    forward: () => { if (current && !current.agent) current.contents.navigationHistory.goForward(); },
    reload: () => { if (current && !current.agent) current.contents.reload(); },
  };
  ipcMain.on('do', (event, action, value) => {
    if (event.sender !== bar.webContents || !Object.hasOwn(actions, action)) return;
    actions[action](value);
    showState();
  });
}

app.setPath('userData', options.profile || path.join(app.getPath('temp'), `agen1-browser-${process.pid}`));
if (!options.show) {
  if (process.platform === 'darwin') app.setActivationPolicy('accessory');
  if (process.platform === 'linux' && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY) app.commandLine.appendSwitch('ozone-platform', 'headless');
}
// Programs on this computer must not be able to take the browser over.
app.commandLine.removeSwitch('remote-debugging-port');
app.on('window-all-closed', () => app.quit());

app.whenReady().then(() => {
  guarded('agents', true);
  guarded('you', false);
  window = new BaseWindow({ width: 1280, height: 900, show: options.show, title: 'agen1 browser' });
  window.on('resize', layout);
  if (options.show) {
    makeBar();
    if (options.home) makeTab(`${USER}-home`, false).contents.loadURL(address(options.home)).catch(() => {});
  }
  layout();
  const input = readline.createInterface({ input: process.stdin });
  input.on('line', (line) => {
    let request;
    try { request = JSON.parse(line); } catch { return; }
    if (request.op === 'quit') { app.quit(); return; }
    handle(request).then((result) => send({ id: request.id, ok: true, result }), (error) => send({ id: request.id, ok: false, error: String((error && error.message) || error) }));
  });
  // The agen1 that started it is gone.
  input.on('close', () => app.quit());
  send({ ready: true });
});
