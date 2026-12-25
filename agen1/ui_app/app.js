"use strict";
// The page of `agen1 ui`. Every few seconds it asks the server what changed, and it touches only that, so an open
// step stays open and selected text stays selected. What comes from a run is put in as text, never as HTML.

// --- Small helpers ----------------------------------------------------------------------------------

const $ = id => document.getElementById(id);
const enc = encodeURIComponent;

function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") node.className = value;
    else if (typeof value === "function") node.addEventListener(name, value);
    else if (value === true) node[name] = true;
    else node.setAttribute(name, value);
  }
  node.append(...children.flat().filter(child => child !== null && child !== undefined && child !== false && child !== ""));
  return node;
}

function put(node, text) {
  text = String(text ?? "");
  if (node.textContent !== text) node.textContent = text;
}

function show(node, visible) {
  if (node.hidden === Boolean(visible)) node.hidden = !visible;
}

// Children of `parent`, one for each item, made once and then updated in place.
function list(parent, items, key, make, update) {
  const known = parent.known || (parent.known = new Map()), wanted = new Set();
  let at = parent.firstElementChild;
  for (const item of items) {
    const id = key(item);
    wanted.add(id);
    let node = known.get(id);
    if (!node) known.set(id, node = make(item));
    if (update) update(node, item);
    if (node === at) at = at.nextElementSibling;
    else parent.insertBefore(node, at);
  }
  for (const [id, node] of known) if (!wanted.has(id)) { node.remove(); known.delete(id); }
}

// The key comes in the address, also in that of a page which is open already. It is kept here, where only this page
// can read it, and need not stay on screen.
function takeKey() {
  const given = location.hash.match(/^#key=([\w-]+)(.*)$/);
  if (!given) return;
  localStorage.setItem("key", given[1]);
  history.replaceState(null, "", location.pathname + (given[2] ? `#${given[2]}` : ""));
}

async function api(path, body) {
  const headers = { "X-Agen1": localStorage.getItem("key") || "" };
  const response = await fetch(path, body === undefined ? { headers } : { method: "POST", headers, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || response.statusText), { code: response.status });
  return data;
}

let toastTimer;
function toast(text, bad) {
  const box = $("toast");
  box.textContent = text;
  box.className = bad ? "on bad" : "on";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.className = ""; }, bad ? 9000 : 4000);
}

// Do what a button is for: once at a time, and with the reason on screen when it cannot be done.
async function act(button, work) {
  button.disabled = true;
  try { await work(); } catch (error) { toast(error.message, true); } finally { button.disabled = false; }
}

const SVG = "http://www.w3.org/2000/svg";
const SHAPES = {
  done: '<circle cx="8" cy="8" r="7.5" fill="currentColor"/><path d="M4.6 8.3l2.3 2.3 4.5-5" fill="none" stroke="var(--card)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
  failed: '<circle cx="8" cy="8" r="7.5" fill="currentColor"/><path d="M5.4 5.4l5.2 5.2M10.6 5.4l-5.2 5.2" stroke="var(--card)" stroke-width="1.8" stroke-linecap="round"/>',
  incomplete: '<circle cx="8" cy="8" r="6.7" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M8 1.3a6.7 6.7 0 0 1 0 13.4z" fill="currentColor"/>',
  running: '<circle cx="8" cy="8" r="6.4" fill="none" stroke="currentColor" stroke-width="2" opacity=".25"/><path d="M8 1.6A6.4 6.4 0 0 1 14.4 8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  refuted: '<circle cx="8" cy="8" r="6.7" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>',
  stopped: '<circle cx="8" cy="8" r="6.7" fill="none" stroke="currentColor" stroke-width="1.6"/><rect x="5.6" y="5.6" width="4.8" height="4.8" rx=".8" fill="currentColor"/>',
  planned: '<circle cx="8" cy="8" r="6.7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="2.6 2.6"/>',
};
const STATUS = { running: "Working", done: "Done", failed: "Failed", incomplete: "Not finished", stopped: "Stopped", planned: "Planned" };

function mark(status, label) {
  const node = el("span", { class: "mark", role: "img" });
  setMark(node, status, label);
  return node;
}

function setMark(node, status, label = STATUS[status]) {
  if (node.dataset.is === status && node.title === label) return;
  node.dataset.is = status;
  node.title = label;
  node.setAttribute("aria-label", label);
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.innerHTML = SHAPES[status];  // one of the shapes above
  node.replaceChildren(svg);
}

// --- Words ------------------------------------------------------------------------------------------

function duration(seconds) {
  seconds = Math.max(0, Math.round(seconds || 0));
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return `${hours} h` + (minutes % 60 ? ` ${minutes % 60} min` : "");
  return `${Math.floor(hours / 24)} days` + (hours % 24 ? ` ${hours % 24} h` : "");
}

const clock = time => new Date(time * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

function ago(time) {
  const seconds = Date.now() / 1000 - time;
  if (seconds < 60) return "just now";
  return seconds < 2 * 86400 ? `${duration(seconds < 3600 ? seconds : Math.round(seconds / 3600) * 3600)} ago` : new Date(time * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

const count = (number, noun, plural) => `${number.toLocaleString()} ${number === 1 ? noun : plural || noun + "s"}`;
const short = number => Math.abs(number) >= 1e6 ? `${(number / 1e6).toFixed(1)}M` : Math.abs(number) >= 1e4 ? `${Math.round(number / 1e3)}k` : number.toLocaleString();
const figure = value => typeof value !== "number" ? "–" : Number.isInteger(value) ? value.toLocaleString() : Number(value.toPrecision(4)).toString();

const WHO = { direct: "Direct search", extractor: "Reader", "self-review": "Self-review", reproduction: "Repeat check" };
function who(agent) {
  const name = agent.replace(/-/g, " ");
  return WHO[agent] || name[0].toUpperCase() + name.slice(1);
}

// What a tool is doing, or was when it failed or was stopped, and what it did.
const VERBS = {
  shell: ["Running", "Ran"], start_process: ["Starting", "Started"], stop_process: ["Stopping", "Stopped"], process_status: ["Looking at", "Looked at"], wait: ["Waiting for", "Waited for"],
  write_file: ["Writing", "Wrote"], append_file: ["Writing", "Added to"], edit_file: ["Editing", "Edited"], read_file: ["Reading", "Read"], list_files: ["Listing the files", "Listed the files"],
  search_papers: ["Searching papers for", "Searched papers for"], search_arxiv: ["Searching arXiv for", "Searched arXiv for"], search_web: ["Searching the web for", "Searched the web for"],
  fetch_page: ["Opening", "Opened"], browse: ["Opening", "Opened"], click: ["Clicking", "Clicked"], type_text: ["Typing", "Typed"], scroll: ["Scrolling", "Scrolled"], go_back: ["Going back", "Went back"],
  download_paper: ["Downloading", "Downloaded"], read_source: ["Reading", "Read"], read_material: ["Reading your file", "Read your file"], list_materials: ["Listing your files", "Listed your files"],
  recall: ["Recalling", "Recalled"], note: ["Noting", "Noted"], run_benchmarks: ["Running the benchmarks", "Ran the benchmarks"], record_result: ["Recording the result of", "Recorded the result of"],
  amend_criterion: ["Correcting the criterion of", "Corrected the criterion of"], add_figure: ["Adding the figure", "Added the figure"], add_table: ["Adding the table", "Added the table"],
  propose: ["Proposing", "Proposed"], finish: ["Finishing:", "Finished:"], ask: ["Asking other models:", "Asked other models:"],
};
function phrase(step) {
  if (step.kind !== "tool") return step.text;
  const verb = VERBS[step.tool] || [step.tool, step.tool];
  return `${verb[step.state === "ok" ? 1 : 0]} ${step.text || ""}`.trim();
}

// How sure the lab can be, from least to most, and how each of its questions is to be settled.
const SURE = ["guess", "leaning", "fairly sure", "sure"];
const SETTLE = { read: "to be read up", measure: "to be measured", ask: "for others to judge" };
const capital = text => text ? text[0].toUpperCase() + text.slice(1) : "";
const PHASES = [["plan", "Plan"], ["research", "Research"], ["build", "Build"], ["paper", "Paper"], ["ideas", "Ideas"]];
const MODES = [["on", "On", "Finds another way when something fails, and goes on with its best idea until the time is up."], ["suggest", "Ask me", "Finds another way when something fails. What comes after the paper is your choice."],
  ["off", "Off", "Looks for no other ways, and ends when the paper is written."]];
const TIMES = [[.5, "30 minutes"], [1, "1 hour"], [2, "2 hours"], [4, "4 hours"], [8, "8 hours"], [12, "12 hours"], [24, "1 day"], [48, "2 days"]];

function timeSelect(hours, label) {
  const known = TIMES.some(([value]) => value === hours) ? TIMES : [...TIMES, [hours, duration(hours * 3600)]].sort((a, b) => a[0] - b[0]);
  return el("select", { "aria-label": label }, known.map(([value, text]) => el("option", { value: String(value), selected: value === hours }, text)));
}

function choice(label, options, chosen, change) {
  const node = el("div", { class: "choice", role: "group", "aria-label": label });
  node.set = value => { node.value = value; for (const button of node.children) button.setAttribute("aria-pressed", String(button.dataset.value === value)); };
  node.append(...options.map(([value, text]) => el("button", { type: "button", "data-value": value, click: () => { const before = node.value; node.set(value); if (change) change(value, before); } }, text)));
  node.set(chosen);
  return node;
}

// --- What a step holds ------------------------------------------------------------------------------

const LONGEST = 200000;
// Output as a terminal shows it: without colour codes, and with each progress bar only as it ended.
const plain = text => text.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").replace(/[^\n]*\r(?!\n)(?=[^\n])/g, "");

function block(label, text) {
  text = plain(String(text));
  const cut = text.length > LONGEST;
  return el("div", null, label && el("h5", null, label), el("pre", { tabindex: "0" }, cut ? text.slice(0, LONGEST) : text), cut && el("p", { class: "quiet" }, `The first ${LONGEST.toLocaleString()} of ${text.length.toLocaleString()} characters.`));
}

function link(url, text) {
  return /^https?:\/\//i.test(url || "") ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, text) : el("span", null, text);
}

// What an agent was asked to do. A long text shows its first lines until you want the rest.
function asked(text) {
  const words = el("div", { class: "asked cut" }, el("b", null, "Its task  "), text);
  const more = el("button", { type: "button", class: "link", hidden: true, click: () => put(more, words.classList.toggle("cut") ? "Show all of it" : "Show less") }, "Show all of it");
  requestAnimationFrame(() => show(more, words.scrollHeight > words.clientHeight + 2));
  return [words, more];
}

const LABELS = { output: "Output", log_tail: "End of its log", command: "Command", content: "Content", text: "Text", traceback: "Where it failed", args: "Input", results: "Results", old: "Before", new: "After", quote: "Quote", reason: "Reason", summary: "Summary", metrics: "Numbers" };
const named = key => LABELS[key] || key.replace(/_/g, " ").replace(/^./, letter => letter.toUpperCase());

// An input or an outcome: long texts as blocks, sources as links, and the short values on one line.
function values(data) {
  const line = [], parts = [];
  for (const [key, value] of Object.entries(data || {})) {
    if (value === null || value === "" || value === false || key === "progress" || key === "output_bytes" || key === "by") continue;
    if (Array.isArray(value) && value.length && value.every(item => item && item.by && typeof item.answer === "string"))
      parts.push(...value.map(item => block(`${item.by} said`, item.answer)));
    else if (Array.isArray(value) && value.length && value.every(item => item && typeof item === "object" && item.title && (item.url || item.id)))
      parts.push(el("div", null, el("h5", null, count(value.length, "source")), el("ul", null, value.map(item => el("li", null, link(item.url, item.title), item.year && el("span", { class: "quiet" }, ` ${item.year}`))))));
    else if (typeof value === "object") parts.push(block(named(key), JSON.stringify(value, null, 2)));
    else if (typeof value === "string" && (value.length > 90 || value.includes("\n") || key === "command")) parts.push(block(named(key), value));
    else line.push(`${named(key)}: ${value}`);
  }
  return [...parts, line.length ? el("p", { class: "quiet" }, line.join(" · ")) : null].filter(Boolean);
}

// --- One study --------------------------------------------------------------------------------------

class Study {
  constructor(name, tab) {
    this.name = name;
    this.path = `/api/run/${enc(name)}`;
    this.version = 0;
    this.epoch = "";
    this.jobs = new Map();
    this.full = new Map();
    this.events = new Map();
    this.openJobs = new Set();
    this.openSteps = new Set();
    // What you folded and unfolded: sessions by number, their phases as "2/build".
    this.folds = new Map();
    this.all = new Set();
    this.filter = "all";
    this.query = "";
    this.hours = 0;
    this.build();
    this.choose(tab || "work");
  }

  build() {
    this.title = el("h1");
    this.whole = el("button", { type: "button", class: "link", hidden: true, click: () => put(this.whole, this.title.classList.toggle("cut") ? "Show all of it" : "Show less") }, "Show all of it");
    this.line = el("p", { class: "quiet" });
    this.lineMark = mark("planned");
    this.steps = el("ol", { class: "phases" });
    this.belief = el("button", { type: "button", class: "belief", hidden: true, title: "What it thinks, and why", click: () => this.choose("thinking") }, el("b"), el("span"));
    this.modeText = el("p", { class: "quiet" });
    this.mode = choice("Autopilot", MODES, "on", (mode, before) => this.setMode(mode, before));
    this.card = el("section", { class: "card" });
    this.tabs = el("div", { class: "tabs", role: "tablist", keydown: event => {
      const all = [...this.tabs.children], to = all.indexOf(event.target) + ({ ArrowRight: 1, ArrowLeft: -1 }[event.key] || NaN);
      if (all[to]) { all[to].focus(); all[to].click(); }
    } });
    this.panels = {};
    this.numbers = {};
    for (const [id, text] of [["work", "Work"], ["thinking", "Thinking"], ["ideas", "Ideas"], ["results", "Results"], ["paper", "Paper"]]) {
      this.numbers[id] = el("span", { class: "number", hidden: true });
      this.tabs.append(el("button", { type: "button", role: "tab", id: `tab-${id}`, "data-tab": id, "aria-controls": `panel-${id}`, click: () => this.choose(id) }, text, this.numbers[id]));
      this.panels[id] = el("section", { class: "gap", role: "tabpanel", id: `panel-${id}`, "aria-labelledby": `tab-${id}`, hidden: true });
    }
    this.buildWork();
    this.buildIdeas();
    this.node = el("div", { class: "gap" },
      el("header", { class: "gap" }, el("div", null, this.title, this.whole), el("div", { class: "bar" }, this.lineMark, this.line), this.steps, this.belief),
      this.card,
      el("div", { class: "bar" }, el("b", null, "Autopilot"), this.mode, this.modeText),
      this.tabs, ...Object.values(this.panels));
  }

  choose(tab) {
    this.tab = this.panels[tab] ? tab : "work";
    for (const button of this.tabs.children) button.setAttribute("aria-selected", String(button.dataset.tab === this.tab));
    for (const [id, panel] of Object.entries(this.panels)) show(panel, id === this.tab);
    history.replaceState(null, "", `#/run/${enc(this.name)}/${this.tab}`);
    if (this.data) this.renderTab();
  }

  async load() {
    const data = await api(`${this.path}?since=${this.version}&epoch=${this.epoch}`);
    if (data.epoch !== this.epoch) {
      for (const store of [this.jobs, this.full, this.events, this.openJobs, this.openSteps]) store.clear();
      this.epoch = data.epoch;
    }
    const changed = data.activity.jobs;
    for (const job of changed) this.jobs.set(job.id, job);
    for (const id of this.jobs.keys()) if (id >= data.activity.total) this.jobs.delete(id);
    this.version = data.activity.version;
    this.skew = data.now - Date.now() / 1000;
    this.data = data;
    if (study === this && !this.node.isConnected) $("main").replaceChildren(this.node);
    this.render();
    await Promise.all(changed.filter(job => this.openJobs.has(job.id)).map(job => this.loadJob(job.id)));
  }

  get now() { return Date.now() / 1000 + this.skew; }
  get working() { return this.data.state === "working"; }
  // Whether the log is of the work going on. A run that is only just starting has the log of its last session.
  get going() { return this.working && !this.data.starting; }
  statusOf(job) { return job.status === "running" && !this.going ? "stopped" : job.status; }
  // How long a job took. One that is done in turns has the time of its turns, and that of the one going on.
  took(job) {
    const running = this.statusOf(job) === "running";
    if (job.worked !== undefined) return job.worked + (running ? this.now - (job.thinking || (job.last ? job.last.time : job.start)) : 0);
    return (job.end ?? (running ? this.now : job.last ? job.last.time : job.start)) - job.start;
  }

  async send(path, body) {
    const answer = await api(this.path + path, body);
    await refresh();
    return answer;
  }

  setMode(mode, before) {
    this.send("/autopilot", { mode }).catch(error => { this.mode.set(before); toast(error.message, true); });
  }

  // --- The top of the page -------------------------------------------------------------------

  render() {
    const { data } = this, { sessions } = data.activity, session = sessions[sessions.length - 1], { status } = data;
    if (this.title.textContent !== (data.topic || data.name)) {
      // Some questions are a whole proposal.
      put(this.title, data.topic || data.name);
      this.title.className = data.topic.length > 160 ? "long cut" : "";
    }
    if (this.title.classList.contains("cut") && this.title.isConnected) show(this.whole, this.title.scrollHeight > this.title.clientHeight + 2);
    document.title = (this.working ? "● " : "") + (data.topic || data.name).slice(0, 60) + " – agen1";
    const parts = [];
    if (this.working) {
      setMark(this.lineMark, "running", "Working");
      parts.push(data.stopping ? "Stopping" : data.starting ? "Starting" : "Working");
      if (status.session_remaining_seconds > 0 && status.phase !== "complete") parts.push(`${duration(status.session_remaining_seconds)} left`);
      if (session && this.going) parts.push(`started ${ago(session.start)}`);
    } else {
      setMark(this.lineMark, data.state === "finished" ? "done" : "stopped", data.state === "finished" ? "Finished" : "Stopped");
      parts.push(data.state === "finished" ? "Finished" : "Stopped");
      if (session) parts.push(ago(session.end || data.activity.seen));
      const spent = sessions.reduce((sum, s) => sum + (s.end ? s.end - s.start : 0), 0);
      if (spent > 60) parts.push(`${duration(spent)} of work`);
    }
    if (status.sources) parts.push(count(status.sources, "source"));
    if (status.tokens) parts.push(`${short(status.tokens)} tokens`);
    put(this.line, parts.join(" · "));
    this.renderPhases();
    show(this.belief, data.belief);
    if (data.belief) {
      put(this.belief.children[0], `${this.working ? "Thinks now" : "Its answer"} (${data.belief.sure === "guess" ? "a guess" : data.belief.sure})`);
      put(this.belief.children[1], data.belief.text);
    }
    if (!this.mode.contains(document.activeElement) || this.mode.value !== data.mode) this.mode.set(data.mode);
    put(this.modeText, MODES.find(([mode]) => mode === data.mode)[2]);
    this.openIdeas = data.ideas.filter(idea => idea.status === "new" || idea.status === "chosen").length;
    put(this.numbers.ideas, this.openIdeas);
    show(this.numbers.ideas, this.openIdeas);
    this.renderCard(session);
    this.renderTab();
  }

  // How far the iteration is that began with the latest plan: a session that goes on with it need not go through every phase.
  renderPhases() {
    const jobs = [...this.jobs.values()].filter(job => job.agent !== "engine"), since = jobs.reduce((n, job) => job.phase === "plan" ? Math.max(n, job.session) : n, 0);
    const reached = new Set(jobs.filter(job => job.session >= since).map(job => job.phase));
    const ended = !this.working, current = this.going ? this.data.activity.phase : "", last = Math.max(-1, ...[...reached].map(phase => PHASES.findIndex(([id]) => id === phase)));
    // The phase it stopped in did not come to its end.
    const items = PHASES.map(([id, text], i) => ({ id, text, is: id === current ? "running" : !reached.has(id) ? "planned" : i === last && this.data.state === "stopped" ? "stopped" : "done", skipped: !reached.has(id) && (i < last || ended) })).filter(item => !item.skipped);
    list(this.steps, items, item => item.id, item => el("li", null, mark(item.is), item.text), (node, item) => { node.dataset.is = item.is; setMark(node.firstChild, item.is); });
  }

  // One card says what is going on now and what you can do about it.
  renderCard(session) {
    const kind = this.data.state;
    if (this.cardKind !== kind) {
      this.cardKind = kind;
      // As much time as it had before, up to a working day.
      if (kind !== "working") this.hours = this.hours || TIMES.map(([hours]) => hours).findLast(hours => hours <= Math.min(8, Math.max(1, (session && session.hours || 2) * 1.01)));
      this.card.replaceChildren(...(kind === "working" ? this.workingCard() : this.restingCard(kind)));
    }
    if (kind === "working") {
      const running = [...this.jobs.values()].filter(job => this.statusOf(job) === "running" && job.agent !== "engine");
      list(this.nowList, running, job => job.id, job => el("li", null, mark("running"), el("span", { class: "what" }, el("b", null, who(job.agent)), el("button", { type: "button", class: "link", click: () => this.reveal(job.id) }, job.title)), el("span", { class: "facts" }), el("span", { class: "doing" })),
        (node, job) => { put(node.children[2], duration(this.took(job))); put(node.children[3], this.doing(job)); });
      show(this.idle, !running.length);
      put(this.idle, this.data.starting ? "Starting. This takes a moment." : "Between two tasks…");
      put(this.stopButton, this.data.stopping ? "Stop at once" : "Stop");
      show(this.stopNote, this.data.stopping);
    } else {
      const following = this.data.next || {};
      put(this.why, kind === "stopped" ? "It can go on where it was." : following.end ? `Why it ended: ${following.end}` : "The paper is written.");
      this.wish.placeholder = kind === "stopped" ? "Anything it should know? You can leave this empty." : this.data.mode === "on" ? "What should it do next? Leave it empty for its own best idea." : "What should it do next? Leave it empty to see its ideas.";
      show(this.wrong, this.data.error);
      put(this.wrong, this.data.error);
      if (this.rewrite) show(this.rewrite, this.data.status.model_synthesis === false);
    }
    list(this.told, this.data.messages.slice().reverse(), item => item.time + item.text, item => el("li", null, el("span", { class: "quiet" }, `${clock(Date.parse(item.time) / 1000)}  `), item.text));
    put(this.toldTitle, `You told the agents ${count(this.data.messages.length, "thing")}`);
    show(this.told.parentNode, this.data.messages.length);
  }

  doing(job) {
    if (job.thinking) return this.now - job.thinking > 3 ? `Thinking for ${duration(this.now - job.thinking)}` : "Thinking";
    return job.last ? (job.last.state === "failed" ? "Failed: " : "") + phrase(job.last) : "Getting started";
  }

  toldList() {
    this.told = el("ul");
    this.toldTitle = el("summary");
    return el("details", { class: "told" }, this.toldTitle, this.told);
  }

  workingCard() {
    this.nowList = el("ul", { class: "now" });
    this.idle = el("p", { class: "quiet" });
    this.stopNote = el("p", { class: "quiet" }, "It ends its work and writes the paper from what it has. You can also stop it at once, without a paper.");
    this.stopButton = el("button", { type: "button", class: "button small push", click: () => act(this.stopButton, async () => { await this.send("/stop", {}); await new Promise(done => setTimeout(done, 1500)); }) }, "Stop");
    const text = el("textarea", { rows: "1", placeholder: "Tell the agents something. They read it before their next step.", "aria-label": "Message to the agents" });
    const send = el("button", { type: "submit", class: "button" }, "Send");
    const form = el("form", { class: "say", submit: event => {
      event.preventDefault();
      if (text.value.trim()) act(send, async () => { await this.send("/message", { text: text.value }); text.value = ""; toast("Sent. The agents read it before their next step."); });
    } }, text, send);
    enterSends(text, form);
    return [el("div", { class: "bar" }, el("h2", null, "Now"), this.stopButton), this.stopNote, this.idle, this.nowList, form, this.toldList()];
  }

  restingCard(kind) {
    this.why = el("p");
    this.wrong = el("p", { class: "wrong" });
    const stopped = kind === "stopped", time = timeSelect(this.hours, "How long");
    time.addEventListener("change", () => { this.hours = Number(time.value); this.renderTab(); });
    const text = this.wish = el("textarea", { rows: "1", "aria-label": stopped ? "Message to the agents" : "What to do next" });
    const go = el("button", { type: "submit", class: "button main" }, stopped ? "Continue" : "Keep going");
    const form = el("form", { class: "say", submit: event => {
      event.preventDefault();
      act(go, async () => {
        const words = text.value.trim();
        if (stopped) {
          if (words) await api(`${this.path}/message`, { text: words });
          await this.send("/go-on", { what: "continue", hours: this.hours });
        } else if (words) {
          const idea = await api(`${this.path}/ideas`, { text: words });
          text.value = "";
          await this.send("/go-on", { what: "idea", idea: idea.id, hours: this.hours });
        } else if (this.data.mode === "on") await this.send("/go-on", { what: "next", hours: this.hours });
        else if (!this.openIdeas) await this.send("/go-on", { what: "look" });
        else { this.choose("ideas"); toast("Choose one of these, or write what it should do."); }
      });
    } }, text, time, go);
    enterSends(text, form);
    this.rewrite = stopped ? null : el("p", null, "The model did not write this paper, so it only lists the evidence. ", el("button", { type: "button", class: "link", click: event => act(event.target, () => this.send("/go-on", { what: "write", hours: .5 })) }, "Write it again"));
    return [el("h2", null, stopped ? "It stopped before its paper was written" : "What next?"), this.why, this.wrong, this.rewrite, form, this.toldList()].filter(Boolean);
  }

  renderTab() {
    if (this.tab === "work") this.renderWork();
    else if (this.tab === "thinking") this.renderThoughts();
    else if (this.tab === "ideas") this.renderIdeas();
    else if (this.tab === "results") this.renderResults();
    else this.renderPaper();
  }

  // --- Work: every task, who did it, and every step ------------------------------------------

  buildWork() {
    this.filters = choice("Show", [["all", "Everything"], ["engineers", "Engineers"], ["researchers", "Researchers"], ["problems", "Problems"]], "all", value => { this.filter = value; this.renderWork(); });
    const search = el("input", { type: "text", placeholder: "Search the tasks", "aria-label": "Search the tasks", input: () => { this.query = search.value.trim().toLowerCase(); this.renderWork(); } });
    this.team = el("p", { class: "quiet" });
    this.nothing = el("p", { class: "empty", hidden: true });
    this.sessionList = el("div", { class: "gap" });
    this.panels.work.append(el("div", { class: "bar" }, this.filters, el("div", { class: "push" }, search)), this.team, this.nothing, this.sessionList);
  }

  matches(job) {
    if (this.filter === "engineers" && !job.agent.startsWith("engineer-")) return false;
    if (this.filter === "researchers" && !/^(researcher-|direct$)/.test(job.agent)) return false;
    if (this.filter === "problems" && !["failed", "incomplete"].includes(job.status)) return false;
    return !this.query || `${who(job.agent)} ${job.title} ${job.text} ${job.about.hypothesis || ""} ${job.about.idea || ""}`.toLowerCase().includes(this.query);
  }

  renderWork() {
    const { sessions } = this.data.activity, filtered = this.filter !== "all" || this.query, groups = new Map(sessions.map(session => [session.n, []]));
    // One researcher may work on several assignments; each session has its own.
    const people = { engineer: new Set(), researcher: new Set() };
    let steps = 0, failed = 0, shown = 0;
    for (const job of this.jobs.values()) {
      people[job.agent.split("-")[0]]?.add(`${job.session} ${job.agent}`);
      failed += job.status === "failed";
      steps += job.count;
      if (this.matches(job) && groups.has(job.session)) { groups.get(job.session).push(job); shown++; }
    }
    put(this.team, [...Object.entries(people).map(([name, all]) => all.size && count(all.size, name)), count(this.jobs.size, "task"), count(steps, "step"), failed && `${failed} failed`].filter(Boolean).join(" · "));
    let iteration = 1, part = 0;
    const rows = sessions.map(session => {
      const next = session.iteration || iteration;
      part = next === iteration ? part + 1 : 1;
      iteration = next;
      return { session, jobs: groups.get(session.n), title: `Iteration ${iteration}` + (part > 1 ? `, part ${part}` : ""), newest: session === sessions[sessions.length - 1] };
    }).filter(row => row.jobs.length || (!filtered && row.newest)).reverse();
    put(this.nothing, this.jobs.size ? "No task fits." : "No task yet.");
    show(this.nothing, !shown);
    list(this.sessionList, rows, row => row.session.n, row => this.makeSession(row), (node, row) => this.updateSession(node, row, filtered));
  }

  // A heading that folds what is under it.
  fold(key, level) {
    const button = el("button", { type: "button", class: "fold", click: () => { this.folds.set(key, button.getAttribute("aria-expanded") !== "true"); this.renderWork(); } }, el(level), el("span", { class: "quiet" }));
    return button;
  }

  makeSession({ session }) {
    return el("section", { class: "session" }, this.fold(session.n, "h2"), el("div"));
  }

  updateSession(node, { session, jobs, title, newest }, filtered) {
    const [button, body] = node.children, open = filtered || (this.folds.get(session.n) ?? newest);
    button.setAttribute("aria-expanded", String(open));
    const about = session.idea ? `: ${session.idea.title}` : session.focus ? `: ${session.focus}` : "";
    put(button.children[0], title + about);
    const end = session.end || (newest && this.going ? this.now : Math.max(session.start, ...jobs.map(job => job.end || job.start)));
    const failed = jobs.filter(job => job.status === "failed").length;
    put(button.children[1], [clock(session.start), duration(end - session.start), count(jobs.length, "task"), failed && `${failed} failed`].filter(Boolean).join(" · "));
    show(body, open);
    if (!open) return;
    const groups = PHASES.map(([id, text]) => ({ id, text, jobs: jobs.filter(job => job.phase === id).sort((a, b) => a.id - b.id), planned: id === "build" && newest && !filtered ? this.data.planned : [] })).filter(group => group.jobs.length || group.planned.length);
    list(body, groups, group => group.id, group => {
      const rows = el("ol", { class: "jobs" }), more = el("button", { type: "button", class: "more", hidden: true, click: () => { this.all.add(`${session.n}/${group.id}`); this.renderWork(); } });
      return el("div", { class: "phase" }, this.fold(`${session.n}/${group.id}`, "h3"), el("div", { class: "box" }, more, rows));
    }, (part, group) => {
      const key = `${session.n}/${group.id}`, all = filtered || this.all.has(key) || group.jobs.length <= 15, visible = all ? group.jobs : group.jobs.filter((job, i) => i >= group.jobs.length - 12 || this.openJobs.has(job.id));
      const [head, box] = part.children, broken = group.jobs.filter(job => job.status === "failed").length;
      // While the lab works, the phases it is through with are folded, unless you have something open there.
      const unfolded = filtered || (this.folds.get(key) ?? (!this.going || !newest || group.id === this.data.activity.phase || group.jobs.some(job => this.openJobs.has(job.id))));
      head.setAttribute("aria-expanded", String(unfolded));
      put(head.children[0], group.text);
      put(head.children[1], count(group.jobs.length, "task") + (broken ? ` · ${broken} failed` : ""));
      show(box, unfolded);
      if (!unfolded) return;
      const [more, rows] = box.children;
      show(more, visible.length < group.jobs.length);
      put(more, `Show ${group.jobs.length - visible.length} earlier`);
      // The engine's own notes come last: they belong to no one's task.
      const [tasks, notes] = [false, true].map(engine => visible.filter(job => (job.agent === "engine") === engine));
      list(rows, [...tasks, ...group.planned.map(step => ({ ...step, planned: true })), ...notes], item => item.planned ? `planned ${item.id}` : item.id, item => item.planned ? this.makePlanned(item) : this.makeJob(item), (row, item) => { if (!item.planned) this.updateJob(row, item); });
    });
  }

  makePlanned(step) {
    return el("li", { class: "planned" }, mark("planned"), el("span", { class: "who" }, "Planned"), el("span", null, step.hypothesis && el("span", { class: "tag" }, step.hypothesis), step.idea && el("span", { class: "tag" }, step.idea), step.title));
  }

  makeJob(job) {
    const row = el("button", { type: "button", class: "row", "aria-expanded": "false", click: () => this.toggle(job.id) }, mark(this.statusOf(job)), el("span", { class: "who" }, who(job.agent)),
      el("span", { class: "title" }, [job.about.hypothesis, job.about.idea].filter(Boolean).map(tag => el("span", { class: "tag" }, tag)), job.title), el("span", { class: "facts" }), el("span", { class: "said" }));
    return el("li", { class: "job", id: `job-${job.id}` }, row, el("div", { class: "inside", hidden: true }));
  }

  updateJob(node, job) {
    const [row, inside] = node.children, status = this.statusOf(job), open = this.openJobs.has(job.id);
    setMark(row.children[0], status);
    const attempt = job.about.attempts > 1 ? `try ${job.about.attempts} · ` : "";
    put(row.children[3], `${attempt}${count(job.count, "step")}${job.failed_steps ? `, ${job.failed_steps} failed` : ""}${job.agent === "engine" ? "" : ` · ${duration(this.took(job))}`}`);
    put(row.children[4], status === "running" ? this.doing(job) : job.text);
    show(row.children[4], row.children[4].textContent);
    row.setAttribute("aria-expanded", String(open));
    show(inside, open);
    if (open) this.renderInside(inside, job);
  }

  toggle(id) {
    if (this.openJobs.delete(id)) return this.renderWork();
    this.openJobs.add(id);
    this.renderWork();
    this.loadJob(id).catch(error => toast(error.message, true));
  }

  reveal(id) {
    this.filter = "all";
    this.query = "";
    this.filters.set("all");
    this.openJobs.add(id);
    this.choose("work");
    this.loadJob(id).catch(error => toast(error.message, true));
    document.getElementById(`job-${id}`)?.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  async loadJob(id) {
    const job = await api(`${this.path}/job/${id}`);
    this.full.set(id, job);
    this.renderWork();
  }

  async event(place) {
    const key = place.join("/");
    if (!this.events.has(key)) {
      if (this.events.size > 60) this.events.delete(this.events.keys().next().value);
      this.events.set(key, await api(`${this.path}/event/${key}`));
    }
    return this.events.get(key);
  }

  renderInside(box, brief) {
    const job = this.full.get(brief.id);
    if (!job) return box.childElementCount || box.append(el("p", { class: "quiet" }, "Loading…"));
    if (!box.steps) {
      box.asked = el("div");
      box.steps = el("ol", { class: "steps" });
      box.end = el("div", { class: "asked" });
      box.replaceChildren(box.asked, box.steps, box.end);
      if (job.about.task) box.asked.append(...asked(job.about.task));
      else if (job.about.at) this.event(job.about.at).then(event => this.task(box.asked, event.data && event.data.task)).catch(() => {});
    }
    if (box.version === job.changed) return;
    box.version = job.changed;
    show(box.asked, job.about.task || job.about.at);
    list(box.steps, job.steps, step => step.n, step => this.makeStep(job.id, step), (node, step) => this.updateStep(node, job, step));
    const last = job.steps[job.steps.length - 1], ended = job.end && job.text && !(last && last.text === job.text);
    show(box.end, ended);
    if (ended) box.end.replaceChildren(el("b", null, job.report ? "Its report  " : "How it ended  "), job.text);
  }

  // An engineer's task as the lead wrote it, and what the engine checks when it is done.
  task(box, task) {
    if (!task || typeof task !== "object") return;
    box.append(...asked(task.instructions || task.title || ""));
    const checks = (task.done_when || []).map(check => typeof check === "string" ? check : Object.values(check).join(" "));
    if (checks.length) box.append(el("p", { class: "asked quiet" }, `Done when: ${checks.join("; ")}`));
  }

  makeStep(jobId, step) {
    const key = `${jobId}/${step.n}`;
    const row = el("button", { type: "button", class: "row", "aria-expanded": "false", click: () => { if (!this.openSteps.delete(key)) this.openSteps.add(key); this.showStep(node, key); } },
      el("span", { class: "n" }, String(step.n)), mark("done"), el("span", { class: "line" }), el("span", { class: "facts" }), el("span", { class: "came" }));
    const node = el("li", { class: "step" }, row, el("div", { class: "detail", hidden: true }));
    return node;
  }

  updateStep(node, job, step) {
    const key = JSON.stringify([step.state, step.outcome, step.result, this.going]);
    if (node.key === key) return;
    node.key = key;
    node.step = step;
    const state = step.state === "running" && !this.going ? "stopped" : step.state, row = node.children[0];
    node.dataset.state = state;
    setMark(row.children[1], state === "ok" ? "done" : state);
    put(row.children[2], phrase(step));
    put(row.children[3], step.seconds > 0 ? duration(step.seconds) : "");
    put(row.children[4], step.outcome || "");
    show(row.children[4], step.outcome);
    row.title = clock(step.time);
    node.children[1].filled = false;
    this.showStep(node, `${job.id}/${step.n}`);
  }

  showStep(node, key) {
    const open = this.openSteps.has(key), [row, box] = node.children;
    row.setAttribute("aria-expanded", String(open));
    show(box, open);
    if (!open || box.filled) return;
    box.filled = true;
    this.fillStep(box, node.step).catch(error => { box.filled = false; box.replaceChildren(el("p", { class: "wrong" }, error.message)); });
  }

  async fillStep(box, step) {
    if (!box.childElementCount) box.append(el("p", { class: "quiet" }, "Loading…"));
    const [event, came] = await Promise.all([this.event(step.at), step.result ? this.event(step.result) : null]);
    const data = event.data || {}, parts = [];
    if (step.kind === "tool") {
      parts.push(...values(data.args));
      if (came) parts.push(...(came.kind === "error" ? [block("Error", came.summary)] : values((came.data || {}).result)));
      else parts.push(el("p", { class: "quiet" }, step.state === "running" && this.going ? "Not finished yet." : "It was stopped before it finished."));
    } else if (step.kind === "reply") {
      parts.push(block("What the model answered", data.content || JSON.stringify(data, null, 2)));
    } else {
      // What the engine says, and for work that took a while, what came of it.
      for (const said of [event, came]) if (said) parts.push(el("p", { class: "asked" }, said.summary), ...values(said.data));
    }
    const links = el("div", { class: "bar" }, el("span", { class: "quiet" }, clock(step.time)));
    for (const [place, text] of [[step.kind === "reply" ? null : step.reply, "What the model answered"], [step.asked, "What the model was shown"]]) if (place) {
      const button = el("button", { type: "button", class: "link", click: () => act(button, async () => {
        const said = (await this.event(place)).data || {};
        button.replaceWith(text);
        const shown = said.messages ? said.messages.map(message => block(message.role === "system" ? "Its instructions" : message.role === "assistant" ? "The model" : "Shown to it", typeof message.content === "string" ? message.content : JSON.stringify(message, null, 2))) : [block("", said.content || JSON.stringify(said, null, 2))];
        links.after(...shown);
      }) }, text);
      links.append(button);
    }
    box.replaceChildren(...parts, links);
  }

  // --- What it thinks --------------------------------------------------------------------------

  async renderThoughts() {
    const key = `${this.epoch} ${this.version} ${this.data.state}`;
    if (this.thoughtsKey === key || this.thoughtsBusy) return;
    this.thoughtsBusy = true;
    try {
      const thoughts = await api(`${this.path}/mind`), text = JSON.stringify(thoughts);
      this.thoughtsKey = key;
      if (this.thoughtsText !== text) { this.thoughtsText = text; exchange(this.panels.thinking, this.thoughts(thoughts)); }
    } catch (error) { toast(error.message, true); } finally { this.thoughtsBusy = false; }
  }

  thoughts({ asked, good_answer, assumptions, way, answer, history, questions, moments, titles }) {
    const cards = [], line = (label, text) => text && el("p", null, el("b", null, `${label}  `), text), card = (title, ...parts) => el("section", { class: "card" }, el("h2", null, title), ...parts);
    if (answer.text) cards.push(card(this.working ? "What it thinks now" : "Its answer",
      el("div", { class: "bar" }, sure(answer.sure), el("span", { class: "quiet" }, answer.moment)), el("p", { class: "answer" }, answer.text),
      line("Why", answer.because), line("What would change its mind", answer.would_change),
      line("The strongest objection", answer.objection), answer.objection && line("What it can say to that", answer.reply || "Nothing good. The objection stands."),
      history.length ? el("details", { "data-key": "history" }, el("summary", null, "How its answer changed"), el("ol", { class: "items" }, [...history, answer].map(one => el("li", { class: "gap" }, el("div", { class: "bar" }, sure(one.sure), el("span", { class: "quiet" }, (one.iteration > 1 ? `iteration ${one.iteration}, ` : "") + one.moment)), el("p", null, one.text))))) : null));
    if (way) {
      const turns = moments.filter(moment => moment.turned);
      cards.push(card("How it looks for the answer", el("h3", null, way.title), el("p", { class: "quiet" }, way.brief), way.by === "you" ? el("p", null, "You chose this way.") : line("Why", way.why),
        ...turns.map(({ turned, moment }) => el("p", null, el("b", null, "It changed its way  "), `${capital(moment)}, from “${titles[turned.from] || turned.from}” to “${titles[turned.to] || turned.to}”. ${turned.why || ""}`)),
        line("It would change to another way if", way.would_change),
        way.weighed && way.weighed.length ? el("details", { "data-key": "ways" }, el("summary", null, "The ways it weighed"), el("ul", { class: "items" }, way.weighed.map(one => el("li", { class: "gap" }, el("h3", null, titles[one.way] || one.way), line("For it", one.for), line("Against it", one.against))))) : null));
    }
    if (asked || good_answer || assumptions.length) cards.push(card("How it understands the question", asked && el("p", null, asked), line("What a good answer looks like", good_answer),
      assumptions.length ? el("div", null, el("b", null, "What it takes for granted, and may be false"), el("ul", { class: "dots" }, assumptions.map(one => el("li", null, one)))) : null));
    if (questions.length) {
      const order = { open: 0, answered: 1, dropped: 2 }, marks = { open: ["planned", "Open"], answered: ["done", "Answered"], dropped: ["stopped", "No longer matters"] };
      cards.push(card("What it asks itself", el("ul", { class: "items" }, questions.slice().sort((a, b) => order[a.status] - order[b.status]).map(q => {
        const [is, word] = marks[q.status] || marks.open;
        return el("li", { class: "idea" }, el("div", { class: "bar" }, el("span", { class: "state" }, mark(is, word), word), el("span", { class: "tag" }, q.id), q.status === "open" && el("span", { class: "quiet" }, SETTLE[q.settle] || ""), el("span", { class: "quiet" }, `asked ${q.raised}`)),
          el("h3", null, q.question), q.answer ? el("p", null, q.answer) : q.why && el("p", { class: "quiet" }, q.why), (q.heard || []).map(one => el("p", { class: "quiet" }, el("b", null, `${one.by}  `), one.text)));
      }))));
    }
    if (moments.length) cards.push(card("Its thoughts, one by one", el("ul", { class: "items" }, moments.slice().reverse().map(moment => this.moment(moment, titles)))));
    return cards.length ? cards : [el("p", { class: "empty" }, this.working ? "No thought yet. It thinks before the plan, after the reading, after the results, and before the paper." : "It did not stop to think in this study.")];
  }

  // One of the times it stopped to think: what it made of what it had, and what the others said.
  moment(moment, titles) {
    const line = (label, text) => text && el("p", null, el("b", null, `${label}  `), text), key = `${moment.iteration} ${moment.moment} ${moment.time}`;
    const facts = [clock(Date.parse(moment.time) / 1000), duration(moment.seconds), moment.iteration > 1 && `iteration ${moment.iteration}`].filter(Boolean).join(" · ");
    return el("li", { class: "idea" }, el("div", { class: "bar" }, el("h3", null, capital(moment.moment)), el("span", { class: "quiet" }, facts)),
      moment.answer && el("div", { class: "bar" }, sure(moment.answer.sure)), moment.answer && el("p", null, moment.answer.text),
      line("Not expected", moment.surprise), line("What changed its mind", moment.changed),
      moment.explanations && moment.explanations.length ? el("div", null, el("b", null, "What may be the reason"), el("ul", { class: "dots" }, moment.explanations.map(one => el("li", null, one.why, one.test && el("span", { class: "quiet" }, ` To find out: ${one.test}`))))) : null,
      ...moment.views.map((view, i) => el("details", { "data-key": `${key} ${i}` }, el("summary", null, `What ${view.by} said`), el("div", { class: "gap" },
        view.sure && el("div", { class: "bar" }, sure(view.sure)), line("Its answer", view.answer), line("Why", view.because), view.way && line("It would", (titles[view.way] || view.way).replace(/^./, letter => letter.toLowerCase()) + (view.why ? `, because ${view.why}` : "")),
        line("What explains the result", view.explanation), line("Another explanation", view.rival), line(view.serious === false ? "Its objection, not a serious one" : "Its objection", view.objection), line("How to check that", view.check),
        line("What is easily overlooked", view.overlooked), line("What it would find out next", view.question), line("It said", view.text), ...Object.entries(view.replies || {}).map(([id, text]) => line(`To ${id}`, text))))),
      line("What it made of what the others said", moment.weighed));
  }

  // --- Ideas ---------------------------------------------------------------------------------

  buildIdeas() {
    this.ideaList = el("ul", { class: "items" });
    this.noIdeas = el("p", { class: "quiet" });
    this.look = el("button", { type: "button", class: "button small", click: () => act(this.look, () => this.send("/go-on", { what: "look" })) }, "Look for ideas now");
    const text = el("textarea", { rows: "1", placeholder: "Add an idea of your own", "aria-label": "An idea of your own" }), add = el("button", { type: "submit", class: "button" }, "Add");
    const form = el("form", { class: "say", submit: event => { event.preventDefault(); if (text.value.trim()) act(add, async () => { await this.send("/ideas", { text: text.value }); text.value = ""; }); } }, text, add);
    enterSends(text, form);
    this.lessonList = el("ul", { class: "items" });
    this.lessonCard = el("section", { class: "card", hidden: true }, el("h2", null, "What the lab has learned"), el("p", { class: "quiet" }, "Notes it made for itself about how to work. Every new study gets them."), this.lessonList);
    this.panels.ideas.append(el("section", { class: "card" }, el("div", { class: "bar" }, el("h2", null, "What it could do next, and other ways it found"), el("div", { class: "push" }, this.look)), this.noIdeas, this.ideaList, form), this.lessonCard);
  }

  renderIdeas() {
    const { ideas } = this.data, order = { working: 0, chosen: 1, new: 2, done: 3, failed: 4, dismissed: 5 };
    show(this.look, this.data.state === "finished");
    put(this.noIdeas, ideas.length ? "" : this.data.mode === "off" ? "No ideas. Autopilot is off, so the lab looks for none by itself." : "No ideas yet. The lab looks for another way when something keeps failing, and for what is worth doing next when its paper is written.");
    show(this.noIdeas, !ideas.length);
    list(this.ideaList, ideas.slice().sort((a, b) => order[a.status] - order[b.status] || (b.pick || 0) - (a.pick || 0) || Number(a.id.slice(1)) - Number(b.id.slice(1))), idea => idea.id, () => el("li"), (node, idea) => {
      const key = JSON.stringify([idea, this.data.state, this.going, this.data.papers.length, this.hours]);
      if (node.key !== key) { node.key = key; node.replaceChildren(this.idea(idea)); }
    });
    if (!this.lessonsAsked) {
      this.lessonsAsked = true;
      this.loadLessons();
    }
  }

  idea(idea) {
    const words = { new: this.data.state === "finished" && idea.pick ? "The lab would take this next" : "Suggested", chosen: "You chose it: it comes next", working: "Working on it", done: "Done", failed: "Did not work out", dismissed: "Dismissed" };
    const marks = { new: "planned", chosen: "planned", working: "running", done: "done", failed: "failed", dismissed: "stopped" };
    // What a run left halfway waits for its turn again when the run goes on.
    const state = idea.status === "working" && !this.going ? (idea.kind === "fallback" ? "new" : "chosen") : idea.status, open = state === "new" || state === "chosen", buttons = [];
    if (state !== "working" && (open || state === "failed" || state === "dismissed")) {
      const look = `button small${open ? " main" : ""}`;
      // A study without a paper goes on with its own work first.
      if (!this.working && this.data.papers.length) buttons.push(el("button", { type: "button", class: look, click: event => act(event.target, () => this.send("/go-on", { what: "idea", idea: idea.id, hours: this.hours })) }, `Do it now, up to ${duration(this.hours * 3600)}`));
      else if (state !== "chosen") buttons.push(el("button", { type: "button", class: look, click: event => act(event.target, () => this.send(`/ideas/${idea.id}`, { do: "choose" })) }, idea.kind === "fallback" ? "Try it" : "Do it next"));
      if (open) buttons.push(el("button", { type: "button", class: "button small", click: event => act(event.target, () => this.send(`/ideas/${idea.id}`, { do: "dismiss" })) }, "Dismiss"));
    }
    return el("article", { class: "idea" },
      el("div", { class: "bar" }, el("span", { class: "state" }, mark(marks[state], words[state]), words[state]), el("span", { class: "tag" }, idea.id), el("span", { class: "quiet" }, idea.by === "you" ? "Your idea" : idea.kind === "fallback" ? "Another way around a failure" : "What to do next")),
      el("h3", null, idea.title),
      idea.why && el("p", null, idea.why),
      idea.how && idea.how !== idea.title && el("p", { class: "quiet" }, idea.how),
      idea.gain && el("p", { class: "quiet" }, `What it brings: ${idea.gain}`),
      idea.changes && el("p", { class: "quiet" }, `What it changes: ${idea.changes}`),
      idea.links.length ? el("p", { class: "quiet" }, "It rests on: ", idea.links.flatMap((source, i) => [i ? "; " : "", link(source.url, source.title)])) : null,
      idea.outcome && el("p", null, el("b", null, "What came of it  "), idea.outcome),
      buttons.length ? el("div", { class: "bar" }, buttons) : null);
  }

  async loadLessons() {
    try {
      const { lessons } = await api("/api/lessons");
      show(this.lessonCard, lessons.length);
      list(this.lessonList, lessons.slice().reverse(), lesson => lesson.text, lesson => el("li", { class: "bar" }, el("span", null, lesson.text), el("button", { type: "button", class: "link push", click: event => act(event.target, async () => { await api("/api/lessons/forget", { text: lesson.text }); await this.loadLessons(); }) }, "Forget")));
    } catch { this.lessonsAsked = false; }
  }

  // --- Results and paper -----------------------------------------------------------------------

  async renderResults() {
    // Results change slowly, and take longer to put together than the rest.
    const key = `${this.epoch} ${this.version} ${this.data.state}`;
    if (this.resultsKey === key || this.resultsBusy || (this.working && this.resultsTime && Date.now() - this.resultsTime < 10000)) return;
    this.resultsBusy = true;
    try {
      const results = await api(`${this.path}/results`), text = JSON.stringify(results);
      this.resultsKey = key;
      this.resultsTime = Date.now();
      if (this.resultsText !== text) { this.resultsText = text; exchange(this.panels.results, this.results(results)); }
    } catch (error) { toast(error.message, true); } finally { this.resultsBusy = false; }
  }

  results({ goal, questions, hypotheses, called, benchmarks, figures, checks }) {
    const marks = { supported: "done", answered: "done", refuted: "refuted", inconclusive: "incomplete" };
    const cards = [];
    if (goal) cards.push(el("section", { class: "card" }, el("h2", null, "Goal"), el("p", null, goal), questions.length ? el("details", { "data-key": "questions" }, el("summary", null, count(questions.length, "question")), el("ol", { class: "gap" }, questions.map(question => el("li", null, question)))) : null));
    if (hypotheses.length) cards.push(el("section", { class: "card" }, el("h2", null, capital(called)), el("ul", { class: "items" }, hypotheses.map(h => {
      const test = h.kind === "hypothesis", is = marks[h.verdict] || "planned", word = h.verdict === "inconclusive" ? "Undecided" : h.verdict === "untested" ? (test ? "Not tested yet" : "Not done yet") : capital(h.word), serious = h.doubts.filter(doubt => doubt.severity !== "minor");
      return el("li", { class: "idea hypothesis" }, el("div", { class: "bar" }, el("span", { class: "state" }, mark(is, word), word), el("span", { class: "tag" }, h.id), called === "aims" && el("span", { class: "quiet" }, capital(h.kind)), h.idea && el("span", { class: "tag" }, `from ${h.idea}`), h.met === false && h.verdict === "supported" && el("span", { class: "quiet" }, "but its registered criteria are not met")),
        el("h3", null, h.statement), h.summary && el("p", null, h.summary), serious.length ? el("details", { "data-key": `${h.id} doubts` }, el("summary", null, `${count(serious.length, "objection")} of the lab's own skeptic`), el("ul", { class: "gap" }, serious.map(doubt => el("li", null, doubt.problem)))) : null,
        h.experiment && el("details", { "data-key": `${h.id} design` }, el("summary", null, test ? "How it is tested" : "How it is done"), el("p", null, h.experiment), h.baseline && el("p", { class: "quiet" }, `Compared with: ${h.baseline}`), el("p", { class: "quiet" }, `Measured by ${h.metric}${typeof h.target === "number" ? `, ${h.goal === "min" ? "at most" : "at least"} ${figure(h.target)}` : ""}`)));
    }))));
    if (checks.length) cards.push(el("section", { class: "card" }, el("h2", null, "Checks"), el("ul", { class: "gap" }, checks.map(check => el("li", null, check)))));
    if (benchmarks.length) {
      const words = { pass: "Target met", measured: "Measured", below_target: "Target missed", fail: "Failed", timeout: "Out of time", no_metric: "No number" };
      cards.push(el("section", { class: "card" }, el("h2", null, "Benchmarks"), el("div", { class: "scroll" }, el("table", null, el("thead", null, el("tr", null, ["Benchmark", "Result"].map(text => el("th", null, text)), ["Latest", "Best", "Target", "Runs"].map(text => el("th", { class: "figure" }, text)))),
        el("tbody", null, benchmarks.map(row => el("tr", null, el("td", null, row.hypothesis && el("span", { class: "tag" }, row.hypothesis), row.name.replace(/_/g, " ")), el("td", null, words[row.status] || row.status), [row.value, row.best, row.target, row.runs].map(value => el("td", { class: "figure" }, figure(value))))))))));
    }
    const pictures = figures.filter(item => item.url), tables = figures.filter(item => item.markdown);
    if (pictures.length) cards.push(el("section", { class: "card" }, el("h2", null, "Figures"), el("div", { class: "pictures" }, pictures.map(item => {
      return el("figure", null, el("a", { href: item.url, target: "_blank", rel: "noopener" }, el("img", { src: item.url, alt: item.caption || item.id, loading: "lazy" })), el("figcaption", null, item.caption));
    }))));
    if (tables.length) cards.push(el("section", { class: "card" }, el("h2", null, "Tables"), el("ul", { class: "items" }, tables.map(item => el("li", null, el("p", { class: "quiet" }, item.caption), el("div", { class: "scroll" }, markdownTable(item.markdown)))))));
    return [...(cards.length ? cards : [el("p", { class: "empty" }, "No results yet.")]), el("p", { class: "quiet" }, "Everything it wrote is in ", el("code", null, this.data.folder))];
  }

  renderPaper() {
    const { papers } = this.data, key = JSON.stringify(papers);
    if (this.paperKey === key) return;
    this.paperKey = key;
    if (!papers.length) return this.panels.paper.replaceChildren(el("p", { class: "empty" }, "No paper yet. It is written at the end."));
    // It may be looked at and runs nothing. Without an origin of its own, some browsers do not show it at all.
    const frame = el("iframe", { class: "paper", sandbox: "allow-same-origin allow-popups allow-popups-to-escape-sandbox", title: "The paper", src: papers[0].url }), own = el("a", { href: papers[0].url, target: "_blank", rel: "noopener" }, "Open it in its own tab");
    const versions = papers.length > 1 && el("select", { "aria-label": "Iteration", change: event => { frame.src = own.href = event.target.value; } }, papers.map(({ iteration, url }, i) => el("option", { value: url }, `Iteration ${iteration}${i ? "" : ", the newest"}`)));
    this.panels.paper.replaceChildren(el("div", { class: "bar" }, versions, el("span", { class: "push" }, own)), frame);
  }
}

// How sure it is, as a word and as so many of four bars.
function sure(word) {
  const steps = SURE.indexOf(word) + 1;
  return el("span", { class: "sure" }, el("span", { class: "bars", "aria-hidden": "true" }, SURE.map((_, i) => el("i", { class: i < steps ? "on" : null }))), word === "guess" ? "A guess" : capital(word));
}

// New content for a panel. What you had unfolded there stays so.
function exchange(panel, nodes) {
  const open = new Set([...panel.querySelectorAll("details[data-key][open]")].map(node => node.dataset.key));
  panel.replaceChildren(...nodes);
  for (const node of panel.querySelectorAll("details[data-key]")) if (open.has(node.dataset.key)) node.open = true;
}

function markdownTable(text) {
  const rows = text.trim().split("\n").map(line => line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map(cell => cell.trim().replace(/\\\|/g, "|")));
  const cell = tag => value => el(tag, { class: /^[-+−]?[\d.,]+(e[-+]?\d+)?%?$/i.test(value) ? "figure" : null }, value);
  return el("table", null, el("thead", null, el("tr", null, rows[0].map((value, i) => { const node = el("th", null, value); if (rows[2] && /^[-+−]?[\d.]+/.test(rows[2][i] || "")) node.className = "figure"; return node; }))), el("tbody", null, rows.slice(2).map(row => el("tr", null, row.map(cell("td"))))));
}

function enterSends(text, form) {
  text.addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); form.requestSubmit(); } });
}

// --- A new study ------------------------------------------------------------------------------------

async function newStudy() {
  study = null;
  document.title = "New study – agen1";
  const settings = await api("/api/settings");
  if (study) return;
  const question = el("textarea", { class: "question", required: true, placeholder: "What do you want to find out?" });
  const time = timeSelect(settings.hours, "How long"), modeText = el("span", { class: "quiet" }), describe = mode => put(modeText, MODES.find(([value]) => value === mode)[2]);
  const mode = choice("Autopilot", MODES, settings.autopilot, describe);
  describe(settings.autopilot);
  const build = el("select", null, [["auto", "When the question needs it"], ["always", "Always"], ["never", "Never: read and write only"]].map(([value, text]) => el("option", { value, selected: value === settings.build }, text)));
  const model = el("input", { type: "text", value: settings.model, list: "models", autocomplete: "off", spellcheck: "false" }), models = el("datalist", { id: "models" }), server = el("input", { type: "text", value: settings.base_url, autocomplete: "off", spellcheck: "false" });
  const hypotheses = el("textarea", { rows: "2", placeholder: "One on each line" }), files = el("textarea", { rows: "2", placeholder: "One path on each line, for example ~/papers/notes.pdf" });
  const way = el("select", { change: () => explain() }, [{ id: "auto", title: "What suits the question: it chooses" }, ...settings.ways].map(({ id, title }) => el("option", { value: id, selected: id === settings.way }, title)));
  const wayText = el("span", { class: "quiet" }), explain = () => put(wayText, way.value === "auto" ? "It weighs the ways of working, says why it takes one, and changes it when what it finds calls for another." : settings.ways.find(({ id }) => id === way.value).brief + ".");
  explain();
  const advisors = el("input", { type: "text", value: settings.advisors, list: "advisors", autocomplete: "off", spellcheck: "false" }), others = el("datalist", { id: "advisors" }), think = el("input", { type: "checkbox", checked: settings.think !== false });
  const demo = el("input", { type: "checkbox", change: () => check() }), health = el("p", { class: "quiet" }), start = el("button", { type: "submit", class: "button main" }, "Start");
  const check = async () => {
    if (demo.checked) return put(health, "The demo runs offline, with made-up sources. It needs no model.");
    put(health, "Looking for the model…");
    const found = await api(`/api/models?base_url=${enc(server.value)}`).catch(error => ({ ok: false, models: [], error: error.message }));
    models.replaceChildren(...found.models.map(name => el("option", { value: name })));
    others.replaceChildren(...["auto", "none", ...found.models].map(name => el("option", { value: name })));
    const usable = found.models.length ? found.models.includes(model.value) : found.ok;
    health.className = usable ? "quiet" : "wrong";
    put(health, demo.checked ? "" : usable ? `${model.value} is ready.` : found.models.length ? `The server does not serve ${model.value}. It serves ${found.models.slice(0, 8).join(", ")}.` : `The model server does not answer: ${found.error}`);
  };
  server.addEventListener("change", check);
  model.addEventListener("change", check);
  const form = el("form", { class: "form gap", submit: event => {
    event.preventDefault();
    act(start, async () => {
      const { name } = await api("/api/start", { question: question.value, hours: Number(time.value), autopilot: mode.value, build: build.value, model: model.value, base_url: server.value, hypotheses: hypotheses.value, files: files.value, way: way.value, advisors: advisors.value, think: think.checked, demo: demo.checked });
      location.hash = `#/run/${enc(name)}/work`;
    });
  } }, el("h1", null, "New study"), el("div", { class: "card" },
    el("label", null, "Your question", question),
    el("div", { class: "two" }, el("label", null, "Time", time), el("div", { class: "gap" }, el("label", null, "Autopilot"), mode)),
    modeText,
    el("details", null, el("summary", null, "More options"), el("div", { class: "gap" },
      el("div", { class: "two" }, el("label", null, "Write and run code", build), el("label", null, "Model", model, models)),
      el("label", null, "Model server", server),
      el("label", null, "How it finds the answer", way, wayText),
      el("label", null, "Other models it asks for their view", advisors, others, el("span", { class: "quiet" }, "auto: up to three others of your model server. none: nobody. Or their names, with commas; one on another server as name@https://address/v1#VARIABLE_WITH_ITS_KEY.")),
      el("label", { class: "check" }, think, "Stop between the phases to question itself"),
      el("label", null, "Hypotheses you want tested", hypotheses),
      el("label", null, "Files it should read", files),
      el("label", { class: "check" }, demo, "Offline demo with made-up data"))),
    health,
    el("div", { class: "bar" }, start)));
  $("main").replaceChildren(form);
  question.focus();
  check();
}

// --- The list of studies, and the clock that keeps everything current ---------------------------------

let study = null, runs = [], timer, turn = 0, lost = false;

function renderRuns() {
  const marks = { working: "running", finished: "done", stopped: "stopped" }, words = { working: "Working", finished: "Finished", stopped: "Stopped" };
  list($("runs"), runs, run => run.name, run => el("a", { href: `#/run/${enc(run.name)}/work`, title: run.name }, mark("planned"), el("span", { class: "topic" }), el("span", { class: "when" })), (node, run) => {
    setMark(node.children[0], marks[run.state], words[run.state]);
    put(node.children[1], run.topic || run.name);
    put(node.children[2], (run.state === "working" ? "Working" : ago(run.updated)) + (run.ideas ? ` · ${count(run.ideas, "idea")}` : ""));
    if (study && study.name === run.name) node.setAttribute("aria-current", "page");
    else node.removeAttribute("aria-current");
  });
}

async function refresh() {
  const mine = study;
  await Promise.all([api("/api/runs").then(answer => { ({ runs } = answer); renderRuns(); }), mine && mine.load()]);
}

async function tick() {
  clearTimeout(timer);
  const mine = ++turn;
  try {
    await refresh();
    if (lost) toast("The page is connected again.");
    lost = false;
  } catch (error) {
    if (error.code === 401) return $("main").replaceChildren(el("p", { class: "empty" }, error.message));
    if (error.code === 404 && study) $("main").replaceChildren(el("p", { class: "empty" }, error.message));
    else if (!lost && !error.code) { lost = true; toast("The page has lost its server. Runs go on; start it again with: agen1 ui", true); }
    else if (error.code && error.code !== 404) toast(error.message, true);
  }
  if (mine === turn) timer = setTimeout(tick, document.hidden ? 15000 : study && study.data && study.working ? 2000 : 5000);
}

async function route() {
  takeKey();
  const [, kind, name, tab] = location.hash.split("/");
  if (kind === "run" && name) {
    const wanted = decodeURIComponent(name);
    if (study && study.name === wanted) return tab && tab !== study.tab ? study.choose(tab) : undefined;
    study = new Study(wanted, tab);
    $("main").replaceChildren(el("p", { class: "empty" }, "Reading the log…"));
    scrollTo(0, 0);
    return tick();
  }
  if (kind === "new") {
    try { await newStudy(); } catch (error) { $("main").replaceChildren(el("p", { class: "empty" }, error.message)); }
    return tick();
  }
  await tick();
  if (!location.hash) location.replace(runs.length ? `#/run/${enc(runs[0].name)}/work` : "#/new");
}

addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); });
setInterval(() => { if (study && study.data && study.working && !document.hidden) { study.renderCard(study.data.activity.sessions[study.data.activity.sessions.length - 1]); } }, 1000);
route();
