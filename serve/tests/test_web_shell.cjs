"use strict";
/* The shell: 3-view URL map (/, /console, /api-monitor), start/stop on every switch, nav clicks, Back/Forward, title, focus and nav marking. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");

function boot(url) {
  const log = [], listeners = {}, els = {};
  const mkEl = id => ({ id, hidden: !id.endsWith("-chat"), focused: 0, focus() { this.focused++; log.push("focus " + id); } });
  const loc = { href: "", pathname: "" };
  const setUrl = u => { const x = new URL(u, "http://h/"); loc.href = x.href; loc.pathname = x.pathname; };
  setUrl(url);
  const doc = {
    title: "", getElementById: id => els[id] || (els[id] = mkEl(id)),
    addEventListener: (t, f) => { listeners[t] = f; },
  };
  const n = { chat: { start: 0, stop: 0 }, console: { start: 0, stop: 0 }, requests: { start: 0, stop: 0 } };
  const view = name => ({ start() { n[name].start++; log.push("start " + name); }, stop() { n[name].stop++; log.push("stop " + name); } });
  const titles = { "static.main.consoleTitle": "Project Elysium · Console", "static.monitor.basaltRequests": "Project Elysium requests" };
  const ctx = {
    document: doc, location: loc, console,
    history: { pushState(_s, _t, href) { setUrl(href); log.push("push " + loc.pathname); } },
    window: { addEventListener: (t, f) => { listeners[t] = f; } },
    BTViews: { chat: view("chat"), console: view("console"), requests: view("requests") },
    BTI18N: { t: k => titles[k] || k, onChange(fn) { ctx.onLang = fn; } },
    BTBar: { page: null, init(_el, p) { this.page = p; log.push("bar " + p); }, setPage(p) { this.page = p; }, follow(cb) { ctx.onState = cb; return () => log.push("reconnect"); } },
    BTLock: { init(cb) { ctx.onKey = cb; } },
  };
  vm.runInNewContext(web("shell.js") + "\nglobalThis.BTShell = BTShell;", ctx);
  const click = (name, mods = {}) => {
    const rel = name === "requests" ? "api-monitor" : name === "console" ? "console" : "./";
    const a = { dataset: { view: name }, href: new URL(rel, loc.href).href };
    const e = { defaultPrevented: false, button: 0, target: { closest: () => a }, preventDefault() { this.defaultPrevented = true; }, ...mods };
    listeners.click(e);
    return e;
  };
  return { ctx, log, n, els, doc, loc, listeners, click, setUrl };
}

// 3-view URL map: "/" -> chat, "/console" -> console, "/api-monitor" -> requests (with trailing slash & proxy subpath)
const { BTShell } = boot("/").ctx;
for (const [p, v] of [
  ["/", "chat"], ["/other", "chat"], ["/console", "console"], ["/console/", "console"], ["/proxy/console", "console"],
  ["/api-monitor", "requests"], ["/api-monitor/", "requests"], ["/proxy/api-monitor", "requests"], ["/api-monitor-x", "chat"],
]) assert.equal(BTShell.viewOf(p), v, p);

// Cold load of each URL starts exactly its view and hides the other two
for (const [url, shown, others, wantTitle] of [
  ["/", "chat", ["console", "requests"], "Project Elysium"],
  ["/console", "console", ["chat", "requests"], "Project Elysium · Console"],
  ["/api-monitor", "requests", ["chat", "console"], "Project Elysium requests"],
]) {
  const t = boot(url);
  assert.equal(t.n[shown].start, 1);
  assert.equal(t.els["view-" + shown].hidden, false); assert.equal(t.els["foot-" + shown].hidden, false);
  for (const h of others) {
    assert.equal(t.n[h].start, 0);
    assert.equal(t.els["view-" + h].hidden, true); assert.equal(t.els["foot-" + h].hidden, true);
  }
  assert.equal(t.ctx.BTBar.page, shown);
  assert.equal(t.doc.title, wantTitle);
  assert.equal(t.els["view-" + shown].focused, 0, "a cold load leaves focus alone");
}

// Chat -> Console -> Requests -> Chat by nav clicks: no reload, one start per show, one stop per hide, focus on view
{
  const t = boot("/");
  const e1 = t.click("console");
  assert.ok(e1.defaultPrevented);
  assert.equal(t.loc.pathname, "/console");
  assert.deepEqual([t.n.chat.stop, t.n.console.start, t.n.console.stop], [1, 1, 0]);
  assert.equal(t.doc.title, "Project Elysium · Console");
  assert.equal(t.ctx.BTBar.page, "console");
  assert.equal(t.els["view-console"].focused, 1);
  assert.equal(t.els["view-chat"].hidden, true); assert.equal(t.els["view-console"].hidden, false);

  t.click("requests");
  assert.equal(t.loc.pathname, "/api-monitor");
  assert.deepEqual([t.n.console.stop, t.n.requests.start, t.n.requests.stop], [1, 1, 0]);
  assert.equal(t.doc.title, "Project Elysium requests");
  assert.equal(t.ctx.BTBar.page, "requests");

  t.click("chat");
  assert.equal(t.loc.pathname, "/");
  assert.deepEqual([t.n.chat.start, t.n.chat.stop, t.n.requests.stop], [2, 1, 1]);
  assert.equal(t.doc.title, "Project Elysium");
  assert.equal(t.els["view-chat"].focused, 1);

  // Clicking the current view neither pushes nor restarts
  const pushes = t.log.filter(x => x.startsWith("push")).length;
  t.click("chat");
  assert.equal(t.log.filter(x => x.startsWith("push")).length, pushes);
  assert.deepEqual([t.n.chat.start, t.n.chat.stop], [2, 1]);

  // Back and Forward: popstate follows URL across all 3 views
  t.setUrl("/console"); t.listeners.popstate();
  assert.deepEqual([t.n.console.start, t.n.chat.stop], [2, 2]);
  t.setUrl("/api-monitor"); t.listeners.popstate();
  assert.deepEqual([t.n.requests.start, t.n.console.stop], [2, 2]);
  t.listeners.popstate();
  assert.equal(t.n.requests.start, 2);
  t.setUrl("/"); t.listeners.popstate();
  assert.deepEqual([t.n.chat.start, t.n.requests.stop], [3, 2]);

  for (const name of ["chat", "console", "requests"]) assert.ok(t.n[name].start - t.n[name].stop <= 1);
  assert.equal(["chat", "console", "requests"].reduce((a, k) => a + t.n[k].start - t.n[k].stop, 0), 1);
}

// Modified clicks and other buttons are left to the browser
{
  const t = boot("/");
  for (const mods of [{ ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
    const e = t.click("console", mods);
    assert.ok(!e.defaultPrevented, JSON.stringify(mods));
  }
  assert.equal(t.n.console.start, 0); assert.equal(t.loc.pathname, "/");
}

// State stream reaches only the active view; unlock reconnects and wakes active view
{
  const t = boot("/console");
  const seen = [];
  t.ctx.BTViews.console.state = d => seen.push(d);
  t.ctx.BTViews.console.unlocked = () => seen.push("unlocked");
  t.ctx.onState({ a: 1 }); t.ctx.onState(null);
  t.ctx.onKey("k");
  assert.deepEqual(JSON.parse(JSON.stringify(seen)), [{ a: 1 }, null, "unlocked"]);
  assert.ok(t.log.includes("reconnect"));
  t.click("requests");
  t.ctx.onState({ a: 2 });
  assert.equal(seen.length, 3);
}

// Real views register with the calls the shell makes
for (const [file, name] of [["app.js", "console"], ["monitor.js", "requests"]]) {
  const src = web(file);
  assert.ok(src.includes(`(globalThis.BTViews ??= {}).${name} = (() => {`), `${file} registers as ${name}`);
  assert.ok(/\r?\nreturn \{ start, stop[^}]*\};\r?\n\}\)\(\);\s*$/.test(src), `${file} returns start and stop`);
}
assert.ok(web("chat.js").includes("(globalThis.BTViews ??= {}).chat ="), "chat.js registers BTViews.chat");

// Shell HTML serves all 3 views, with view-console/foot-console initially hidden, unique IDs, and shell.js last
{
  const html = web("index.html");
  for (const id of ["view-chat", "foot-chat", "view-console", "foot-console", "view-requests", "foot-requests"])
    assert.ok(html.includes(`id="${id}"`), id);
  assert.match(html, /<main id="view-console"[^>]*\bhidden\b/, "view-console starts hidden on cold load");
  assert.match(html, /<footer[^>]*id="foot-console"[^>]*\bhidden\b/, "foot-console starts hidden on cold load");
  assert.ok(html.indexOf("web/elysium.css") > html.indexOf("web/rtl.css"), "elysium.css follows rtl.css");
  assert.ok(html.indexOf("web/shell.js") > html.indexOf("web/monitor.js") && html.indexOf("web/monitor.js") > html.indexOf("web/app.js"));
  assert.ok(html.indexOf("web/quick-config.js") > html.indexOf("web/config.js"), "quick-config.js follows config.js");
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(ids.filter((x, i) => ids.indexOf(x) !== i), [], "element ids are unique across all views");
  const bar = web("topbar.js");
  assert.ok(bar.indexOf('data-act="config"') > 0 && bar.indexOf('data-act="config"') < bar.indexOf('menu("more"'), "the cogwheel stands before the menu");
  assert.ok(!/morePop[^]*?data-act="config"[^]*?function sharePop/.test(bar), "and the menu has no entry of its own for the config");
  assert.ok(bar.includes('data-view="chat"') && bar.includes('data-view="console"') && bar.includes('data-view="requests"'));
}

// Language switch re-titles Console and Requests in place
{
  const b = boot("/api-monitor");
  b.ctx.BTI18N.t = k => (k === "static.monitor.basaltRequests" ? "Solicitudes de Project Elysium" : k);
  b.ctx.onLang("es");
  assert.equal(b.doc.title, "Solicitudes de Project Elysium");
}

console.log("Web shell: passed");
