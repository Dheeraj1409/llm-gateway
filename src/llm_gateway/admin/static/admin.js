"use strict";
// The admin page. It calls /api with the admin key in the Authorization header; the key lives in
// sessionStorage, so it is gone when the tab closes. Every element is built from text by h():
// logged prompts and answers are never parsed as HTML.

const KEY = "gateway-admin-key";
const main = document.getElementById("main");
const nav = document.getElementById("nav");
let models = null; // GET /api/models, once per sign-in
let me = null; // GET /api/me: who is signed in, and how soon a change reaches the gateway
let current = 0; // the latest render: an older one that finishes late is dropped

// ---------------------------------------------------------------- building blocks

function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) el.addEventListener(name.slice(2), value);
    else if (name === "text") el.textContent = value;
    else if (name === "class") el.className = value;
    else if (value === true) el.setAttribute(name, "");
    else el.setAttribute(name, String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function api(method, path, body) {
  const headers = { Authorization: `Bearer ${sessionStorage.getItem(KEY) || ""}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(`/api${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message = data && data.error ? data.error.message : `${response.status} ${response.statusText}`;
    throw new ApiError(message, response.status);
  }
  return data;
}

// Runs an action from a button or form; its error goes in `out`, a 401 signs out.
async function act(out, action) {
  out.className = "error";
  out.textContent = "";
  try {
    const notice = await action();
    if (notice) {
      out.className = "notice";
      out.textContent = notice;
    }
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) signOut(err.message);
    else out.textContent = err.message;
  }
}

const section = (title, ...children) => h("section", {}, h("h2", { text: title }), ...children);
const table = (head, rows, empty = "None.") =>
  rows.length
    ? h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, head.map(th))), h("tbody", {}, rows)))
    : h("p", { class: "muted", text: empty });
const th = (name) => h("th", { class: name.endsWith("#") ? "num" : null, text: name.replace(/#$/, "") });
const td = (value, cls) => h("td", { class: cls }, value);
const tdNum = (value) => td(value, "num");
const badge = (text, kind) => h("span", { class: `badge ${kind || ""}`, text });
const out = () => h("p", { class: "error", role: "status" });

// Dollars, to two significant digits below a cent: a short request costs millionths.
function usd(n) {
  if (n === null || n === undefined) return "—";
  if (n === 0) return "$0";
  if (Math.abs(n) >= 0.01) return "$" + n.toFixed(2);
  const digits = Math.min(12, 1 - Math.floor(Math.log10(Math.abs(n))));
  return "$" + n.toFixed(digits).replace(/0+$/, "");
}
const num = (n) => (n === null || n === undefined ? "—" : Number(n).toLocaleString());
const when = (iso) => (iso ? new Date(iso).toLocaleString() : "—");
const go = (hash) => {
  location.hash = hash;
};

function field(label, input) {
  return h("label", {}, label, input);
}
function input(props) {
  return h("input", props);
}
function select(name, options, value) {
  return h(
    "select",
    { name },
    options.map(([v, text]) => h("option", { value: v, selected: v === value, text: text ?? v })),
  );
}
const optionsOf = (values) => values.map((v) => [v, v]);
const numberOrNull = (value) => (value.trim() === "" ? null : Number(value));
const datalist = (id, values) => h("datalist", { id }, values.map((v) => h("option", { value: v })));

// ---------------------------------------------------------------- routing between views

const routes = [
  [/^#\/apps$/, appsView],
  [/^#\/apps\/([a-z0-9][a-z0-9-]*)$/, appView],
  [/^#\/apps\/([a-z0-9][a-z0-9-]*)\/requests$/, requestsView],
  [/^#\/requests\/([0-9a-f-]{32,36})$/, requestView],
  [/^#\/spend(?:\?days=\d+)?$/, spendView], // the period is in the hash: #/spend?days=30
];

async function render() {
  const token = ++current;
  if (!sessionStorage.getItem(KEY)) return loginView();
  nav.hidden = false;
  const hash = location.hash || "#/apps";
  const route = routes.find(([pattern]) => pattern.test(hash));
  if (!route) return go("#/apps");
  main.replaceChildren(h("p", { class: "muted", text: "Loading…" }));
  try {
    if (!models) {
      [models, me] = await Promise.all([api("GET", "/models"), api("GET", "/me")]);
      document.getElementById("who").textContent = me.name;
    }
    const nodes = await route[1](...hash.match(route[0]).slice(1));
    if (token === current) main.replaceChildren(...[nodes].flat());
  } catch (err) {
    if (token !== current) return;
    if (err instanceof ApiError && err.status === 401) return signOut(err.message);
    main.replaceChildren(h("p", { class: "error", text: err.message }));
  }
}

function signOut(message) {
  sessionStorage.removeItem(KEY);
  models = me = null;
  loginView(message);
}

window.addEventListener("hashchange", render);
document.getElementById("signout").addEventListener("click", () => signOut());

// ---------------------------------------------------------------- sign in

function loginView(message) {
  nav.hidden = true;
  const key = input({ type: "password", autocomplete: "off", placeholder: "gwa_…", required: true, "aria-label": "Admin key" });
  const status = out();
  status.textContent = message || "";
  const form = h(
    "form",
    {
      class: "login",
      onsubmit: (e) => {
        e.preventDefault();
        sessionStorage.setItem(KEY, key.value.trim());
        act(status, async () => {
          await api("GET", "/me");
          render();
        });
      },
    },
    h("h1", { text: "Sign in" }),
    h("p", { class: "sub", text: "Paste an admin key. Make one on the server with: gateway-admin create-admin-key --name <you>" }),
    key,
    status,
    h("button", { type: "submit", text: "Sign in" }),
  );
  main.replaceChildren(form);
  key.focus();
}

// ---------------------------------------------------------------- apps

async function appsView() {
  const apps = await api("GET", "/apps");
  const rows = apps.map((a) =>
    h(
      "tr",
      { class: "clickable", onclick: () => go(`#/apps/${a.id}`) },
      td(h("a", { href: `#/apps/${a.id}`, text: a.id })),
      tdNum(a.active_keys),
      td(limitsText(a)),
      td(budgetText(a.spent_today_usd, a.daily_budget_usd)),
      td(budgetText(a.spent_month_usd, a.monthly_budget_usd)),
      td(a.log_days ? `${a.log_days} days` : "off"),
    ),
  );
  const id = input({ name: "id", required: true, pattern: "[a-z0-9][a-z0-9\\-]{0,63}", placeholder: "blog-writer" });
  const status = out();
  const create = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        act(status, async () => {
          await api("POST", "/apps", { id: id.value });
          go(`#/apps/${id.value}`);
        });
      },
    },
    field("App id (a slug; it can't change)", id),
    h("button", { type: "submit", text: "Create app" }),
  );
  return [
    h("h1", { text: "Apps" }),
    h("p", { class: "sub", text: "Spend is today and this month, as the budgets count it." }),
    section("All apps", table(["App", "Active keys#", "Rate limits", "Today", "This month", "Request log"], rows, "No apps yet.")),
    section("New app", create, status),
  ];
}

function limitsText(a) {
  const parts = [
    ["rpm", a.rpm_limit],
    ["tpm", a.tpm_limit],
    ["user rpm", a.user_rpm_limit],
    ["user tpm", a.user_tpm_limit],
  ].filter(([, v]) => v !== null);
  return parts.length ? parts.map(([n, v]) => `${n} ${num(v)}`).join(" · ") : "none";
}

function budgetText(spent, budget) {
  if (budget === null) return `${usd(spent)} (no budget)`;
  const share = Math.round((spent / Number(budget)) * 100);
  const kind = share >= 100 ? "bad" : share >= 80 ? "warn" : "ok";
  return h("span", {}, `${usd(spent)} of ${usd(Number(budget))} `, badge(`${share}%`, kind));
}

// ---------------------------------------------------------------- one app

async function appView(appId) {
  const app = await api("GET", `/apps/${appId}`);
  const reload = () => render();
  return [
    h("h1", { text: app.id }),
    h("p", { class: "sub" }, `Created ${when(app.created_at)} · changes reach every gateway process within ${me.applies_within_s} s · `, h("a", { href: `#/apps/${app.id}/requests`, text: "Logged requests" })),
    datalist("features", app.features),
    settingsSection(app),
    keysSection(app, reload),
    routingSection(app, reload),
    cacheSection(app, reload),
    guardrailsSection(app, reload),
  ];
}

const SETTINGS = [
  ["rpm_limit", "Requests / min"],
  ["tpm_limit", "Tokens / min"],
  ["user_rpm_limit", "Per user: requests / min"],
  ["user_tpm_limit", "Per user: tokens / min"],
  ["daily_budget_usd", "Daily budget ($)"],
  ["monthly_budget_usd", "Monthly budget ($)"],
  ["log_days", "Keep requests (days, 1-30)"],
];

function settingsSection(app) {
  const inputs = SETTINGS.map(([name]) =>
    input({ name, type: "number", min: name.endsWith("_usd") ? "0.000001" : "1", step: name.endsWith("_usd") ? "any" : "1", value: app[name] ?? "", placeholder: "none" }),
  );
  const status = out();
  const form = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        act(status, async () => {
          const body = {};
          SETTINGS.forEach(([name], i) => {
            const value = inputs[i].value.trim();
            body[name] = value === "" ? null : name.endsWith("_usd") ? value : Number(value);
          });
          await api("PATCH", `/apps/${app.id}`, body);
          return "Saved." + (body.log_days === null && app.log_days ? " The requests kept are deleted within the hour." : "");
        });
      },
    },
    SETTINGS.map(([, label], i) => field(label, inputs[i])),
    h("button", { type: "submit", text: "Save" }),
  );
  return section(
    "Limits, budgets and request log",
    h("p", { class: "muted" }, `Spent today ${usd(app.spent_today_usd)}, this month ${usd(app.spent_month_usd)}. Empty means none. The request log keeps masked chat requests for the replay below.`),
    form,
    status,
  );
}

function keysSection(app, reload) {
  const status = out();
  const secret = h("div");
  const rows = app.keys.map((k) => {
    const revoke = h("button", {
      type: "button",
      class: "danger",
      text: "Revoke",
      onclick: () => {
        if (!confirm(`Revoke key ${k.name} (${k.prefix}…)? Requests with it fail within ${me.applies_within_s} s.`)) return;
        act(status, async () => {
          await api("POST", `/keys/${k.id}/revoke`);
          reload();
        });
      },
    });
    return h(
      "tr",
      {},
      td(k.name),
      td(h("code", { text: `${k.prefix}…` })),
      td(when(k.created_at)),
      td(when(k.last_used_at)),
      td(k.revoked_at ? badge(`revoked ${when(k.revoked_at)}`, "bad") : badge("active", "ok")),
      td(k.revoked_at ? "" : revoke),
    );
  });
  const name = input({ name: "name", required: true, maxlength: 64, placeholder: "prod" });
  const create = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        act(status, async () => {
          const key = await api("POST", `/apps/${app.id}/keys`, { name: name.value });
          const copy = h("button", { type: "button", class: "secondary", text: "Copy", onclick: () => navigator.clipboard.writeText(key.key) });
          secret.replaceChildren(
            h("div", { class: "secret" }, h("strong", { text: `Key ${key.name}: ` }), key.key, " ", copy, h("p", { class: "muted", text: "Store it now: it can't be shown again. Reload the page to see it listed." })),
          );
        });
      },
    },
    field("New key's name", name),
    h("button", { type: "submit", text: "Create key" }),
  );
  return section(
    "Keys",
    h("p", { class: "muted", text: "To rotate: create a key, deploy the app with it, wait until the old key's last use stops moving, then revoke it." }),
    table(["Name", "Prefix", "Created", "Last used", "Status", ""], rows),
    create,
    secret,
    status,
  );
}

function routingSection(app, reload) {
  const status = out();
  const feature = input({ name: "feature", required: true, list: "features", placeholder: "summarize" });
  const model = select("model", [["", "(as the request says)"], ...optionsOf(models.rule)], "");
  const experiment = select("experiment", [["", "(no experiment)"], ...optionsOf(models.rule)], "");
  const percent = input({ name: "percent", type: "number", min: 1, max: 99, placeholder: "10" });
  const edit = (f, rule) => {
    feature.value = f;
    model.value = rule.model || "";
    experiment.value = rule.experiment ? rule.experiment.model : "";
    percent.value = rule.experiment ? rule.experiment.percent : "";
  };
  const rows = Object.entries(app.routing).map(([f, rule]) =>
    h(
      "tr",
      {},
      td(f),
      td(rule.model || "(as requested)"),
      td(rule.experiment ? `${rule.experiment.model} for ${rule.experiment.percent}% of users` : "—"),
      td(
        h("button", { type: "button", class: "secondary", text: "Edit", onclick: () => edit(f, rule) }),
        " ",
        h("button", {
          type: "button",
          class: "danger",
          text: "Delete",
          onclick: () => act(status, async () => {
            await api("DELETE", `/apps/${app.id}/routing/${f}`);
            reload();
          }),
        }),
      ),
    ),
  );
  const form = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        act(status, async () => {
          const body = { model: model.value || null, experiment: null };
          if (experiment.value) body.experiment = { model: experiment.value, percent: Number(percent.value) };
          await api("PUT", `/apps/${app.id}/routing/${feature.value}`, body);
          reload();
        });
      },
    },
    field("Feature", feature),
    field("Model", model),
    field("Experiment model", experiment),
    field("% of users", percent),
    h("button", { type: "submit", text: "Save rule" }),
  );
  return section(
    "Routing rules",
    h("p", { class: "muted", text: "A rule's model replaces the one the request names. An experiment sends a share of the feature's users to another model; replay logged requests first to compare." }),
    table(["Feature", "Model", "Experiment", ""], rows, "No rules: every feature uses the model its requests name."),
    form,
    status,
  );
}

function cacheSection(app, reload) {
  const status = out();
  const d = app.defaults.cache;
  const feature = input({ name: "feature", required: true, list: "features", placeholder: "faq" });
  const mode = select("mode", optionsOf(["off", "exact", "semantic"]), d.mode);
  const scope = select("scope", [["user", "per user"], ["app", "shared by the app's users"]], d.scope);
  const similarity = input({ name: "similarity", type: "number", min: 0.01, max: 1, step: 0.01, placeholder: "0.95" });
  const ttl = input({ name: "ttl_s", type: "number", min: 1, value: d.ttl_s });
  const purge = (f) =>
    act(status, async () => {
      if (!confirm(`Delete the cached answers of ${f ? `feature ${f}` : `every feature of ${app.id}`} now?`)) return;
      const result = await api("POST", `/apps/${app.id}/purge-cache`, { feature: f || null });
      return `Deleted ${result.deleted} cached answers.`;
    });
  const rows = Object.entries(app.cache).map(([f, p]) =>
    h(
      "tr",
      {},
      td(f),
      td(p.mode),
      td(p.mode === "off" ? "—" : p.scope),
      tdNum(p.similarity ?? "—"),
      tdNum(num(p.ttl_s)),
      td(
        h("button", {
          type: "button",
          class: "secondary",
          text: "Edit",
          onclick: () => {
            feature.value = f;
            mode.value = p.mode;
            scope.value = p.scope;
            similarity.value = p.similarity ?? "";
            ttl.value = p.ttl_s;
          },
        }),
        " ",
        h("button", { type: "button", class: "secondary", text: "Purge", onclick: () => purge(f) }),
        " ",
        h("button", {
          type: "button",
          class: "danger",
          text: "Reset",
          onclick: () => act(status, async () => {
            await api("DELETE", `/apps/${app.id}/cache/${f}`);
            reload();
          }),
        }),
      ),
    ),
  );
  const form = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        act(status, async () => {
          const body = { mode: mode.value, scope: scope.value, similarity: numberOrNull(similarity.value), ttl_s: Number(ttl.value) };
          await api("PUT", `/apps/${app.id}/cache/${feature.value}`, body);
          reload();
        });
      },
    },
    field("Feature", feature),
    field("Mode", mode),
    field("Scope", scope),
    field("Similarity (semantic)", similarity),
    field("TTL (s)", ttl),
    h("button", { type: "submit", text: "Save rule" }),
    h("button", { type: "button", class: "danger", text: "Purge the whole app", onclick: () => purge(null) }),
  );
  return section(
    "Cache rules",
    h("p", { class: "muted", text: `Other features: ${d.mode}, per ${d.scope}, ${d.ttl_s} s. Answers already stored keep their TTL: purge removes them now.` }),
    table(["Feature", "Mode", "Scope", "Similarity#", "TTL (s)#", ""], rows),
    form,
    status,
  );
}

function guardrailsSection(app, reload) {
  const status = out();
  const d = app.defaults.guardrails;
  const feature = input({ name: "feature", required: true, list: "features", placeholder: "draft" });
  const pii = select("pii", optionsOf(["mask", "off"]), d.pii);
  const restore = input({ name: "restore", type: "checkbox", checked: d.restore });
  const injection = select("injection", optionsOf(["off", "flag", "block"]), d.injection);
  const leaks = select("leaks", optionsOf(["off", "flag", "redact", "block"]), d.leaks);
  const format = select("format", optionsOf(["off", "flag", "reprompt"]), d.format);
  const deny = h("textarea", { name: "deny", placeholder: "one phrase per line" });
  const describe = (p) =>
    `pii ${p.pii}${p.pii === "mask" ? (p.restore ? ", restore" : ", no restore") : ""}, injection ${p.injection}, leaks ${p.leaks}, format ${p.format}`;
  const rows = Object.entries(app.guardrails).map(([f, p]) =>
    h(
      "tr",
      {},
      td(f),
      td(describe(p)),
      td(p.deny.length ? p.deny.join("; ") : "—"),
      td(
        h("button", {
          type: "button",
          class: "secondary",
          text: "Edit",
          onclick: () => {
            feature.value = f;
            pii.value = p.pii;
            restore.checked = p.restore;
            injection.value = p.injection;
            leaks.value = p.leaks;
            format.value = p.format;
            deny.value = p.deny.join("\n");
          },
        }),
        " ",
        h("button", {
          type: "button",
          class: "danger",
          text: "Reset",
          onclick: () => act(status, async () => {
            await api("DELETE", `/apps/${app.id}/guardrails/${f}`);
            reload();
          }),
        }),
      ),
    ),
  );
  const form = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        act(status, async () => {
          const body = {
            pii: pii.value,
            restore: restore.checked,
            injection: injection.value,
            leaks: leaks.value,
            format: format.value,
            deny: deny.value.split("\n").map((s) => s.trim()).filter(Boolean),
          };
          await api("PUT", `/apps/${app.id}/guardrails/${feature.value}`, body);
          reload();
        });
      },
    },
    field("Feature", feature),
    field("PII", pii),
    field("Restore", restore),
    field("Injection", injection),
    field("Leaks", leaks),
    field("Format", format),
    field("Deny phrases", deny),
    h("button", { type: "submit", text: "Save rule" }),
  );
  return section(
    "Guardrails",
    h("p", { class: "muted", text: `Other features: ${describe(d)}.` }),
    table(["Feature", "Checks", "Deny phrases", ""], rows),
    form,
    status,
  );
}

// ---------------------------------------------------------------- logged requests

async function requestsView(appId) {
  const feature = input({ name: "feature", placeholder: "any" });
  const user = input({ name: "user_id", placeholder: "any" });
  const status = out();
  const body = h("tbody");
  const more = h("button", { type: "button", class: "secondary", text: "Older", hidden: true });
  let before = null;

  const load = () =>
    act(status, async () => {
      const query = new URLSearchParams({ limit: "50" });
      if (feature.value) query.set("feature", feature.value);
      if (user.value) query.set("user_id", user.value);
      if (before) query.set("before", before);
      const rows = await api("GET", `/apps/${appId}/requests?${query}`);
      body.append(...rows.map(requestRow));
      before = rows.length ? rows[rows.length - 1].created_at : before;
      more.hidden = rows.length < 50;
      if (!body.children.length) return "No requests kept. Turn the request log on in the app's settings.";
    });
  more.addEventListener("click", load);
  const filter = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        body.replaceChildren();
        before = null;
        load();
      },
    },
    field("Feature", feature),
    field("User id", user),
    h("button", { type: "submit", text: "Filter" }),
  );
  const head = ["Time", "Feature", "User", "Model", "Status", "Cache", "Tokens#", "Cost#", "ms#", "Flags"];
  load();
  return [
    h("h1", { text: `${appId}: logged requests` }),
    h("p", { class: "sub" }, h("a", { href: `#/apps/${appId}`, text: `← ${appId}` }), " · Newest first. Masked: personal data shows as placeholders or [..._REDACTED]."),
    section("Requests", filter, h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, head.map(th))), body)), more, status),
  ];
}

function requestRow(r) {
  const ok = r.status !== null && r.status < 400;
  return h(
    "tr",
    { class: "clickable", onclick: () => go(`#/requests/${r.id}`) },
    td(when(r.created_at)),
    td(r.feature),
    td(r.user_id),
    td(r.model || r.requested_model),
    td(badge(r.status === null ? "left" : `${r.status}${r.error_code ? " " + r.error_code : ""}`, ok ? "ok" : "bad")),
    td(r.cache || "—"),
    tdNum(r.prompt_tokens === null ? "—" : `${num(r.prompt_tokens)} + ${num(r.completion_tokens)}`),
    tdNum(usd(r.cost_usd)),
    tdNum(Math.round(r.duration_ms)),
    td(r.flags.join(", ") || (r.replayable ? "" : badge("not kept"))),
  );
}

async function requestView(requestId) {
  const r = await api("GET", `/requests/${requestId}`);
  const meta = h(
    "dl",
    { class: "meta" },
    [
      ["Request id", r.id],
      ["Time", when(r.created_at)],
      ["App / feature", `${r.app_id} / ${r.feature}`],
      ["User", r.user_id],
      ["Asked for", r.requested_model],
      ["Answered by", r.model ? `${r.provider}/${r.model}` : "—"],
      ["Status", r.status === null ? "the client left first" : `${r.status}${r.error_code ? " " + r.error_code : ""}`],
      ["Stream", r.stream ? "yes" : "no"],
      ["Cache", r.cache || "—"],
      ["Flags", r.flags.join(", ") || "—"],
      ["Duration", `${Math.round(r.duration_ms)} ms`],
    ].flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })]),
  );
  const parts = [
    h("h1", { text: "Logged request" }),
    h("p", { class: "sub" }, h("a", { href: `#/apps/${r.app_id}/requests`, text: `← ${r.app_id}: logged requests` })),
    section("Request", meta),
  ];
  if (!r.replayable) {
    parts.push(section("Messages", h("p", { class: "muted", text: "Not kept: the input guardrails refused the request, or it was too long to keep." })));
    return parts;
  }
  const req = r.request;
  const options = [];
  if (req.tools) options.push(`${req.tools.length} tools`);
  if (req.response_format) options.push(`response_format ${req.response_format.type}`);
  for (const name of ["temperature", "top_p", "max_tokens", "max_completion_tokens", "seed"]) {
    if (req[name] !== undefined) options.push(`${name} ${req[name]}`);
  }
  parts.push(
    section(
      "Messages, as the model got them",
      options.length ? h("p", { class: "muted", text: options.join(" · ") }) : null,
      req.messages.map(messageView),
    ),
  );
  const original = h("div", {}, h("h2", { text: `Answer: ${r.model || r.requested_model}` }), answerView(r.answer), statsView(r));
  const replayed = h("div");
  const model = select("model", optionsOf(models.replay), models.replay.includes("standard") ? "standard" : models.replay[0]);
  const status = out();
  const run = h("button", { type: "submit", text: "Replay" });
  const form = h(
    "form",
    {
      class: "inline",
      onsubmit: (e) => {
        e.preventDefault();
        run.disabled = true;
        replayed.replaceChildren(h("p", { class: "muted", text: "Calling the model…" }));
        act(status, async () => {
          try {
            const result = await api("POST", `/requests/${r.id}/replay`, { model: model.value });
            replayed.replaceChildren(
              h("h2", { text: `Replay: ${result.provider}/${result.model}` }),
              answerView({ ...result.answer, finish_reason: result.finish_reason }),
              statsView({ ...result, flags: result.format_error ? [`format: ${result.format_error}`] : [] }),
            );
          } catch (err) {
            replayed.replaceChildren();
            throw err;
          } finally {
            run.disabled = false;
          }
        });
      },
    },
    field("Model", model),
    run,
  );
  parts.push(
    section(
      "Replay against another model",
      h("p", { class: "muted", text: "Sends these messages straight to the model: no guardrails, cache, limits or re-prompt. The cost is recorded as feature _replay, outside the app's budgets." }),
      form,
      status,
      h("div", { class: "compare" }, original, replayed),
    ),
  );
  return parts;
}

function messageView(m) {
  const text = typeof m.content === "string" ? m.content : (m.content || []).map((p) => p.text).join("\n");
  return h(
    "div",
    { class: "message" },
    h("div", { class: "role", text: m.role + (m.tool_call_id ? ` (result of ${m.tool_call_id})` : "") }),
    text ? h("pre", { text }) : null,
    m.tool_calls ? h("pre", { text: m.tool_calls.map((c) => `${c.function.name}(${c.function.arguments})`).join("\n") }) : null,
  );
}

function answerView(a) {
  if (!a) return h("p", { class: "muted", text: "No answer." });
  return h(
    "div",
    {},
    a.content ? h("pre", { text: a.content }) : h("p", { class: "muted", text: "(no text)" }),
    a.tool_calls ? h("pre", { text: a.tool_calls.map((c) => `${c.function.name}(${c.function.arguments})`).join("\n") }) : null,
    h("p", { class: "muted", text: `finish_reason ${a.finish_reason || "—"}` }),
  );
}

function statsView(r) {
  const tokens = r.prompt_tokens === null || r.prompt_tokens === undefined ? "—" : `${num(r.prompt_tokens)} + ${num(r.completion_tokens)} tokens`;
  const flags = (r.flags || []).length ? ` · ${r.flags.join(", ")}` : "";
  return h("p", { class: "muted", text: `${tokens} · ${usd(r.cost_usd)} · ${Math.round(r.duration_ms)} ms${flags}` });
}

// ---------------------------------------------------------------- spend

async function spendView() {
  const days = Number(new URLSearchParams(location.hash.split("?")[1] || "").get("days")) || 7;
  const data = await api("GET", `/spend?days=${days}`);
  const choose = select("days", [["1", "today"], ["7", "7 days"], ["30", "30 days"], ["90", "90 days"]], String(days));
  choose.addEventListener("change", () => {
    history.replaceState(null, "", `#/spend?days=${choose.value}`);
    render();
  });
  const rows = data.features.map((f) => {
    const served = f.requests + f.cache_hits;
    return h(
      "tr",
      {},
      td(h("a", { href: `#/apps/${f.app_id}`, text: f.app_id })),
      td(f.feature === "_replay" ? h("span", {}, "_replay ", badge("admin replays")) : f.feature),
      tdNum(num(f.requests)),
      tdNum(num(f.cache_hits)),
      tdNum(served ? `${Math.round((f.cache_hits / served) * 100)}%` : "—"),
      tdNum(num(f.prompt_tokens + f.completion_tokens)),
      tdNum(usd(f.cost_usd)),
      tdNum(usd(f.saved_usd)),
      tdNum(f.requests ? usd(f.cost_usd / f.requests) : "—"),
    );
  });
  return [
    h("h1", { text: "Top-spending features" }),
    h("p", { class: "sub", text: `${data.since} to ${data.until}, days in ${data.timezone}. From the usage ledger, up to a second behind.` }),
    section(
      "Features by spend",
      h("form", { class: "inline" }, field("Period", choose)),
      table(["App", "Feature", "Model calls#", "Cache hits#", "Hit rate#", "Tokens#", "Spend#", "Saved by cache#", "Per call#"], rows, "No spend in this period."),
    ),
  ];
}

render();
