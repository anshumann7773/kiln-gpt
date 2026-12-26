// The chat page. The model itself runs in worker.js.
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const MODEL_URL = params.get("model") || "kiln.bin";
const SEED = params.has("seed") ? +params.get("seed") : null;  // fixed seed: same answers every time

const STARTERS = [
  "Who are you?",
  "Why is the sky blue?",
  "Write a short poem about the sea.",
  "What is photosynthesis?",
  "Give me three tips for studying.",
  "What is the capital of France?",
];

const HEAT = ["#6b2420", "#b4381a", "#e8700f", "#f6b23c", "#fde9a6", "#fffaf0"].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
// probability -> colour of hot material; sqrt so that 5% and 20% look different
export function heat(p) {
  const x = Math.sqrt(Math.max(0, Math.min(1, p))) * (HEAT.length - 1);
  const i = Math.min(HEAT.length - 2, Math.floor(x)), f = x - i;
  const c = HEAT[i].map((v, k) => Math.round(v + (HEAT[i + 1][k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// for text on the dark background: never darker than a readable ember red (contrast >= 4.5:1)
const textHeat = (p) => heat(0.13 + 0.87 * p);

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let busy = false, info = null, current = null, tokens = [], selected = null, turnNo = 0;

function show(text) {
  // make whitespace in tokens visible in the inspector
  return text.replace(/\n/g, "\u21b5").replace(/^ /, "\u2423").replace(/ $/, "\u2423") || "\u2205";
}

function setBusy(b) {
  busy = b;
  $("send").textContent = b ? "Stop" : "Send";
  $("send").classList.toggle("stop", b);
  $("q").disabled = b;
  if (!b) $("q").focus();
}

function addTurn(cls, text) {
  $("empty").hidden = true;
  const d = document.createElement("div");
  d.className = `turn ${cls}`;
  if (text !== undefined) d.textContent = text;
  $("log").appendChild(d);
  $("log").scrollTop = $("log").scrollHeight;
  return d;
}

function ask(text) {
  text = text.trim();
  if (!text || busy || !info) return;
  addTurn("user", text);
  const t = addTurn("kiln");
  current = document.createElement("div");
  current.className = "answer reading";
  current.dataset.turn = ++turnNo;
  t.appendChild(current);
  tokens[turnNo] = [];
  $("q").value = "";
  autosize();
  setBusy(true);
  worker.postMessage({ type: "generate", text, temperature: +$("temp").value, maxNew: +$("max").value, seed: SEED });
}

function select(span) {
  document.querySelectorAll(".answer .t.on").forEach((s) => s.classList.remove("on"));
  span.classList.add("on");
  const tk = tokens[span.dataset.turn][span.dataset.i];
  selected = { turn: +span.dataset.turn, i: +span.dataset.i };
  $("inspect-empty").hidden = true;
  $("inspect-body").hidden = false;
  $("inspect").classList.add("open");
  $("pick-token").textContent = show(tk.raw);
  $("pick-token").style.color = textHeat(tk.prob);
  $("pick-prob").textContent = `${(100 * tk.prob).toFixed(1)}% sure`;
  const alts = $("alts");
  alts.replaceChildren();
  const others = tk.top.reduce((s, [, p]) => s + p, 0);
  for (const [w, p] of [...tk.top, ["(everything else)", Math.max(0, 1 - others)]]) {
    const li = document.createElement("li");
    if (w === tk.raw) li.className = "chosen";
    const a = document.createElement("span"); a.className = "w"; a.textContent = w === "(everything else)" ? w : show(w);
    const b = document.createElement("span"); b.className = "b"; b.style.width = `${Math.max(2, 100 * p)}%`; b.style.background = heat(p);
    const c = document.createElement("span"); c.className = "p"; c.textContent = `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`;
    const bw = document.createElement("span"); bw.className = "bw"; bw.appendChild(b);
    li.append(a, bw, c);
    alts.appendChild(li);
  }
  $("heads").replaceChildren();
  $("looked").replaceChildren();
  // attention of the current answer only (older answers are not kept)
  if (+span.dataset.turn === turnNo) worker.postMessage({ type: "attention", index: +span.dataset.i });
  else $("looked").textContent = "Attention is kept for the latest answer only.";
}

let att = null;
function drawHeads(msg) {
  att = msg;
  const L = info.layers, H = info.heads, grid = $("heads");
  grid.style.gridTemplateColumns = `repeat(${H}, 1fr)`;
  grid.replaceChildren();
  // colour each head by how far back it looks: bright = reads distant context
  for (let l = 0; l < L; l++)
    for (let h = 0; h < H; h++) {
      const a = msg.layers[l * H + h];
      let self = a[a.length - 1];
      const btn = document.createElement("button");
      btn.style.background = heat(1 - self);
      btn.title = `Layer ${l + 1}, head ${h + 1}`;
      btn.setAttribute("aria-label", `Layer ${l + 1}, head ${h + 1}`);
      btn.onclick = () => { grid.querySelectorAll(".on").forEach((b) => b.classList.remove("on")); btn.classList.add("on"); drawLooked(l * H + h); };
      grid.appendChild(btn);
    }
  // start with the head that is most concentrated on one earlier token
  let best = 0, bestV = -1;
  msg.layers.forEach((a, k) => { const m = Math.max(...a.slice(0, -1)); if (m > bestV) { bestV = m; best = k; } });
  grid.children[best]?.classList.add("on");
  drawLooked(best);
}

function drawLooked(k) {
  const a = att.layers[k], ctx = att.context, box = $("looked");
  box.replaceChildren();
  const start = Math.max(0, ctx.length - 60);  // the last 60 tokens are enough to see the pattern
  if (start > 0) box.append("\u2026 ");
  const mx = Math.max(...a);
  for (let i = start; i < ctx.length; i++) {
    const s = document.createElement("span");
    s.textContent = ctx[i].startsWith("<|") ? `[${ctx[i].slice(2, -2).replace("_", " ")}]` : ctx[i];
    const w = a[i] / mx;
    s.style.background = w > 0.05 ? heat(w).replace("rgb", "rgba").replace(")", `,${0.25 + 0.6 * w})`) : "transparent";
    s.style.color = w > 0.5 ? "#2a1406" : "";
    s.title = `${(100 * a[i]).toFixed(1)}%`;
    box.appendChild(s);
  }
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") {
    const pct = m.total ? (100 * m.loaded) / m.total : 0;
    $("load-bar").style.width = `${pct}%`;
    $("load-text").textContent = `Downloading the model: ${(m.loaded / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB`;
  } else if (m.type === "ready") {
    info = m.info;
    $("load").hidden = true;
    $("empty").hidden = false;
    $("q").disabled = $("send").disabled = false;
    $("param-count").textContent = `${Math.round(info.params / 1e6)} million`;
    $("n-layers").textContent = info.layers;
    $("q").focus();
  } else if (m.type === "reading") {
    $("meter").textContent = `Reading your message: ${m.done} of ${m.total} tokens`;
  } else if (m.type === "token") {
    current.classList.remove("reading");
    current.classList.add("writing");
    tokens[turnNo][m.index] = m;
    const s = document.createElement("span");
    s.className = "t";
    s.textContent = m.text;
    s.style.color = textHeat(m.prob);
    s.dataset.turn = turnNo;
    s.dataset.i = m.index;
    s.tabIndex = -1;
    current.appendChild(s);
    const log = $("log");
    if (log.scrollHeight - log.scrollTop - log.clientHeight < 120) log.scrollTop = log.scrollHeight;
  } else if (m.type === "done") {
    if (current) current.classList.remove("reading", "writing");
    const notes = { full: `The conversation is too long for Kiln's ${info.context.toLocaleString("en")}-token memory. Start a new chat to continue.`,
      stopped: m.lost ? "Stopped. Kiln forgot this conversation; your next message starts a new one." : "Stopped.",
      length: "Cut at the longest-answer setting." };
    if (notes[m.reason] && current) {
      const n = document.createElement("div"); n.className = "note"; n.textContent = notes[m.reason];
      current.after(n);
    }
    if (m.tokensPerSecond) $("meter").textContent = `${m.tokens} tokens at ${m.tokensPerSecond.toFixed(0)} per second on your computer${info.simd ? "" : " (no WebAssembly SIMD here, so slower)"}. Memory used: ${m.used} of ${m.context} tokens.`;
    else $("meter").textContent = "";
    setBusy(false);
  } else if (m.type === "attention") {
    if (selected && selected.turn === turnNo && selected.i === m.index) drawHeads(m);
  } else if (m.type === "error") {
    $("load-text").textContent = `Something went wrong: ${m.message}`;
    $("meter").textContent = m.message;
    setBusy(false);
  }
};

$("log").addEventListener("click", (e) => {
  const s = e.target.closest(".t");
  if (s) select(s);
});
$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) worker.postMessage({ type: "stop" });
  else ask($("q").value);
});
function autosize() { const q = $("q"); q.style.height = "auto"; q.style.height = `${Math.min(180, q.scrollHeight)}px`; }
$("q").addEventListener("input", autosize);
$("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask").requestSubmit(); }
});
for (const s of STARTERS) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = s;
  b.onclick = () => ask(s);
  $("starters").appendChild(b);
}
$("close-inspect").onclick = () => {
  $("inspect").classList.remove("open");
  document.querySelectorAll(".answer .t.on").forEach((s) => s.classList.remove("on"));
};
$("temp").oninput = () => ($("temp-out").textContent = $("temp").value);
$("max").oninput = () => ($("max-out").textContent = $("max").value);
$("reset").onclick = () => {
  if (busy) return;
  worker.postMessage({ type: "reset" });
  $("log").querySelectorAll(".turn").forEach((t) => t.remove());
  $("empty").hidden = false;
  $("inspect-empty").hidden = false;
  $("inspect-body").hidden = true;
  $("meter").textContent = "";
  tokens = []; turnNo = 0;
};
worker.postMessage({ type: "load", url: new URL(MODEL_URL, location.href).href });
