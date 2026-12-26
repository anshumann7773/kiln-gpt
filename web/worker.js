// Runs the model off the main thread so the page stays responsive.
// Messages in:  {type:"load", url}  {type:"generate", text, temperature, maxNew}  {type:"stop"}
//               {type:"attention", index}  {type:"reset"}
// Messages out: {type:"progress", loaded, total}  {type:"ready", info}  {type:"token", ...}
//               {type:"done", reason, tokensPerSecond}  {type:"attention", index, layers}  {type:"error", message}
import { Model, loadWasm, sample } from "./engine.js";

let model = null;
let fed = [];            // tokens already in the model's cache
let stopFlag = false;
let attention = [];      // attention of each generated token of the current answer
let contextIds = [];     // all token ids in the cache, to label attention targets

async function fetchWithProgress(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the model (${res.status}).`);
  const total = +res.headers.get("content-length") || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    postMessage({ type: "progress", loaded, total });
  }
  const buf = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf.buffer;
}

// small seeded random number generator (mulberry32), for reproducible answers
function seeded(a) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function tokenText(id) {
  return model.tok.decode([id]);
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") {
      const [buf, wasmBytes] = await Promise.all([
        fetchWithProgress(m.url),
        fetch(new URL("./kernel.wasm", import.meta.url)).then((r) => r.arrayBuffer()).catch(() => null),
      ]);
      const wasm = wasmBytes ? await loadWasm(wasmBytes) : null;
      model = new Model(buf, wasm);
      const c = model.cfg;
      postMessage({ type: "ready", info: { params: model.header.params, layers: c.n_layer, heads: c.n_head,
        width: c.n_embd, context: c.seq_len, vocab: c.vocab_size, simd: !!wasm } });
    } else if (m.type === "reset") {
      model.reset(); fed = []; contextIds = [];
    } else if (m.type === "stop") {
      stopFlag = true;
    } else if (m.type === "attention") {
      const a = attention[m.index];
      if (!a) return;
      postMessage({ type: "attention", index: m.index, pos: a.pos, layers: a.layers,
        context: contextIds.slice(0, a.pos + 1).map(tokenText) });
    } else if (m.type === "generate") {
      stopFlag = false;
      attention = [];
      const rng = m.seed === null || m.seed === undefined ? Math.random : seeded(m.seed + fed.length);
      const tok = model.tok;
      // The conversation lives in the cache as tokens; only the new turn is read.
      const S = tok.special;
      const turn = [...(fed.length ? [] : [S["<|bos|>"]]), S["<|user_start|>"], ...tok.encode(m.text), S["<|user_end|>"], S["<|assistant_start|>"]];
      const maxNew = m.maxNew || 300;
      if (fed.length + turn.length + 8 > model.cfg.seq_len) { postMessage({ type: "done", reason: "full" }); return; }
      const prompt = [...fed, ...turn];
      const same = fed.length;
      let logits;
      const t0 = performance.now();
      for (let i = same; i < prompt.length; i++) {
        logits = model.step(prompt[i]);
        fed.push(prompt[i]); contextIds.push(prompt[i]);
        if ((i - same) % 16 === 0) postMessage({ type: "reading", done: i - same + 1, total: prompt.length - same });
        if (i % 32 === 0) await new Promise((r) => setTimeout(r, 0));  // let "stop" messages in
        if (stopFlag) { model.reset(); fed = []; contextIds = []; postMessage({ type: "done", reason: "stopped", lost: true }); return; }
      }
      const end = new Set([tok.special["<|assistant_end|>"], tok.special["<|bos|>"]]);
      let n = 0, reason = "length";
      const tGen = performance.now();
      let pending = [];
      while (n < maxNew) {
        const s = sample(logits, { temperature: m.temperature, topK: m.topK || 40, rng });
        if (end.has(s.token)) { reason = "end"; break; }
        if (model.pos >= model.cfg.seq_len) { reason = "full"; break; }
        const index = n;
        logits = model.step(s.token, true);
        fed.push(s.token); contextIds.push(s.token);
        attention[index] = { pos: model.pos - 1, layers: model.lastAttention };
        // a token can end in the middle of a UTF-8 character: hold it until the character is complete
        pending.push(s.token);
        const text = tok.decode(pending);
        const complete = !text.endsWith("\ufffd");
        postMessage({ type: "token", index, id: s.token, text: complete ? text : "", raw: tokenText(s.token),
          prob: s.prob, top: s.top.map(([id, p]) => [tokenText(id), p]) });
        if (complete) pending = [];
        n++;
        await new Promise((r) => setTimeout(r, 0));
        if (stopFlag) { reason = "stopped"; break; }
      }
      // the model must see its own end marker so the next turn continues the same cache
      if (reason === "end" || reason === "stopped" || reason === "length") {
        const endTok = tok.special["<|assistant_end|>"];
        if (model.pos < model.cfg.seq_len) { model.step(endTok); fed.push(endTok); contextIds.push(endTok); }
      }
      const secs = (performance.now() - tGen) / 1000;
      postMessage({ type: "done", reason, tokens: n, tokensPerSecond: n / Math.max(secs, 1e-3),
        readSeconds: (tGen - t0) / 1000, used: model.pos, context: model.cfg.seq_len });
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
