// Kiln's inference engine in plain JavaScript: no libraries, no GPU.
// Runs the same maths as kiln/model.py (modern design) on 8-bit weights.
// Works in a browser Web Worker and in Node (tests/test_web.py compares it
// with PyTorch).

export class Tokenizer {
  constructor(t) {
    // JS regexes have no possessive quantifiers; for this pattern the greedy
    // versions split text the same way (checked by the test),
    // and older browsers lack (?i:...), so the contractions are spelled out.
    const src = t.pattern.replaceAll("?+", "?").replaceAll("++", "+")
      .replace("(?i:[sdmt]|ll|ve|re)", "(?:[sdmtSDMT]|[lL][lL]|[vV][eE]|[rR][eE])");
    this.pat = new RegExp(src, "gu");
    this.special = t.special;
    this.specialById = {};
    for (const [s, i] of Object.entries(t.special)) this.specialById[i] = s;
    this.ranks = new Map();
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    t.merges.forEach(([a, b], i) => {
      this.ranks.set(a * 65536 + b, 256 + i);
      const x = this.vocab[a], y = this.vocab[b];
      const z = new Uint8Array(x.length + y.length);
      z.set(x); z.set(y, x.length);
      this.vocab.push(z);
    });
    this.enc = new TextEncoder();
    this.cache = new Map();
  }
  encodeChunk(bytes) {
    let ids = Array.from(bytes);
    while (ids.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1], out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(bestRank); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    return ids;
  }
  encode(text) {
    const out = [];
    for (const m of text.matchAll(this.pat)) {
      let ids = this.cache.get(m[0]);
      if (!ids) { ids = this.encodeChunk(this.enc.encode(m[0])); if (this.cache.size < 50000) this.cache.set(m[0], ids); }
      out.push(...ids);
    }
    return out;
  }
  tokenBytes(id) {
    return this.specialById[id] !== undefined ? this.enc.encode(this.specialById[id]) : this.vocab[id];
  }
  decode(ids) {
    const parts = ids.map((i) => this.tokenBytes(i));
    const n = parts.reduce((s, p) => s + p.length, 0);
    const all = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { all.set(p, o); o += p.length; }
    return new TextDecoder().decode(all);
  }
  chatPrompt(messages) {
    const s = this.special, ids = [s["<|bos|>"]];
    for (const m of messages) {
      if (m.role === "user") ids.push(s["<|user_start|>"], ...this.encode(m.content), s["<|user_end|>"]);
      else ids.push(s["<|assistant_start|>"], ...this.encode(m.content), s["<|assistant_end|>"]);
    }
    ids.push(s["<|assistant_start|>"]);
    return ids;
  }
}

export async function loadWasm(bytes) {
  try {
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return instance;
  } catch (e) {
    return null;  // no SIMD support: plain JavaScript
  }
}

export function parseModel(buffer) {
  const u8 = new Uint8Array(buffer);
  const magic = new TextDecoder().decode(u8.subarray(0, 4));
  if (magic !== "KILN") throw new Error("not a Kiln model file");
  const hlen = new DataView(buffer).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + hlen)));
  const base = 8 + hlen;
  const T = {};
  for (const [name, t] of Object.entries(header.tensors)) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    T[name] = t.dtype === "int8" ? new Int8Array(buffer, base + t.offset, n) : new Float32Array(buffer, base + t.offset, n);
  }
  return { header, T };
}

// out[r] = scale[r] * sum_c q[r, c] * x[c]
function matvec(q, scale, x, out, rows, cols) {
  for (let r = 0; r < rows; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const o = r * cols;
    let c = 0;
    for (; c + 3 < cols; c += 4) {
      s0 += q[o + c] * x[c];
      s1 += q[o + c + 1] * x[c + 1];
      s2 += q[o + c + 2] * x[c + 2];
      s3 += q[o + c + 3] * x[c + 3];
    }
    for (; c < cols; c++) s0 += q[o + c] * x[c];
    out[r] = (s0 + s1 + s2 + s3) * scale[r];
  }
}

function rmsnorm(x, out, off = 0, n = x.length) {
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[off + i] * x[off + i];
  const inv = 1 / Math.sqrt(ss / n + 1.1920928955078125e-7);  // torch's default eps for float32
  for (let i = 0; i < n; i++) out[off + i] = x[off + i] * inv;
}

export class Model {
  // `wasm`: optional WebAssembly instance of kernel.wasm (about 3x faster).
  constructor(buffer, wasm = null) {
    let { header, T } = parseModel(buffer);
    this.header = header;
    this.wasm = wasm;
    const c0 = header.config, d0 = c0.n_embd;
    const bufSizes = { x: d0, h: d0, qkv: 3 * d0, att: d0, tmp: d0, ff: 4 * d0, logits: c0.vocab_size };
    let views = null;
    if (wasm) {
      // copy weights and work buffers into WebAssembly memory once
      const ex = wasm.exports, ptrs = {};
      for (const [n, a] of Object.entries(T)) ptrs[n] = [ex.alloc(a.byteLength), a];
      const bptr = {};
      for (const [n, len] of Object.entries(bufSizes)) bptr[n] = ex.alloc(4 * len);
      const mem = ex.memory.buffer;  // take the buffer only after the last alloc (growing replaces it)
      const T2 = {};
      for (const [n, [p, a]] of Object.entries(ptrs)) {
        T2[n] = a instanceof Int8Array ? new Int8Array(mem, p, a.length) : new Float32Array(mem, p, a.length);
        T2[n].set(a);
      }
      T = T2;
      views = {};
      for (const [n, len] of Object.entries(bufSizes)) views[n] = new Float32Array(mem, bptr[n], len);
    }
    this.T = T;
    const c = (this.cfg = header.config);
    this.tok = new Tokenizer(header.tokenizer);
    const d = c.n_embd, hd = d / c.n_head;
    this.hd = hd;
    // rotary tables, as rope_tables() in model.py
    this.cos = new Float32Array(c.seq_len * hd / 2);
    this.sin = new Float32Array(c.seq_len * hd / 2);
    for (let p = 0; p < c.seq_len; p++)
      for (let i = 0; i < hd / 2; i++) {
        const inv = 1 / Math.pow(10000, (2 * i) / hd);
        const f = Math.fround(Math.fround(p) * Math.fround(inv));
        this.cos[p * hd / 2 + i] = Math.cos(f);
        this.sin[p * hd / 2 + i] = Math.sin(f);
      }
    for (const [n, len] of Object.entries(bufSizes)) this[n] = views ? views[n] : new Float32Array(len);
    this.scores = new Float32Array(c.seq_len);
    this.mv = wasm
      ? (q, s, x, out, rows, cols) => wasm.exports.matvec(q.byteOffset, s.byteOffset, x.byteOffset, out.byteOffset, rows, cols)
      : matvec;
    this.kc = [], this.vc = [];
    for (let l = 0; l < c.n_layer; l++) {
      this.kc.push(new Float32Array(c.seq_len * d));
      this.vc.push(new Float32Array(c.seq_len * d));
    }
    this.pos = 0;
    this.lastAttention = null;  // attention of the last token, per layer and head (for the page)
  }
  reset() { this.pos = 0; }
  w(name) { return [this.T[name + ".q"], this.T[name + ".scale"]]; }

  // Feed one token at position this.pos; returns the logits for the next one.
  step(token, wantAttention = false) {
    const c = this.cfg, d = c.n_embd, H = c.n_head, hd = this.hd, half = hd / 2, pos = this.pos;
    if (pos >= c.seq_len) throw new Error("context full");
    const { x, h, qkv, att, tmp, ff, scores } = this;
    const [eq, es] = this.w("wte.weight");
    for (let i = 0; i < d; i++) x[i] = eq[token * d + i] * es[token];
    rmsnorm(x, x);
    const attn = wantAttention ? [] : null;
    for (let l = 0; l < c.n_layer; l++) {
      const pre = `blocks.${l}.`;
      rmsnorm(x, h);
      this.mv(...this.w(pre + "attn.qkv.weight"), h, qkv, 3 * d, d);
      const K = this.kc[l], V = this.vc[l];
      for (let hh = 0; hh < H; hh++) {
        const qo = hh * hd, ko = d + hh * hd, vo = 2 * d + hh * hd;
        for (const o of [qo, ko]) {  // rotary position, then normalise (same order as model.py)
          for (let i = 0; i < half; i++) {
            const cs = this.cos[pos * half + i], sn = this.sin[pos * half + i];
            const a = qkv[o + i], b = qkv[o + half + i];
            qkv[o + i] = a * cs + b * sn;
            qkv[o + half + i] = -a * sn + b * cs;
          }
          rmsnorm(qkv, qkv, o, hd);
        }
        for (let i = 0; i < hd; i++) { K[pos * d + hh * hd + i] = qkv[ko + i]; V[pos * d + hh * hd + i] = qkv[vo + i]; }
        const sc = 1 / Math.sqrt(hd);
        let mx = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0;
          const kb = t * d + hh * hd;
          for (let i = 0; i < hd; i++) s += qkv[qo + i] * K[kb + i];
          s *= sc;
          scores[t] = s;
          if (s > mx) mx = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - mx); sum += scores[t]; }
        for (let i = 0; i < hd; i++) att[hh * hd + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const p = scores[t] / sum, vb = t * d + hh * hd;
          for (let i = 0; i < hd; i++) att[hh * hd + i] += p * V[vb + i];
        }
        if (attn) attn.push(Float32Array.from(scores.subarray(0, pos + 1), (s) => s / sum));
      }
      this.mv(...this.w(pre + "attn.proj.weight"), att, tmp, d, d);
      for (let i = 0; i < d; i++) x[i] += tmp[i];
      rmsnorm(x, h);
      this.mv(...this.w(pre + "mlp.fc.weight"), h, ff, 4 * d, d);
      for (let i = 0; i < 4 * d; i++) { const v = ff[i] > 0 ? ff[i] : 0; ff[i] = v * v; }
      this.mv(...this.w(pre + "mlp.proj.weight"), ff, tmp, d, 4 * d);
      for (let i = 0; i < d; i++) x[i] += tmp[i];
    }
    rmsnorm(x, h);
    this.mv(...this.w("lm_head.weight"), h, this.logits, c.vocab_size, d);
    if (c.softcap) { const cap = c.softcap; for (let i = 0; i < c.vocab_size; i++) this.logits[i] = cap * Math.tanh(this.logits[i] / cap); }
    this.pos++;
    this.lastAttention = attn;
    return this.logits;
  }
}

// Turn logits into a choice. Returns {token, prob, top: [[id, prob], ...]}.
export function sample(logits, { temperature = 0.7, topK = 40, rng = Math.random } = {}) {
  const n = logits.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
  const p = new Float32Array(n);
  let s = 0;
  for (let i = 0; i < n; i++) { p[i] = Math.exp(logits[i] - mx); s += p[i]; }
  for (let i = 0; i < n; i++) p[i] /= s;
  const idx = Array.from({ length: n }, (_, i) => i);
  // partial sort: the topK most likely tokens
  const K = Math.max(5, topK);
  const top = [];
  for (const i of idx) {
    if (top.length < K) { top.push(i); if (top.length === K) top.sort((a, b) => p[b] - p[a]); }
    else if (p[i] > p[top[K - 1]]) { top[K - 1] = i; let j = K - 1; while (j > 0 && p[top[j]] > p[top[j - 1]]) { [top[j], top[j - 1]] = [top[j - 1], top[j]]; j--; } }
  }
  if (top.length < K) top.sort((a, b) => p[b] - p[a]);
  let token;
  if (temperature <= 0) token = top[0];
  else {
    const cand = top.slice(0, topK);
    const w = cand.map((i) => Math.exp((logits[i] - mx) / temperature));
    const tot = w.reduce((a, b) => a + b, 0);
    let r = rng() * tot;
    token = cand[cand.length - 1];
    for (let j = 0; j < cand.length; j++) { r -= w[j]; if (r <= 0) { token = cand[j]; break; } }
  }
  return { token, prob: p[token], top: top.slice(0, 5).map((i) => [i, p[i]]) };
}
