// Screenshots of the chat page for the README.
// Serve web/ first (python -m http.server 8765 -d web), then: node tools/screenshots.js
const { chromium } = require("playwright");
const OUT = process.argv[2] || "docs/img";
const QUESTIONS = (process.env.QUESTIONS || "Who are you?|Why is the sky blue?").split("|");
(async () => {
  const fs = require("fs");
  fs.mkdirSync(OUT, { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  await p.goto("http://localhost:8765/?seed=1");
  await p.waitForSelector("#empty:not([hidden])", { timeout: 60000 });
  await p.screenshot({ path: `${OUT}/start.png` });
  for (const q of QUESTIONS) {
    await p.fill("#q", q);
    await p.keyboard.press("Enter");
    await p.waitForFunction(() => document.querySelector("#send").textContent === "Send", null, { timeout: 120000 });
  }
  // inspect the least sure word of the last answer
  const answers = await p.$$(".answer");
  const last = answers[answers.length - 1];
  const idx = await last.$$eval(".t", (els) => {
    let best = 0, bp = Infinity;
    els.forEach((e, i) => { const v = getComputedStyle(e).color.match(/\d+/g).slice(0, 3).reduce((a, x) => a + +x, 0); if (v < bp && e.textContent.trim().length > 2) { bp = v; best = i; } });
    return best;
  });
  const spans = await last.$$(".t");
  await spans[idx].click();
  await p.waitForTimeout(800);
  await p.screenshot({ path: `${OUT}/chat.png` });
  if (process.env.ANSWERS) fs.writeFileSync(process.env.ANSWERS, JSON.stringify(await p.$$eval(".answer", (els) => els.map((e) => e.innerText)), null, 1));
  await p.setViewportSize({ width: 390, height: 844 });
  await p.waitForTimeout(400);
  await p.screenshot({ path: `${OUT}/phone.png` });
  await b.close();
})();
