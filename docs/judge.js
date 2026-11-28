// Pure helpers shared by index.html and the node test.
const LABELS = ["plagiarized", "paraphrased", "unrelated"];
const LIMITS = { pairs: 20, chars: 500 };
const PROMPT = (a, b) => `You are judging a pair of text passages.
Classify their relationship as exactly one of:
- plagiarized: Text B is a verbatim or near-verbatim copy of Text A.
- paraphrased: Text B expresses the same content as Text A in different words.
- unrelated: the passages do not share the same content.

Text A: ${a}

Text B: ${b}

Reply with only a JSON object: {"reasoning": "<one or two sentences>", "label": "<plagiarized|paraphrased|unrelated>"}`;

function csvRows(s) { // minimal RFC4180 parser
  const rows = []; let row = [], f = "", q = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) { if (c === '"') { if (s[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ",") { row.push(f); f = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && s[i + 1] === "\n") i++; row.push(f); rows.push(row); row = []; f = ""; }
    else f += c;
  }
  if (f || row.length) { row.push(f); rows.push(row); }
  return rows.filter(r => r.some(x => x.trim()));
}

// Accepts CSV with header text_a,text_b[,label] or lines "A ||| B". Throws on limit violations.
function parsePairs(s) {
  s = s.trim(); if (!s) throw new Error("No data.");
  let pairs;
  if (s.includes("|||")) pairs = s.split(/\r?\n/).filter(l => l.trim()).map(l => { const [a, b] = l.split("|||"); return { a: (a || "").trim(), b: (b || "").trim() }; });
  else {
    const r = csvRows(s), h = r[0].map(x => x.trim().toLowerCase());
    const ia = h.indexOf("text_a"), ib = h.indexOf("text_b"), il = h.indexOf("label");
    if (ia < 0 || ib < 0) throw new Error('CSV needs header "text_a,text_b" (optional "label"), or use lines "A ||| B".');
    pairs = r.slice(1).map(x => ({ a: (x[ia] || "").trim(), b: (x[ib] || "").trim(), gold: il >= 0 ? (x[il] || "").trim().toLowerCase() : "" }));
  }
  if (pairs.some(p => !p.a || !p.b)) throw new Error("Every pair needs both texts.");
  if (pairs.length > LIMITS.pairs) throw new Error(`Limit is ${LIMITS.pairs} pairs (got ${pairs.length}).`);
  if (pairs.some(p => p.a.length > LIMITS.chars || p.b.length > LIMITS.chars)) throw new Error(`Each text must be at most ${LIMITS.chars} characters.`);
  return pairs;
}

function parseLabel(raw) { // null if unparseable: never guess
  const m = /\{[\s\S]*\}/.exec(raw || ""); if (!m) return null;
  try { const l = String(JSON.parse(m[0]).label || "").trim().toLowerCase(); return LABELS.includes(l) ? l : null; } catch { return null; }
}

function majority(labels) { // >half of runs, else null (same rule as the study)
  const c = {}; labels.forEach(l => { if (l) c[l] = (c[l] || 0) + 1; });
  const [k, v] = Object.entries(c).sort((x, y) => y[1] - x[1])[0] || [];
  return v > labels.length / 2 ? k : null;
}

async function askLLM(j, a, b, signal) {
  const msg = PROMPT(a, b);
  if (j.type === "anthropic") {
    const r = await fetch((j.base || "https://api.anthropic.com").replace(/\/$/, "") + "/v1/messages", { method: "POST", signal,
      headers: { "content-type": "application/json", "x-api-key": j.key, "anthropic-version": "2023-06-01", "anthropic-dangerous-direct-browser-access": "true" },
      body: JSON.stringify({ model: j.model, max_tokens: 400, messages: [{ role: "user", content: msg }] }) });
    if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 160)}`);
    return ((await r.json()).content || []).map(x => x.text || "").join("");
  }
  const headers = { "content-type": "application/json" }; if (j.key) headers.authorization = "Bearer " + j.key;
  const r = await fetch((j.base || "https://api.openai.com/v1").replace(/\/$/, "") + "/chat/completions", { method: "POST", signal, headers,
    body: JSON.stringify({ model: j.model, max_completion_tokens: 1000, messages: [{ role: "user", content: msg }] }) });
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 160)}`);
  return (await r.json()).choices?.[0]?.message?.content || "";
}

if (typeof module !== "undefined") module.exports = { LABELS, LIMITS, PROMPT, csvRows, parsePairs, parseLabel, majority, askLLM };
