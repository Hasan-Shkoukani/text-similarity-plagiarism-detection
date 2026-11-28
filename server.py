"""Local test-area server: serves docs/ and calls the LLMs configured in .env (keys never reach the browser).
Run: python server.py [port]   then open http://127.0.0.1:8000"""
import json, os, re, sys, urllib.request, urllib.error
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).parent
MAX_PROMPT = 2500  # 2 x 500 chars + instructions; blocks using this as a general-purpose proxy


def load_judges(env_path=ROOT / ".env"):
    env = dict(os.environ)
    if Path(env_path).exists():
        for line in Path(env_path).read_text().splitlines():
            m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$", line)
            if m and not line.lstrip().startswith("#"): env[m.group(1)] = m.group(2).strip('"\'')
    out = []
    for n in range(1, 10):
        g = lambda k: env.get(f"JUDGE{n}_{k}", "")
        if g("MODEL") and g("MODEL") != "your-model-id" and g("TYPE") in ("openai", "anthropic"):
            out.append(dict(name=g("NAME") or f"Judge {n}", type=g("TYPE"), base=g("BASE"), model=g("MODEL"), key=g("KEY")))
    return out


def call(j, prompt):
    if j["type"] == "anthropic":
        url = (j["base"] or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        hdr = {"x-api-key": j["key"], "anthropic-version": "2023-06-01"}
        body = {"model": j["model"], "max_tokens": 400, "messages": [{"role": "user", "content": prompt}]}
    else:
        url = (j["base"] or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        hdr = {"authorization": "Bearer " + j["key"]} if j["key"] else {}
        body = {"model": j["model"], "max_completion_tokens": 1000, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **hdr})
    with urllib.request.urlopen(req, timeout=120) as r: d = json.load(r)
    return "".join(x.get("text", "") for x in d["content"]) if j["type"] == "anthropic" else d["choices"][0]["message"]["content"] or ""


class H(SimpleHTTPRequestHandler):
    judges = []
    def __init__(self, *a, **k): super().__init__(*a, directory=str(ROOT / "docs"), **k)
    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/api/config": return self._json(200, [dict(name=j["name"], model=j["model"]) for j in self.judges])  # no keys
        super().do_GET()
    def do_POST(self):
        if self.path != "/api/judge": return self._json(404, {"error": "not found"})
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            i, p = int(d["judge"]), str(d["prompt"])
            if not 0 <= i < len(self.judges) or len(p) > MAX_PROMPT: return self._json(400, {"error": "bad request"})
            self._json(200, {"text": call(self.judges[i], p)})
        except urllib.error.HTTPError as e: self._json(502, {"error": f"{e.code} {e.read()[:160].decode(errors='replace')}"})
        except Exception as e: self._json(502, {"error": str(e)[:200]})
    def log_message(self, *a): pass


if __name__ == "__main__":
    H.judges = load_judges()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"{len(H.judges)} judge(s) from .env: {[j['name'] + '/' + j['model'] for j in H.judges] or 'none (copy .env.example to .env)'}")
    print(f"http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()  # localhost only
