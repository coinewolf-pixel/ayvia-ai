from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_JS = ROOT / "web" / "app.js"
APP_HTML = ROOT / "web" / "app.html"


def _js() -> str:
    return APP_JS.read_text(encoding="utf-8")


def _extract_function(src: str, name: str) -> str:
    needle = "function " + name
    start = src.find(needle)
    assert start >= 0, f"missing function {name}"
    brace = src.find("{", start)
    assert brace >= 0
    depth = 0
    for i, ch in enumerate(src[brace:], brace):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise AssertionError(f"unclosed function {name}")


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return json.loads(proc.stdout)


def test_app_js_cache_bust_and_source_hooks():
    js = _js()
    html = APP_HTML.read_text(encoding="utf-8")
    assert 'src="app.js?v=20270101-3"' in html
    assert "function historyForApi()" in js
    assert "messages: historyForApi()" in js
    assert 'historyMsgs = loaded.map((m) => ({ role: m.role, content: typeof m.content === "string" ? m.content : parts(m.content).text }))' in js
    assert 'removeAttribute("data-task-id")' in js
    assert "applyTaskResult(el, t, { scroll: false })" in js
    assert "if (html === lastTaskListHtml) return;" in js
    assert "if (!opts || opts.scroll !== false) b.scrollIntoView({ block: \"end\" });" in js


def test_apply_task_result_clears_data_task_id_on_terminal_status():
    js = _js()
    script = f"""
const src = {json.dumps(js)};
function extract(name) {{
  const needle = "function " + name;
  const start = src.indexOf(needle);
  const brace = src.indexOf("{{", start);
  let depth = 0;
  for (let i = brace; i < src.length; i++) {{
    if (src[i] === "{{") depth++;
    else if (src[i] === "}}") {{
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }}
  }}
  throw new Error("unclosed " + name);
}}
function taskFailed(status) {{ return status === "failed" || status === "error"; }}
function esc(s) {{ return String(s || ""); }}
function progressLabel() {{ return "рисую фото…"; }}
const TYP = "TYP";
const shown = [];
function showImage(b, d, opts) {{ shown.push({{ id: b.id, opts: opts || null, b64: d.image_b64 }}); }}
function showSlides() {{}}
function showSearch() {{}}
eval(extract("applyTaskResult"));
function bubble() {{
  const attrs = {{ "data-task-id": "task-1" }};
  return {{
    id: "b1",
    innerHTML: "",
    textContent: "",
    getAttribute(n) {{ return attrs[n] || null; }},
    removeAttribute(n) {{ delete attrs[n]; }},
    attrs,
  }};
}}
const doneEl = bubble();
applyTaskResult(doneEl, {{ status: "done", result: {{ image_b64: "abc" }} }}, {{ scroll: false }});
const failEl = bubble();
applyTaskResult(failEl, {{ status: "failed", error: "boom" }});
const runEl = bubble();
applyTaskResult(runEl, {{ status: "running", kind: "image" }});
process.stdout.write(JSON.stringify({{
  doneCleared: !doneEl.getAttribute("data-task-id"),
  failCleared: !failEl.getAttribute("data-task-id"),
  runningKept: runEl.getAttribute("data-task-id") === "task-1",
  scrollOpt: shown[0] && shown[0].opts,
}}));
"""
    out = _run_node(script)
    assert out["doneCleared"] is True
    assert out["failCleared"] is True
    assert out["runningKept"] is True
    assert out["scrollOpt"] == {"scroll": False}


def test_render_tasks_skips_identical_dom_rewrites():
    js = _js()
    script = f"""
const src = {json.dumps(js)};
function extract(name) {{
  const needle = "function " + name;
  const start = src.indexOf(needle);
  const brace = src.indexOf("{{", start);
  let depth = 0;
  for (let i = brace; i < src.length; i++) {{
    if (src[i] === "{{") depth++;
    else if (src[i] === "}}") {{
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }}
  }}
  throw new Error("unclosed " + name);
}}
function esc(s) {{
  return String(s || "").replace(/[&<>"']/g, (c) => ({{
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }}[c]));
}}
function fmtTime() {{ return "12:00"; }}
let writes = 0;
const els = {{
  taskCount: {{ textContent: "" }},
  taskBar: {{ style: {{ width: "" }} }},
  taskList: {{ set innerHTML(v) {{ writes += 1; this._html = v; }}, get innerHTML() {{ return this._html || ""; }} }},
}};
function $(id) {{ return els[id]; }}
let tasks = [{{ id: "t1", kind: "image", status: "done", payload: {{ prompt: "кот" }}, finished_at: 1 }}];
let taskTab = "done";
let lastTaskListHtml = "";
eval(extract("taskBucket"));
eval(extract("renderTasks"));
renderTasks();
renderTasks();
const afterSame = writes;
tasks = [{{ id: "t1", kind: "image", status: "done", payload: {{ prompt: "пёс" }}, finished_at: 1 }}];
renderTasks();
process.stdout.write(JSON.stringify({{ afterSame, afterChange: writes }}));
"""
    out = _run_node(script)
    assert out["afterSame"] == 1
    assert out["afterChange"] == 2


def test_history_for_api_strips_old_base64_images():
    js = _js()
    script = f"""
const src = {json.dumps(js)};
function extract(name) {{
  const needle = "function " + name;
  const start = src.indexOf(needle);
  const brace = src.indexOf("{{", start);
  let depth = 0;
  for (let i = brace; i < src.length; i++) {{
    if (src[i] === "{{") depth++;
    else if (src[i] === "}}") {{
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }}
  }}
  throw new Error("unclosed " + name);
}}
let historyMsgs = [
  {{ role: "user", content: [
    {{ type: "text", text: "что на фото" }},
    {{ type: "image_url", image_url: {{ url: "data:image/jpeg;base64,OLDIMAGE" }} }},
  ], extra: {{ image_b64: "SHOULD_NOT_LEAK" }} }},
  {{ role: "assistant", content: "кот" }},
  {{ role: "user", content: [
    {{ type: "text", text: "а тут?" }},
    {{ type: "image_url", image_url: {{ url: "data:image/jpeg;base64,LATESTIMAGE" }} }},
  ] }},
];
eval(extract("historyForApi"));
const latestKept = historyForApi();
historyMsgs.push({{ role: "assistant", content: "собака" }});
historyMsgs.push({{ role: "user", content: "спасибо" }});
const afterText = historyForApi();
process.stdout.write(JSON.stringify({{ latestKept, afterText }}));
"""
    out = _run_node(script)
    latest = out["latestKept"]
    assert latest[0]["content"][1]["type"] == "text"
    assert latest[0]["content"][1]["text"] == "[изображение]"
    assert "extra" not in latest[0]
    assert latest[2]["content"][1]["image_url"]["url"].endswith("LATESTIMAGE")
    after = out["afterText"]
    blob = json.dumps(after, ensure_ascii=False)
    assert "OLDIMAGE" not in blob
    assert "LATESTIMAGE" not in blob
    assert "SHOULD_NOT_LEAK" not in blob
    assert after[0]["content"][1]["text"] == "[изображение]"
    assert after[2]["content"][1]["text"] == "[изображение]"
    assert after[-1] == {"role": "user", "content": "спасибо"}
