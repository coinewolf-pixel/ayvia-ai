from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_JS = ROOT / "web" / "app.js"
APP_HTML = ROOT / "web" / "app.html"
APP_CSS = ROOT / "web" / "app.css"


def _js() -> str:
    return APP_JS.read_text(encoding="utf-8")


def _html() -> str:
    return APP_HTML.read_text(encoding="utf-8")


def _css() -> str:
    return APP_CSS.read_text(encoding="utf-8")


def test_task_viewer_markup_and_cache_bust():
    html = _html()
    js = _js()
    css = _css()

    assert 'id="taskViewer"' in html
    assert 'data-testid="task-viewer"' in html
    assert 'id="taskViewerClose"' in html
    assert 'id="taskViewerDownload"' in html
    assert 'id="taskViewerEdit"' in html
    assert 'id="taskViewerOpenChat"' in html
    assert "Открыть чат задачи" in html
    assert 'src="app.js?v=20261226-1"' in html
    assert 'href="app.css?v=20261226-1"' in html

    assert "function showTask(taskId)" in js
    assert "openTaskViewerShell(" in js
    assert "fillTaskViewer(" in js
    assert "closeTaskViewer(" in js
    assert 'if (box) box.innerHTML = "";' in js
    assert "box.appendChild(photoCard(" not in js
    assert 'e.key === "Escape"' in js
    assert "e.target === $(\"taskViewer\")" in js
    assert "downloadImageSrc(taskViewerSrc)" in js
    assert "startPhotoEdit(src)" in js
    assert "openChat(sid)" in js

    assert "max-height:75vh" in css
    assert "object-fit:contain" in css
    assert ".overlay.task-viewer" in css
    assert ".task-viewer-body img" in css


def test_fill_task_viewer_renders_image_without_sidebar_detail():
    js = _js()
    script = f"""
const src = {json.dumps(js)};
function extract(name) {{
  const needle = "function " + name;
  const start = src.indexOf(needle);
  if (start < 0) throw new Error("missing " + name);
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
function makeEl(id) {{
  return {{
    id,
    textContent: "",
    innerHTML: "",
    classList: {{
      _s: new Set(),
      add(c) {{ this._s.add(c); }},
      remove(c) {{ this._s.delete(c); }},
      toggle(c, on) {{ if (on) this._s.add(c); else this._s.delete(c); }},
      contains(c) {{ return this._s.has(c); }},
    }},
    children: [],
    appendChild(el) {{ this.children.push(el); this.innerHTML += el.outerHTML || el.textContent || ""; return el; }},
    setAttribute() {{}},
  }};
}}
const els = {{
  taskViewer: makeEl("taskViewer"),
  taskViewerTitle: makeEl("taskViewerTitle"),
  taskViewerMeta: makeEl("taskViewerMeta"),
  taskViewerPrompt: makeEl("taskViewerPrompt"),
  taskViewerBody: makeEl("taskViewerBody"),
  taskViewerDownload: makeEl("taskViewerDownload"),
  taskViewerEdit: makeEl("taskViewerEdit"),
  taskViewerOpenChat: makeEl("taskViewerOpenChat"),
  taskDetail: makeEl("taskDetail"),
}};
els.taskDetail.innerHTML = "old preview";
function $(id) {{ return els[id]; }}
function taskPrompt(t) {{
  const p = (t && t.payload) || {{}};
  return p.prompt || p.query || p.topic || p.instruction || "";
}}
let taskViewerSrc = "";
let taskViewerSessionId = "";
global.document = {{
  createElement(tag) {{
    return {{
      tag,
      className: "",
      src: "",
      alt: "",
      textContent: "",
      outerHTML: "",
    }};
  }},
}};
eval(extract("setTaskViewerOpen"));
eval(extract("openTaskViewerShell"));
eval(extract("fillTaskViewer"));
els.taskDetail.innerHTML = "";
openTaskViewerShell("Загрузка…", "");
fillTaskViewer({{
  kind: "image",
  status: "done",
  session_id: "chat-1",
  payload: {{ prompt: "студийный портрет" }},
  result: {{ image_b64: "abc123", mime: "image/png" }},
}});
const img = els.taskViewerBody.children[0];
console.log(JSON.stringify({{
  open: els.taskViewer.classList.contains("on"),
  title: els.taskViewerTitle.textContent,
  meta: els.taskViewerMeta.textContent,
  prompt: els.taskViewerPrompt.textContent,
  imgSrc: img && img.src,
  downloadHidden: els.taskViewerDownload.classList.contains("hidden"),
  editHidden: els.taskViewerEdit.classList.contains("hidden"),
  chatHidden: els.taskViewerOpenChat.classList.contains("hidden"),
  detail: els.taskDetail.innerHTML,
  src: taskViewerSrc,
  sid: taskViewerSessionId,
}}));
"""
    proc = subprocess.run(["node", "-e", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    data = json.loads(proc.stdout)
    assert data["open"] is True
    assert data["title"] == "image"
    assert data["meta"] == "image · готово"
    assert data["prompt"] == "студийный портрет"
    assert data["imgSrc"] == "data:image/png;base64,abc123"
    assert data["downloadHidden"] is False
    assert data["editHidden"] is False
    assert data["chatHidden"] is False
    assert data["detail"] == ""
    assert data["src"] == "data:image/png;base64,abc123"
    assert data["sid"] == "chat-1"


def test_fill_task_viewer_renders_text_result():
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
function makeEl(id) {{
  return {{
    id,
    textContent: "",
    innerHTML: "",
    classList: {{
      _s: new Set(),
      add(c) {{ this._s.add(c); }},
      remove(c) {{ this._s.delete(c); }},
      toggle(c, on) {{ if (on) this._s.add(c); else this._s.delete(c); }},
      contains(c) {{ return this._s.has(c); }},
    }},
    children: [],
    appendChild(el) {{ this.children.push(el); return el; }},
    setAttribute() {{}},
  }};
}}
const els = {{
  taskViewer: makeEl("taskViewer"),
  taskViewerTitle: makeEl("taskViewerTitle"),
  taskViewerMeta: makeEl("taskViewerMeta"),
  taskViewerPrompt: makeEl("taskViewerPrompt"),
  taskViewerBody: makeEl("taskViewerBody"),
  taskViewerDownload: makeEl("taskViewerDownload"),
  taskViewerEdit: makeEl("taskViewerEdit"),
  taskViewerOpenChat: makeEl("taskViewerOpenChat"),
}};
function $(id) {{ return els[id]; }}
function taskPrompt(t) {{
  const p = (t && t.payload) || {{}};
  return p.prompt || p.query || p.topic || p.instruction || "";
}}
let taskViewerSrc = "";
let taskViewerSessionId = "";
global.document = {{
  createElement(tag) {{
    return {{ tag, className: "", textContent: "" }};
  }},
}};
eval(extract("setTaskViewerOpen"));
eval(extract("fillTaskViewer"));
fillTaskViewer({{
  kind: "search",
  status: "done",
  session_id: "chat-2",
  payload: {{ query: "свежие новости" }},
  result: {{ answer: "Короткий текстовый результат" }},
}});
const body = els.taskViewerBody.children[0];
console.log(JSON.stringify({{
  text: body && body.textContent,
  className: body && body.className,
  downloadHidden: els.taskViewerDownload.classList.contains("hidden"),
  editHidden: els.taskViewerEdit.classList.contains("hidden"),
  chatHidden: els.taskViewerOpenChat.classList.contains("hidden"),
  prompt: els.taskViewerPrompt.textContent,
}}));
"""
    proc = subprocess.run(["node", "-e", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    data = json.loads(proc.stdout)
    assert data["text"] == "Короткий текстовый результат"
    assert data["className"] == "task-viewer-text"
    assert data["downloadHidden"] is True
    assert data["editHidden"] is True
    assert data["chatHidden"] is False
    assert data["prompt"] == "свежие новости"
