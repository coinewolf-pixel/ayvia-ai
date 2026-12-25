/* Ayvia — виджет «Экран ИИ»: автономный агент + ручное управление браузером.
   Автономно: /agent/auto-run · /agent/auto-stop · /agent/auto-status
   Вручную: /manual/open · /manual/click · /manual/type · /manual/back
   Живой экран: /agent/screen (только свой user_id, нужен токен). */
(function () {
  const VIEW_W = 1366, VIEW_H = 820;
  let poll = null;
  let sizeIdx = 1; // 0 — маленький, 1 — обычный, 2 — большой
  const el = (id) => document.getElementById(id);

  // resize:both — можно тянуть угол и задавать любой размер «как хотим»
  const BASE = "position:fixed;background:#141720;border:1px solid #2d3344;border-radius:14px;" +
    "z-index:99999;box-shadow:0 12px 32px rgba(0,0,0,.65);overflow:auto;resize:both;" +
    "font-family:system-ui,sans-serif;color:#e5e7eb;display:flex;flex-direction:column;";
  const SIZES = [
    BASE + "bottom:70px;right:20px;width:360px;height:60vh;min-width:300px;min-height:240px;max-width:94vw;", // маленький
    BASE + "bottom:70px;right:20px;width:470px;height:84vh;min-width:320px;min-height:280px;max-width:94vw;", // обычный
    BASE + "top:3vh;left:3vw;width:94vw;height:92vh;min-width:320px;min-height:280px;",                        // большой
  ];
  const NORMAL = SIZES[1];

  function build() {
    if (el("ayvia-screen-btn")) return;

    const btn = document.createElement("button");
    btn.id = "ayvia-screen-btn";
    btn.textContent = "🖥️ Экран ИИ";
    btn.style.cssText =
      "position:fixed;bottom:20px;right:20px;z-index:99999;padding:10px 14px;background:#f5c84b;color:#111;border:none;border-radius:10px;cursor:pointer;font-family:system-ui,sans-serif;font-weight:700;box-shadow:0 4px 14px rgba(0,0,0,.4);";
    document.body.appendChild(btn);

    const panel = document.createElement("div");
    panel.id = "ayvia-screen-panel";
    panel.style.cssText = NORMAL;
    panel.style.display = "none";
    panel.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;background:#1b1f2b;border-bottom:1px solid #2d3344;position:sticky;top:0;">
        <span style="font-size:13px;font-weight:700;color:#f5c84b;white-space:nowrap;">🖥️ Экран ИИ</span>
        <span id="ayvia-a-status" style="font-size:11px;color:#9ca3af;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Ожидание</span>
        <button id="ayvia-a-big" title="Размер: маленький / обычный / большой" style="background:#2d3344;color:#e5e7eb;border:none;border-radius:7px;padding:4px 9px;font-size:13px;cursor:pointer;">⛶</button>
        <button id="ayvia-a-hide" title="Свернуть" style="background:#2d3344;color:#e5e7eb;border:none;border-radius:7px;padding:4px 9px;font-size:13px;cursor:pointer;">—</button>
      </div>

      <div style="padding:8px 10px;display:flex;gap:6px;background:#161923;border-bottom:1px solid #252a38;">
        <input id="ayvia-a-goal" type="text" placeholder="Задача агенту: «зайди на list.am и найди квартиру в аренду»" style="flex:1;background:#0f1118;border:1px solid #2d3344;border-radius:8px;padding:7px 10px;color:#fff;font-size:12px;outline:none;" />
        <button id="ayvia-a-run" style="background:#f5c84b;color:#111;border:none;border-radius:8px;padding:7px 12px;font-size:12px;font-weight:700;cursor:pointer;">Запустить</button>
        <button id="ayvia-a-stop" style="background:#c0453f;color:#fff;border:none;border-radius:8px;padding:7px 10px;font-size:12px;font-weight:700;cursor:pointer;">Стоп</button>
      </div>

      <div style="padding:8px 10px;display:flex;gap:6px;background:#12151d;border-bottom:1px solid #252a38;">
        <button id="ayvia-m-back" title="Назад" style="background:#2d3344;color:#e5e7eb;border:none;border-radius:8px;padding:7px 10px;font-size:12px;cursor:pointer;">◀</button>
        <input id="ayvia-m-url" type="text" placeholder="Открыть сайт вручную: list.am" style="flex:1;background:#0f1118;border:1px solid #2d3344;border-radius:8px;padding:7px 10px;color:#fff;font-size:12px;outline:none;" />
        <button id="ayvia-m-open" style="background:#3b82f6;color:#fff;border:none;border-radius:8px;padding:7px 12px;font-size:12px;font-weight:700;cursor:pointer;">Открыть</button>
      </div>

      <div style="padding:8px;text-align:center;background:#0b0d13;flex:1;display:flex;align-items:center;justify-content:center;min-height:200px;">
        <img id="ayvia-a-img" src="" alt="Экран агента" title="Кликай прямо по экрану, чтобы нажать на странице" style="max-width:100%;max-height:72vh;border-radius:8px;display:none;cursor:crosshair;" />
        <div id="ayvia-a-empty" style="font-size:12px;color:#6b7280;padding:0 10px;">Задай задачу агенту (сверху) или открой сайт вручную (поле выше) — по живому экрану можно кликать мышкой, как по настоящему браузеру.</div>
      </div>

      <div style="padding:8px 10px;display:flex;gap:6px;background:#12151d;border-top:1px solid #252a38;">
        <input id="ayvia-m-text" type="text" placeholder="Напечатать на странице (логин, пароль, запрос)…" style="flex:1;background:#0f1118;border:1px solid #2d3344;border-radius:8px;padding:7px 10px;color:#fff;font-size:12px;outline:none;" />
        <button id="ayvia-m-type" style="background:#3b82f6;color:#fff;border:none;border-radius:8px;padding:7px 12px;font-size:12px;font-weight:700;cursor:pointer;">Ввод ⏎</button>
      </div>

      <div id="ayvia-a-logs" style="padding:8px 12px;font-size:11px;color:#cbd5e1;max-height:140px;overflow-y:auto;background:#141720;border-top:1px solid #252a38;"></div>
      <div id="ayvia-a-final" style="padding:8px 12px;font-size:12px;color:#34d399;background:#121820;border-top:1px solid #252a38;display:none;"></div>
      <div style="padding:0 12px 10px;background:#121820;">
        <button id="ayvia-a-more" style="display:none;width:100%;background:#f5c84b;color:#111;border:none;border-radius:8px;padding:8px;font-size:12px;font-weight:700;cursor:pointer;">▶ Продолжить</button>
      </div>
    `;
    document.body.appendChild(panel);

    btn.onclick = () => {
      const open = panel.style.display === "none";
      panel.style.display = open ? "flex" : "none";
      if (open) startPoll();
    };
    el("ayvia-a-hide").onclick = () => { panel.style.display = "none"; };
    el("ayvia-a-big").onclick = () => {
      sizeIdx = (sizeIdx + 1) % SIZES.length;
      panel.style.cssText = SIZES[sizeIdx];
    };
    el("ayvia-a-run").onclick = () => runAgent(false);
    el("ayvia-a-stop").onclick = stopAgent;
    el("ayvia-a-more").onclick = () => runAgent(true);
    el("ayvia-a-goal").addEventListener("keydown", (e) => { if (e.key === "Enter") runAgent(); });

    el("ayvia-m-open").onclick = manualOpen;
    el("ayvia-m-url").addEventListener("keydown", (e) => { if (e.key === "Enter") manualOpen(); });
    el("ayvia-m-back").onclick = () => post("/manual/back");
    el("ayvia-m-type").onclick = manualType;
    el("ayvia-m-text").addEventListener("keydown", (e) => { if (e.key === "Enter") manualType(); });

    el("ayvia-a-img").addEventListener("click", onScreenClick);
  }

  function setStatus(t, c) {
    const s = el("ayvia-a-status");
    if (!s) return;
    t = t || "";
    s.title = t;
    s.textContent = t.length > 80 ? t.slice(0, 80) + "…" : t;
    s.style.color = c || "#9ca3af";
  }

  function resetScreen() {
    if (poll) { clearInterval(poll); poll = null; }
    const panel = el("ayvia-screen-panel");
    if (panel) panel.style.display = "none";
    const img = el("ayvia-a-img");
    if (img) { img.removeAttribute("src"); img.style.display = "none"; }
    const empty = el("ayvia-a-empty");
    if (empty) empty.style.display = "";
    const logs = el("ayvia-a-logs");
    if (logs) logs.innerHTML = "";
    const fin = el("ayvia-a-final");
    if (fin) { fin.textContent = ""; fin.style.display = "none"; }
    const more = el("ayvia-a-more");
    if (more) more.style.display = "none";
    ["ayvia-a-goal", "ayvia-m-url", "ayvia-m-text"].forEach((id) => {
      const node = el(id);
      if (node) node.value = "";
    });
    setStatus("Ожидание", "#9ca3af");
  }

  window.ayviaResetScreen = resetScreen;

  window.ayviaOpenScreenAgent = function (goal) {
    build();
    const panel = el("ayvia-screen-panel");
    if (panel) panel.style.display = "flex";
    if (goal && el("ayvia-a-goal")) el("ayvia-a-goal").value = String(goal);
    startPoll();
  };

  function escapeHtml(s) {
    return (s || "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  }

  function authHeaders(json) {
    const h = {};
    if (json) h["Content-Type"] = "application/json";
    const t = sessionStorage.getItem("ayvia_token") || "";
    if (t) h.Authorization = "Bearer " + t;
    return h;
  }

  async function post(url, body) {
    try {
      const r = await fetch(url, {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify(body || {}),
      });
      if (r.status === 401) {
        setStatus("Нужна авторизация", "#f87171");
        return null;
      }
      const d = await r.json();
      if (d && d.ok === false && d.error) setStatus(d.error, "#f87171");
      await refreshScreen();
      return d;
    } catch (e) {
      setStatus("Ошибка сети", "#f87171");
      return null;
    }
  }

  async function runAgent(cont) {
    const goal = el("ayvia-a-goal").value.trim();
    if (!goal) return;
    el("ayvia-a-final").style.display = "none";
    el("ayvia-a-more").style.display = "none";
    if (!cont) el("ayvia-a-logs").innerHTML = "<div>⏳ Запускаю агента…</div>";
    setStatus(cont ? "Продолжаю…" : "Запуск…", "#f5c84b");
    const d = await post("/agent/auto-run", { goal, continue_run: !!cont });
    if (d && d.ok) startPoll();
  }

  function stopAgent() {
    post("/agent/auto-stop");
    setStatus("Останавливаю…", "#f5c84b");
  }

  function manualOpen() {
    const url = el("ayvia-m-url").value.trim();
    if (!url) return;
    setStatus("Открываю " + url + "…", "#3b82f6");
    el("ayvia-a-empty").style.display = "none";
    post("/manual/open", { url });
  }

  function manualType() {
    const text = el("ayvia-m-text").value;
    if (!text) return;
    post("/manual/type", { text, enter: true });
    el("ayvia-m-text").value = "";
  }

  function onScreenClick(e) {
    const img = el("ayvia-a-img");
    const rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = ((e.clientX - rect.left) / rect.width) * VIEW_W;
    const y = ((e.clientY - rect.top) / rect.height) * VIEW_H;
    post("/manual/click", { x, y });
  }

  async function refreshScreen() {
    try {
      const r = await fetch("/agent/screen", { headers: authHeaders(false) });
      const d = await r.json();
      const img = el("ayvia-a-img");
      if (d.ok && d.image_b64) {
        img.src = "data:" + (d.mime || "image/jpeg") + ";base64," + d.image_b64;
        img.style.display = "block";
        el("ayvia-a-empty").style.display = "none";
      } else if (img) {
        img.removeAttribute("src");
        img.style.display = "none";
        el("ayvia-a-empty").style.display = "";
      }
    } catch (e) {}
  }

  function startPoll() {
    if (poll) return;
    poll = setInterval(tick, 1200);
    tick();
  }

  async function tick() {
    const panel = el("ayvia-screen-panel");
    if (!panel || panel.style.display === "none") {
      if (poll) { clearInterval(poll); poll = null; }
      return;
    }
    await refreshScreen();
    try {
      const r = await fetch("/agent/auto-status", { headers: authHeaders(false) });
      const d = await r.json();
      if (d.running) {
        const logs = el("ayvia-a-logs");
        logs.innerHTML = (d.logs || []).map((x) => "<div>• " + escapeHtml(x) + "</div>").join("");
        logs.scrollTop = logs.scrollHeight;
        setStatus("Агент: шаг " + d.step + " / " + d.max_steps, "#f5c84b");
      } else if (d.final_answer) {
        const f = el("ayvia-a-final");
        if (f.style.display === "none") {
          f.textContent = (d.needs_more ? "⏸ " : "✅ ") + d.final_answer;
          f.style.color = d.needs_more ? "#f5c84b" : "#34d399";
          f.style.display = "block";
          const logs = el("ayvia-a-logs");
          logs.innerHTML = (d.logs || []).map((x) => "<div>• " + escapeHtml(x) + "</div>").join("");
          setStatus(d.needs_more ? "Нужно продолжить" : "Агент закончил", d.needs_more ? "#f5c84b" : "#34d399");
          el("ayvia-a-more").style.display = d.needs_more ? "block" : "none";
        }
      }
    } catch (e) {}
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
