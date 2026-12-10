/* Ayvia — виджет «Экран ИИ»: автономный веб-агент с живым экраном браузера.
   Опрашивает /agent/screen и /agent/auto-status, управляет /agent/auto-run и /agent/auto-stop. */
(function () {
  let poll = null;
  const el = (id) => document.getElementById(id);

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
    panel.style.cssText =
      "position:fixed;bottom:70px;right:20px;width:460px;max-width:94vw;max-height:84vh;background:#141720;border:1px solid #2d3344;border-radius:14px;z-index:99999;box-shadow:0 12px 32px rgba(0,0,0,.65);overflow:hidden;font-family:system-ui,sans-serif;color:#e5e7eb;flex-direction:column;";
    panel.style.display = "none";
    panel.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding:10px 14px;background:#1b1f2b;border-bottom:1px solid #2d3344;">
        <span style="font-size:13px;font-weight:700;color:#f5c84b;white-space:nowrap;">🖥️ Экран ИИ</span>
        <span id="ayvia-a-status" style="font-size:11px;color:#9ca3af;max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Ожидание</span>
      </div>
      <div style="padding:10px;display:flex;gap:6px;background:#161923;border-bottom:1px solid #252a38;">
        <input id="ayvia-a-goal" type="text" placeholder="Задача: напр. «Зайди на YouTube, найди обзоры RTX 5090 и выпиши цены»" style="flex:1;background:#0f1118;border:1px solid #2d3344;border-radius:8px;padding:7px 10px;color:#fff;font-size:12px;outline:none;" />
        <button id="ayvia-a-run" style="background:#f5c84b;color:#111;border:none;border-radius:8px;padding:7px 12px;font-size:12px;font-weight:700;cursor:pointer;">Запустить</button>
        <button id="ayvia-a-stop" style="background:#c0453f;color:#fff;border:none;border-radius:8px;padding:7px 10px;font-size:12px;font-weight:700;cursor:pointer;">Стоп</button>
      </div>
      <div style="padding:8px;text-align:center;background:#0b0d13;min-height:200px;display:flex;align-items:center;justify-content:center;">
        <img id="ayvia-a-img" src="" alt="Экран агента" style="max-width:100%;max-height:300px;border-radius:8px;display:none;" />
        <div id="ayvia-a-empty" style="font-size:12px;color:#6b7280;padding:0 10px;">Впишите задачу и нажмите «Запустить» — агент сам пройдёт шаги в браузере, а здесь будет видно его экран и мысли.</div>
      </div>
      <div id="ayvia-a-logs" style="padding:8px 12px;font-size:11px;color:#cbd5e1;max-height:150px;overflow-y:auto;background:#141720;border-top:1px solid #252a38;"></div>
      <div id="ayvia-a-final" style="padding:8px 12px;font-size:12px;color:#34d399;background:#121820;border-top:1px solid #252a38;display:none;"></div>
    `;
    document.body.appendChild(panel);

    btn.onclick = () => {
      const open = panel.style.display === "none";
      panel.style.display = open ? "flex" : "none";
      if (open) startPoll();
    };
    el("ayvia-a-run").onclick = run;
    el("ayvia-a-stop").onclick = stop;
    el("ayvia-a-goal").addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
  }

  function setStatus(t, c) {
    const s = el("ayvia-a-status");
    if (!s) return;
    t = t || "";
    s.title = t;
    s.textContent = t.length > 70 ? t.slice(0, 70) + "…" : t;
    s.style.color = c || "#9ca3af";
  }

  function escapeHtml(s) {
    return (s || "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  }

  async function run() {
    const goal = el("ayvia-a-goal").value.trim();
    if (!goal) return;
    el("ayvia-a-final").style.display = "none";
    el("ayvia-a-logs").innerHTML = "<div>⏳ Запускаю агента…</div>";
    setStatus("Запуск…", "#f5c84b");
    try {
      const r = await fetch("/agent/auto-run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal }),
      });
      const d = await r.json();
      if (!d.ok) { setStatus(d.error || "Не удалось запустить", "#f87171"); return; }
      startPoll();
    } catch (e) {
      setStatus("Ошибка сети", "#f87171");
    }
  }

  async function stop() {
    try {
      await fetch("/agent/auto-stop", { method: "POST" });
      setStatus("Останавливаю…", "#f5c84b");
    } catch (e) {}
  }

  function startPoll() {
    if (poll) return;
    poll = setInterval(tick, 1000);
    tick();
  }

  async function tick() {
    // живой экран браузера агента
    try {
      const rs = await fetch("/agent/screen");
      const ds = await rs.json();
      if (ds.ok && ds.image_b64) {
        const img = el("ayvia-a-img");
        img.src = "data:" + (ds.mime || "image/jpeg") + ";base64," + ds.image_b64;
        img.style.display = "block";
        el("ayvia-a-empty").style.display = "none";
      }
    } catch (e) {}

    // мысли агента, шаги и финальный ответ
    try {
      const r = await fetch("/agent/auto-status");
      const d = await r.json();
      const logs = el("ayvia-a-logs");
      logs.innerHTML = (d.logs || []).map((x) => "<div>• " + escapeHtml(x) + "</div>").join("");
      logs.scrollTop = logs.scrollHeight;
      if (d.running) {
        setStatus("Шаг " + d.step + " / " + d.max_steps, "#f5c84b");
      } else {
        if (d.final_answer) {
          setStatus("Готово", "#34d399");
          const f = el("ayvia-a-final");
          f.textContent = "✅ " + d.final_answer;
          f.style.display = "block";
        } else {
          setStatus("Ожидание", "#9ca3af");
        }
        if (poll) { clearInterval(poll); poll = null; }
      }
    } catch (e) {}
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
