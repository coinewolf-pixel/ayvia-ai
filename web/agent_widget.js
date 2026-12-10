(function(){
  const API = location.origin.includes("8187") ? "" : "http://192.168.50.83:8187";
  let polling = null;
  let widget = null;

  function createWidget(){
    if(document.getElementById("ayvia-agent-widget")) return;
    const btn = document.createElement("button");
    btn.id = "ayvia-agent-btn";
    btn.textContent = "🖥️ Экран ИИ";
    btn.style.cssText = "position:fixed;bottom:20px;right:20px;z-index:9999;padding:10px 14px;background:#f5c84b;color:#111;border:none;border-radius:8px;cursor:pointer;font-weight:600;";
    document.body.appendChild(btn);

    widget = document.createElement("div");
    widget.id = "ayvia-agent-widget";
    widget.style.cssText = "position:fixed;bottom:70px;right:20px;width:440px;max-height:75vh;background:#1a1a1a;border:1px solid #333;border-radius:12px;z-index:9998;display:none;flex-direction:column;overflow:hidden;box-shadow:0 8px 32px rgba(0,0,0,.5);";
    widget.innerHTML = `
      <div style="padding:10px 14px;background:#222;display:flex;justify-content:space-between;align-items:center;">
        <strong>🖥️ Экран ИИ</strong>
        <button id="ayvia-agent-close" style="background:none;border:none;color:#fff;font-size:18px;cursor:pointer;">×</button>
      </div>
      <div style="padding:10px;">
        <input id="ayvia-agent-goal" placeholder="Задача: например «Зайди на YouTube и найди обзоры RTX 5090»" style="width:100%;padding:8px;background:#111;color:#fff;border:1px solid #444;border-radius:6px;" />
        <div style="margin-top:8px;display:flex;gap:8px;">
          <button id="ayvia-agent-run" style="flex:1;padding:8px;background:#f5c84b;color:#111;border:none;border-radius:6px;cursor:pointer;">Запустить агента</button>
          <button id="ayvia-agent-stop" style="padding:8px 12px;background:#c44;color:#fff;border:none;border-radius:6px;cursor:pointer;">Стоп</button>
        </div>
      </div>
      <img id="ayvia-agent-img" style="width:100%;max-height:260px;object-fit:contain;background:#000;" />
      <div id="ayvia-agent-status" style="padding:8px 14px;font-size:13px;color:#aaa;">Ожидание...</div>
      <div id="ayvia-agent-logs" style="padding:8px 14px;font-size:12px;max-height:120px;overflow:auto;border-top:1px solid #333;color:#ccc;"></div>
      <div id="ayvia-agent-summary" style="padding:8px 14px;font-size:13px;max-height:140px;overflow:auto;border-top:1px solid #333;"></div>
    `;
    document.body.appendChild(widget);

    btn.onclick = () => {
      widget.style.display = widget.style.display === "none" ? "flex" : "none";
      if(widget.style.display === "flex") startPolling();
    };
    document.getElementById("ayvia-agent-close").onclick = () => {
      widget.style.display = "none";
      stopPolling();
    };
    document.getElementById("ayvia-agent-run").onclick = runAgent;
    document.getElementById("ayvia-agent-stop").onclick = stopAgent;
  }

  function startPolling(){
    stopPolling();
    polling = setInterval(async () => {
      try{
        const [scr, st] = await Promise.all([
          fetch(API + "/agent/screen").then(r=>r.json()),
          fetch(API + "/agent/auto-status").then(r=>r.json())
        ]);
        if(scr.ok && scr.image_b64){
          document.getElementById("ayvia-agent-img").src = "data:" + scr.mime + ";base64," + scr.image_b64;
        }
        document.getElementById("ayvia-agent-status").textContent =
          st.running ? `Шаг ${st.step}/${st.max_steps}` : (ст.final_answer ? "Готово" : "Ожидание");
        document.getElementById("ayvia-agent-logs").innerHTML = (st.logs || []).map(l=>"<div>"+l+"</div>").join("");
        if(st.final_answer){
          document.getElementById("ayvia-agent-summary").textContent = st.final_answer;
        }
      }catch(e){}
    }, 1000);
  }

  function stopPolling(){
    if(polling){ clearInterval(polling); polling = null; }
  }

  async function runAgent(){
    const goal = document.getElementById("ayvia-agent-goal").value.trim();
    if(!goal) return;
    startPolling();
    document.getElementById("ayvia-agent-status").textContent = "Запуск...";
    try{
      await fetch(API + "/agent/auto-run", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({goal, max_steps: 10})
      });
    }catch(e){
      document.getElementById("ayvia-agent-status").textContent = "Ошибка запуска";
    }
  }

  async function stopAgent(){
    try{ await fetch(API + "/agent/auto-stop", {method:"POST"}); }catch(e){}
    document.getElementById("ayvia-agent-status").textContent = "Остановка...";
  }

  window.ayviaAgentBrowse = async function(cmd){
    createWidget();
    widget.style.display = "flex";
    document.getElementById("ayvia-agent-goal").value = cmd;
    runAgent();
  };

  if(document.readyState === "loading"){
    document.addEventListener("DOMContentLoaded", createWidget);
  } else {
    createWidget();
  }
})();
