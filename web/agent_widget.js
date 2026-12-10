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
    widget.style.cssText = "position:fixed;bottom:70px;right:20px;width:420px;max-height:70vh;background:#1a1a1a;border:1px solid #333;border-radius:12px;z-index:9998;display:none;flex-direction:column;overflow:hidden;box-shadow:0 8px 32px rgba(0,0,0,.5);";
    widget.innerHTML = `
      <div style="padding:10px 14px;background:#222;display:flex;justify-content:space-between;align-items:center;">
        <strong>🖥️ Экран ИИ</strong>
        <button id="ayvia-agent-close" style="background:none;border:none;color:#fff;font-size:18px;cursor:pointer;">×</button>
      </div>
      <img id="ayvia-agent-img" style="width:100%;max-height:280px;object-fit:contain;background:#000;" />
      <div id="ayvia-agent-status" style="padding:8px 14px;font-size:13px;color:#aaa;">Ожидание...</div>
      <div id="ayvia-agent-summary" style="padding:8px 14px;font-size:13px;max-height:150px;overflow:auto;border-top:1px solid #333;"></div>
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
  }

  function startPolling(){
    stopPolling();
    polling = setInterval(async () => {
      try{
        const r = await fetch(API + "/agent/screen");
        const d = await r.json();
        if(d.ok && d.image_b64){
          document.getElementById("ayvia-agent-img").src = "data:" + d.mime + ";base64," + d.image_b64;
          document.getElementById("ayvia-agent-status").textContent = "Обновлено: " + new Date(d.ts*1000).toLocaleTimeString();
        }
      }catch(e){}
    }, 800);
  }

  function stopPolling(){
    if(polling){ clearInterval(polling); polling = null; }
  }

  window.ayviaAgentBrowse = async function(cmd){
    createWidget();
    widget.style.display = "flex";
    startPolling();
    document.getElementById("ayvia-agent-status").textContent = "Выполняю: " + cmd;
    try{
      const r = await fetch(API + "/agent/browse", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({url: cmd, goal: cmd})
      });
      const d = await r.json();
      if(d.summary){
        document.getElementById("ayvia-agent-summary").textContent = d.summary;
      }
      document.getElementById("ayvia-agent-status").textContent = d.ok ? "Готово" : (d.error || "Ошибка");
    }catch(e){
      document.getElementById("ayvia-agent-status").textContent = "Ошибка связи";
    }
  };

  if(document.readyState === "loading"){
    document.addEventListener("DOMContentLoaded", createWidget);
  } else {
    createWidget();
  }
})();
