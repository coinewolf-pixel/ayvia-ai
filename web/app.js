(() => {
  const $ = (id) => document.getElementById(id);
  const API = (() => {
    const p = new URLSearchParams(location.search).get("api");
    if (p) {
      localStorage.setItem("ayvia_api", p.replace(/\/+$/, ""));
      history.replaceState({}, "", location.pathname);
    }
    return localStorage.getItem("ayvia_api") || "";
  })();

  let historyMsgs = [];
  let pendingImg = null;
  let spoken = false;
  let recog = null;
  let chatId = null;
  let currentBotId = null;
  let currentBot = null;
  let currentModelId = null;
  let currentModelName = "";
  let bots = [];
  let models = [];
  let chats = [];
  let tasks = [];
  let taskTab = "queue";
  let lastTaskListHtml = "";
  let editingBotId = null;
  let pendingBotAvatar = null;
  let clearBotAvatar = false;
  let editingModelId = null;
  let taskTimer = null;
  let taskViewerSrc = "";
  let taskViewerSessionId = "";
  let healthTimer = null;
  let lastPrompt = "";
  let currentChatModel = "";
  let ollamaModels = [];
  let sendAbort = null;
  let sendSeq = 0;
  let lastFailedText = "";
  let editMode = false;
  let audioEl = null;
  let currentVoice = "irina";
  let currentVoiceLabel = "Ирина (irina)";
  const blobCache = new Map();
  const TYP = '<span class="typing"><span></span><span></span><span></span></span>';

  function token() { return sessionStorage.getItem("ayvia_token") || ""; }
  function userId() { return sessionStorage.getItem("ayvia_user_id") || ""; }
  function authH(extra) {
    const h = Object.assign({ "Content-Type": "application/json" }, extra || {});
    const t = token();
    if (t) h.Authorization = "Bearer " + t;
    return h;
  }
  function chatKey() { return "ayvia_chats_" + (userId() || "anon"); }
  function esc(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }
  function visibleCaption(text) {
    return String(text || "")
      .replace(/^\[фото:[^\]]+\]\s*/i, "")
      .replace(/^\[изображение\]\s*/i, "")
      .trim();
  }
  function apiDetail(r, data, fallback) {
    if (data) {
      if (typeof data.detail === "string" && data.detail.trim()) return data.detail;
      if (Array.isArray(data.detail)) {
        return data.detail.map((x) => (x && (x.msg || x.message)) || JSON.stringify(x)).join("; ");
      }
      if (typeof data.error === "string" && data.error.trim()) return data.error;
    }
    if (r && r.status === 413) {
      return "фото слишком большое для сервера. Пришли JPEG или PNG поменьше.";
    }
    if (r && r.status === 401) return "нужна авторизация";
    if (r && r.status) return (fallback || "ошибка запроса") + " (HTTP " + r.status + ")";
    return fallback || "ошибка запроса";
  }
  function loadImageEl(src) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("не удалось прочитать фото, сохраните как JPEG или PNG"));
      im.src = src;
    });
  }
  async function compressDataUrl(src, maxSide, maxChars) {
    if (!src) return src;
    const im = await loadImageEl(src);
    let side = maxSide || 1280;
    let q = 0.86;
    const draw = (maxS) => {
      let w = im.width || 1, h = im.height || 1;
      const scale = Math.min(1, maxS / Math.max(w, h, 1));
      w = Math.max(1, Math.round(w * scale));
      h = Math.max(1, Math.round(h * scale));
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      c.getContext("2d").drawImage(im, 0, 0, w, h);
      return c;
    };
    let canvas = draw(side);
    let out = canvas.toDataURL("image/jpeg", q);
    const limit = maxChars || 680000;
    while (out.length > limit && (q > 0.52 || side > 640)) {
      if (q > 0.52) q -= 0.08;
      else {
        side = Math.max(640, Math.round(side * 0.85));
        canvas = draw(side);
      }
      out = canvas.toDataURL("image/jpeg", q);
    }
    return out;
  }
  async function compressFile(file) {
    const url = URL.createObjectURL(file);
    try { return await compressDataUrl(url); }
    finally { URL.revokeObjectURL(url); }
  }
  function toast(text) {
    const el = $("toast");
    el.textContent = text;
    el.classList.add("on");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("on"), 2600);
  }
  function showGate(on) { $("authGate").classList.toggle("on", !!on); }
  function closeDrawers() {
    $("sidebar").classList.remove("open");
    $("inspector").classList.remove("open");
    $("drawerBack").classList.remove("on");
  }
  function openSidebar() {
    $("sidebar").classList.add("open");
    $("drawerBack").classList.add("on");
  }
  function openInspector() {
    $("inspector").classList.add("open");
    $("drawerBack").classList.add("on");
  }
  async function api(path, opts) {
    const r = await fetch(API + path, opts);
    let data = null;
    const ct = r.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      try { data = await r.json(); } catch (e) { data = {}; }
    }
    return { r, data };
  }
  async function blobUrl(path) {
    if (blobCache.has(path)) return blobCache.get(path);
    const r = await fetch(API + path, { headers: { Authorization: "Bearer " + token() } });
    if (!r.ok) return null;
    const url = URL.createObjectURL(await r.blob());
    blobCache.set(path, url);
    if (blobCache.size > 48) {
      const first = blobCache.keys().next().value;
      if (first && first !== path) {
        URL.revokeObjectURL(blobCache.get(first));
        blobCache.delete(first);
      }
    }
    return url;
  }
  async function resolveMediaSrc(extra, fallbackB64, mime) {
    const mediaId = extra && extra.media_id;
    if (mediaId) {
      const url = await blobUrl("/media/" + mediaId);
      if (url) return url;
    }
    if (extra && extra.media_url) {
      const url = await blobUrl(extra.media_url);
      if (url) return url;
    }
    if (fallbackB64) return "data:" + (mime || "image/png") + ";base64," + fallbackB64;
    return null;
  }
  function clipTitle(text) {
    const t = String(text || "Чат").trim();
    if (t.length <= 42) return t;
    const cut = t.slice(0, 42);
    const sp = cut.lastIndexOf(" ");
    return (sp >= 18 ? cut.slice(0, sp) : cut).trim() + "…";
  }
  function fmtTime(ts) {
    if (!ts) return "";
    const d = new Date((Number(ts) < 1e12 ? Number(ts) * 1000 : Number(ts)));
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleString("ru-RU", { hour: "2-digit", minute: "2-digit", day: "2-digit", month: "2-digit" });
  }
  function grow(t) {
    t.style.height = "auto";
    t.style.height = Math.min(t.scrollHeight, 140) + "px";
  }

  async function doRegister() { await authSubmit("/auth/register"); }
  async function doLogin() { await authSubmit("/auth/login"); }
  async function authSubmit(path) {
    const email = ($("authEmail").value || "").trim();
    const password = $("authPass").value || "";
    const display_name = ($("authName").value || "").trim();
    $("authMsg").textContent = "";
    try {
      const { r, data } = await api(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password, display_name }),
      });
      if (!r.ok) { $("authMsg").textContent = (data && data.detail) || "ошибка входа"; return; }
      sessionStorage.setItem("ayvia_token", data.token);
      sessionStorage.setItem("ayvia_user_id", data.user_id || (data.user && data.user.id) || "");
      sessionStorage.setItem("ayvia_user_name", (data.user && (data.user.display_name || data.user.email)) || email);
      await afterAuth();
    } catch (e) {
      $("authMsg").textContent = "нет связи с сервером";
    }
  }
  async function afterAuth() {
    if (!token()) { showGate(true); return; }
    try {
      const { r, data } = await api("/auth/me", { headers: authH() });
      if (!r.ok) {
        sessionStorage.removeItem("ayvia_token");
        showGate(true);
        return;
      }
      sessionStorage.setItem("ayvia_user_id", data.user_id || data.user.id);
      const name = (data.user && (data.user.display_name || data.user.email)) || "Аккаунт";
      $("userName").textContent = name;
      $("userMeta").textContent = (data.user && data.user.email) || ("id " + String(data.user_id || "").slice(0, 8));
      $("userAva").textContent = (name[0] || "A").toUpperCase();
      showGate(false);
      if (window.ayviaResetScreen) window.ayviaResetScreen();
      await Promise.all([refreshHist(), loadBots(), loadModels(), loadOllamaModels(), loadTasks(), loadCredits(), loadMemory(), checkHealth(), loadVoice()]);
      startTaskPoll();
      startHealthPoll();
    } catch (e) {
      showGate(true);
    }
  }
  async function doLogout() {
    try { await fetch(API + "/auth/logout", { method: "POST", headers: authH() }); } catch (e) {}
    sessionStorage.removeItem("ayvia_token");
    sessionStorage.removeItem("ayvia_user_id");
    sessionStorage.removeItem("ayvia_user_name");
    currentBotId = null; currentBot = null; currentModelId = null; currentModelName = "";
    currentVoice = "irina"; currentVoiceLabel = "Ирина (irina)";
    chatId = null; historyMsgs = []; bots = []; models = []; chats = []; tasks = [];
    blobCache.forEach((u) => URL.revokeObjectURL(u));
    blobCache.clear();
    $("userMenu").classList.remove("on");
    if (window.ayviaResetScreen) window.ayviaResetScreen();
    showGate(true);
  }
  async function loadCredits() {
    const el = $("creditVal");
    try {
      const { r, data } = await api("/stats");
      if (!r.ok || !data || data.chain_available === false || data.total_credits == null) {
        el.textContent = "н/д";
        el.title = (data && data.detail) || "ayvia-chain недоступен";
        return;
      }
      el.textContent = String(data.total_credits);
      el.title = "участников: " + (data.participants || 0);
    } catch (e) {
      el.textContent = "н/д";
      el.title = "ayvia-chain недоступен";
    }
  }
  async function checkHealth() {
    const badge = $("healthBadge");
    const text = $("healthText");
    try {
      const { r, data } = await api("/health");
      const sd = (data && data.sd_node) || {};
      const search = (data && data.search) || {};
      const compact = window.matchMedia("(max-width:860px)").matches;
      const chatOk = !!(data && data.ok && data.chat_ok !== false);
      const sdOk = !!sd.ok;
      const searchOk = !!search.ok;
      const bits = [
        chatOk ? "чат" : "чат офлайн",
        sdOk ? "фото" : "фото офлайн",
        searchOk ? "поиск" : "поиск офлайн",
      ];
      badge.title = bits.join(" · ")
        + (chatOk ? "" : (" · " + ((data.ollama && data.ollama.error) || "Ollama не отвечает")))
        + (sdOk ? "" : (" · " + (sd.error || "sd-node офлайн")))
        + (searchOk ? "" : (" · " + (search.error || "поиск недоступен")));
      if (r.ok && chatOk && sdOk && searchOk) {
        badge.className = "health ok";
        text.textContent = compact ? "онлайн" : "чат · фото · поиск";
      } else if (r.ok && chatOk) {
        badge.className = "health bad";
        text.textContent = compact ? "частично" : bits.join(" · ");
      } else if (r.ok && data && data.ok) {
        badge.className = "health bad";
        text.textContent = compact ? "чат офлайн" : bits.join(" · ");
      } else {
        badge.className = "health bad";
        text.textContent = compact ? "офлайн" : "сервер офлайн";
        badge.title = sd.error || "нет ответа от /health";
      }
    } catch (e) {
      badge.className = "health bad";
      text.textContent = window.matchMedia("(max-width:860px)").matches ? "офлайн" : "сервер офлайн";
      badge.title = "не удалось проверить /health";
    }
  }
  function startHealthPoll() {
    if (healthTimer) return;
    healthTimer = setInterval(() => { if (!document.hidden) checkHealth(); }, 15000);
  }

  function showChat() {
    $("welcome").classList.add("hidden");
  }
  function showWelcome() {
    $("welcome").classList.remove("hidden");
    $("messages").innerHTML = "";
  }
  function parts(c) {
    if (typeof c === "string") return { text: c, img: null };
    let text = "", img = null;
    (c || []).forEach((p) => {
      if (p.type === "text") text = p.text;
      if (p.type === "image_url") img = p.image_url.url;
    });
    return { text, img };
  }
  function botInitial(bot) {
    return ((bot && bot.name) || "?").slice(0, 1).toUpperCase();
  }
  function avatarPath(botId) {
    return "/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(botId) + "/avatar";
  }
  function dropAvatarCache(botId) {
    const prefix = avatarPath(botId);
    [...blobCache.keys()].forEach((k) => {
      if (k === prefix || k.startsWith(prefix + "?")) {
        URL.revokeObjectURL(blobCache.get(k));
        blobCache.delete(k);
      }
    });
  }
  async function paintAvatar(el, bot) {
    if (!el) return;
    el.textContent = botInitial(bot);
    if (!bot || !bot.has_avatar) return;
    const url = await blobUrl(avatarPath(bot.bot_id) + "?v=" + encodeURIComponent(bot.updated_at || "1"));
    if (url) el.innerHTML = '<img src="' + url + '" alt="">';
  }
  function setHeader() {
    const av = $("chatAva");
    if (currentBot) {
      $("chatTitle").textContent = currentBot.name || "Бот";
      $("chatSub").textContent = currentBot.style || currentBot.system_prompt || "Кастомный бот с памятью";
      $("input").placeholder = "Сообщение " + (currentBot.name || "боту") + "…";
      av.classList.remove("hidden");
      paintAvatar(av, currentBot);
    } else {
      const chat = chats.find((c) => c.id === chatId);
      $("chatTitle").textContent = (chat && chat.title) || "Основной чат";
      $("chatSub").textContent = "AYVIA AI · ответы, фото, поиск и код";
      $("input").placeholder = "Сообщение AYVIA AI…";
      av.classList.add("hidden");
      av.innerHTML = "";
    }
    $("memorySub").textContent = currentBot
      ? ("Факты бота «" + currentBot.name + "».")
      : "Факты текущего аккаунта.";
    $("navChats").classList.toggle("on", !currentBotId);
  }

  function downloadImageSrc(src) {
    if (!src) return;
    const a = document.createElement("a");
    a.href = src; a.download = "ayvia-image.jpg"; a.click();
  }
  function startPhotoEdit(src) {
    if (!src) return;
    pendingImg = src;
    editMode = true;
    showPreview();
    $("input").placeholder = "Опишите, что изменить на фото…";
    $("input").focus();
  }
  function photoCard(src, modelName) {
    const wrap = document.createElement("div");
    wrap.className = "photo-card";
    const img = document.createElement("img");
    img.src = src;
    img.alt = "сгенерированное фото";
    img.loading = "lazy";
    img.decoding = "async";
    wrap.appendChild(img);
    const ph = document.createElement("div");
    ph.className = "ph";
    const pill = document.createElement("span");
    pill.className = "pill";
    pill.innerHTML = '<span class="dot"></span>' + esc(modelName || "AYVIA");
    const acts = document.createElement("div");
    acts.className = "acts";
    const dl = document.createElement("button");
    dl.className = "mini";
    dl.title = "Скачать";
    dl.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 4v12M7 11l5 5 5-5M5 20h14"/></svg>';
    dl.onclick = () => downloadImageSrc(src);
    const ed = document.createElement("button");
    ed.className = "mini";
    ed.title = "Править";
    ed.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 20h9M16.5 3.5a2 2 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>';
    ed.onclick = () => startPhotoEdit(src);
    acts.appendChild(dl); acts.appendChild(ed);
    ph.appendChild(pill); ph.appendChild(acts);
    wrap.appendChild(ph);
    return wrap;
  }

  function highlightCode(src) {
    // Highlight keywords on the escaped source first. Wrapping comments before
    // the keyword pass rewrites class="cm" and leaks the raw tag into the page.
    return esc(src)
      .replace(/\b(function|return|const|let|var|if|else|for|while|class|import|from|def|async|await|try|catch)\b/g, '<span class="kw">$1</span>')
      .replace(/(&quot;.*?&quot;|&#39;.*?&#39;)/g, '<span class="str">$1</span>')
      .replace(/(^|\n)([ \t]*(?:\/\/|#).*)$/gm, '$1<span class="cm">$2</span>');
  }
  function downloadText(name, text) {
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name || "code.txt"; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }
  function codeBlock(code, lang) {
    const wrap = document.createElement("div");
    wrap.className = "code-block";
    const head = document.createElement("div");
    head.className = "code-h";
    head.appendChild(document.createTextNode(lang || "код"));
    const acts = document.createElement("div");
    acts.className = "code-acts";
    const copy = document.createElement("button");
    copy.type = "button"; copy.className = "linkish"; copy.textContent = "Копировать";
    copy.onclick = async () => {
      try { await navigator.clipboard.writeText(code); copy.textContent = "Скопировано"; }
      catch (e) { toast("не удалось скопировать"); }
    };
    const dl = document.createElement("button");
    dl.type = "button"; dl.className = "linkish"; dl.textContent = "Скачать";
    dl.onclick = () => downloadText((lang || "code") + ".txt", code);
    acts.appendChild(copy); acts.appendChild(dl);
    head.appendChild(acts);
    const pre = document.createElement("pre");
    pre.innerHTML = highlightCode(code);
    wrap.appendChild(head); wrap.appendChild(pre);
    return wrap;
  }
  function renderRichText(el, text) {
    const src = String(text || "");
    const re = /```([\w+-]*)\n?([\s\S]*?)```/g;
    let last = 0;
    let m;
    let found = false;
    while ((m = re.exec(src))) {
      found = true;
      if (m.index > last) el.appendChild(document.createTextNode(src.slice(last, m.index)));
      el.appendChild(codeBlock(m[2].replace(/\n$/, ""), m[1] || "код"));
      last = m.index + m[0].length;
    }
    if (!found) {
      el.appendChild(document.createTextNode(src));
      return;
    }
    if (last < src.length) el.appendChild(document.createTextNode(src.slice(last)));
  }
  function bubble(role, text, img, extra) {
    showChat();
    const m = document.createElement("div");
    m.className = "msg " + (role === "me" ? "me" : "ai");
    const av = document.createElement("div");
    av.className = "av";
    if (role === "me") av.textContent = "Я";
    else if (currentBot) paintAvatar(av, currentBot);
    else av.textContent = "AI";
    const body = document.createElement("div");
    const bub = document.createElement("div");
    bub.className = "bubble";
    if (img && role === "me") {
      const im = document.createElement("img");
      im.src = img; im.alt = ""; im.style.cssText = "max-width:220px;border-radius:10px;margin-bottom:8px;display:block";
      bub.appendChild(im);
    }
    const shown = visibleCaption(text);
    if (shown) renderRichText(bub, shown);
    body.appendChild(bub);
    if (img && role !== "me") body.appendChild(photoCard(img, extra && extra.modelName));
    if (role !== "me") {
      const tools = document.createElement("div");
      tools.className = "tools";
      const speakBtn = document.createElement("button");
      speakBtn.type = "button"; speakBtn.textContent = "Озвучить";
      speakBtn.onclick = () => speak(bub.textContent || "");
      const likeBtn = document.createElement("button");
      likeBtn.type = "button"; likeBtn.textContent = "В обучение";
      likeBtn.onclick = () => likeAnswer(bub.textContent || "", likeBtn);
      tools.appendChild(speakBtn); tools.appendChild(likeBtn);
      body.appendChild(tools);
    }
    m.appendChild(av); m.appendChild(body);
    $("messages").appendChild(m);
    m.scrollIntoView({ block: "end" });
    return bub;
  }

  async function likeAnswer(answer, btn) {
    if (!answer || !lastPrompt) return;
    try {
      const r = await fetch(API + "/dataset/collect", {
        method: "POST", headers: authH(),
        body: JSON.stringify({ prompt: lastPrompt, answer }),
      });
      if (r.ok) { btn.textContent = "Сохранено"; }
    } catch (e) {}
  }

  function loadCachedChats() {
    try { return JSON.parse(sessionStorage.getItem(chatKey()) || "[]"); } catch (e) { return []; }
  }
  function cacheChats(list) { sessionStorage.setItem(chatKey(), JSON.stringify((list || []).slice(0, 40))); }
  function renderChats() {
    const box = $("chatList");
    if (!chats.length) { box.innerHTML = '<div class="empty">Пока нет чатов</div>'; return; }
    box.innerHTML = chats.map((c) => (
      '<button class="item' + (c.id === chatId ? " on" : "") + '" type="button" data-chat="' + esc(c.id) + '">' +
      '<span class="txt"><b>' + esc(c.title || "Чат") + "</b><small>" + esc(fmtTime(c.ts) || "") + "</small></span>" +
      '<span class="acts"><button class="mini" type="button" data-del-chat="' + esc(c.id) + '" title="Удалить чат">' +
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M9 7V5h6v2M8 7l1 12h6l1-12"/></svg></button></span></button>'
    )).join("");
  }
  async function refreshHist() {
    if (!token() || !userId()) { chats = loadCachedChats(); renderChats(); return; }
    try {
      const q = currentBotId ? ("?bot_id=" + encodeURIComponent(currentBotId)) : "?bot_id=";
      const { r, data } = await api("/chats/" + encodeURIComponent(userId()) + q, { headers: authH() });
      if (!r.ok) { chats = loadCachedChats(); renderChats(); return; }
      chats = (data.sessions || []).map((s) => ({
        id: s.id, title: clipTitle(s.title || "Чат"), ts: (s.updated_at || 0) * 1000,
      }));
      cacheChats(chats);
      renderChats();
    } catch (e) {
      chats = loadCachedChats();
      renderChats();
    }
  }
  async function openChat(id) {
    chatId = id;
    historyMsgs = [];
    $("messages").innerHTML = "";
    showChat();
    try {
      const { r, data } = await api("/chats/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id), { headers: authH() });
      if (r.ok) {
        const sess = data.session || {};
        if (sess.bot_id) currentBotId = sess.bot_id;
        const loaded = data.messages || [];
        historyMsgs = loaded.map((m) => ({ role: m.role, content: typeof m.content === "string" ? m.content : parts(m.content).text }));
        for (const m of loaded) {
          const p = parts(m.content);
          const extra = m.extra || {};
          let img = p.img && !String(p.img).startsWith("data:") ? p.img : null;
          if (!img) img = await resolveMediaSrc(extra, extra.media_id ? null : extra.image_b64, extra.mime);
          bubble(m.role === "user" ? "me" : "ai", visibleCaption(p.text || (typeof m.content === "string" ? m.content : "")), img, {
            modelName: extra.photo_model_name || currentModelName,
          });
        }
      }
    } catch (e) {}
    setHeader();
    renderChats();
    closeDrawers();
    await recoverSessionTasks();
  }
  async function deleteChat(id) {
    const { r, data } = await api("/chats/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id), {
      method: "DELETE", headers: authH(),
    });
    if (!r.ok) { toast((data && data.detail) || "не удалось удалить чат"); return; }
    if (chatId === id) newChat();
    await refreshHist();
  }
  async function persistTurn(role, content) {
    if (!chatId || !userId() || !content) return;
    try {
      await api("/chats/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(chatId) + "/messages", {
        method: "POST", headers: authH(),
        body: JSON.stringify({ role, content }),
      });
    } catch (e) {}
  }
  async function ensureSession() {
    if (chatId && !String(chatId).startsWith("c")) return chatId;
    const { r, data } = await api("/chats", {
      method: "POST", headers: authH(),
      body: JSON.stringify({ bot_id: currentBotId, title: currentBot ? currentBot.name : "Чат" }),
    });
    if (!r.ok || !data.session || !data.session.id) throw new Error((data && data.detail) || "не удалось создать чат на сервере");
    chatId = data.session.id;
    return chatId;
  }
  function newChat() {
    historyMsgs = []; chatId = null;
    $("input").value = "";
    showWelcome();
    setHeader();
    refreshHist();
    closeDrawers();
  }

  function taskFailed(status) {
    return status === "failed" || status === "error";
  }
  function progressLabel(kind, status) {
    const st = status || "queued";
    if (kind === "image_edit" || kind === "edit") {
      if (st === "running") return "редактирую фото…";
      return "фото в очереди на правку…";
    }
    if (kind === "image") {
      if (st === "running") return "рисую фото…";
      return "фото в очереди…";
    }
    return (st === "running" ? "выполняется" : "в очереди") + "…";
  }
  async function waitTask(taskId, bubbleEl, kind) {
    let misses = 0;
    for (let i = 0; i < 300; i++) {
      let t = null;
      try {
        const { r, data } = await api("/tasks/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(taskId), { headers: authH() });
        if (!r.ok) {
          if (r.status === 404) throw new Error((data && data.detail) || "задача не найдена");
          misses += 1;
          if (misses > 8) throw new Error((data && data.detail) || "не удалось проверить статус задачи");
        } else {
          misses = 0;
          t = (data && data.task) || {};
        }
      } catch (e) {
        if (e && /задача не найдена|не удалось проверить статус/i.test(String(e.message || e))) throw e;
        misses += 1;
        if (misses > 8) throw e;
      }
      if (t) {
        if (t.status === "done") {
          if (bubbleEl) bubbleEl.removeAttribute("data-task-id");
          return t;
        }
        if (taskFailed(t.status)) {
          if (bubbleEl) bubbleEl.removeAttribute("data-task-id");
          throw new Error(t.error || "задача завершилась с ошибкой");
        }
        if (bubbleEl) {
          bubbleEl.dataset.taskId = taskId;
          bubbleEl.innerHTML = TYP + " " + esc(progressLabel(kind || t.kind, t.status));
        }
        loadTasks();
      }
      await new Promise((res) => setTimeout(res, 2000));
    }
    throw new Error("задача не завершилась вовремя");
  }
  async function runPhotoTask(path, body, bubbleEl, kind) {
    const { r, data } = await api(path, {
      method: "POST", headers: authH(),
      body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error(apiDetail(r, data, "не удалось поставить задачу"));
    const taskId = data.task_id || (data.task && data.task.id);
    if (!taskId) throw new Error("сервер не вернул task_id");
    if (data.session_id) chatId = data.session_id;
    bubbleEl.dataset.taskId = taskId;
    bubbleEl.innerHTML = TYP + " " + esc(progressLabel(kind, "queued"));
    startTaskPoll();
    loadTasks();
    const done = await waitTask(taskId, bubbleEl, kind);
    if (done.session_id) chatId = done.session_id;
    loadTasks();
    return done;
  }
  function isDescribePhoto(text) {
    return /(опиши|что\s+(на|изображ)|describe|what('s| is)\s+(on|in)|анализ\s+фото|кто\s+(на|это)|где\s+на\s+фото)/i.test(text || "");
  }
  function isLocalPhotoOp(text) {
    return /(раскраск|раскрась|raskras|razkras|ներկիր|գունավորիր|напиши|napishi|надпись|գրիր|добав|dobav|avelacr|coloring\s*page|write\s+on)/i.test(text || "");
  }
  function lastChatImage() {
    const src = historyMsgs || [];
    for (let i = src.length - 1; i >= 0; i--) {
      const c = src[i] && src[i].content;
      if (Array.isArray(c)) {
        for (let j = c.length - 1; j >= 0; j--) {
          const p = c[j];
          const url = p && p.type === "image_url" && p.image_url && p.image_url.url;
          if (url) return url;
        }
      } else if (typeof c === "string" && c.indexOf("data:image") === 0) {
        return c;
      }
    }
    const imgs = document.querySelectorAll("#messages img");
    if (imgs.length) return imgs[imgs.length - 1].currentSrc || imgs[imgs.length - 1].src;
    return null;
  }
  function shouldEditPhoto(text) {
    const t = (text || "").trim();
    if (!t) return !!editMode;
    if (isDescribePhoto(t)) return false;
    if (editMode) return true;
    if (isLocalPhotoOp(t)) return true;
    if (/(измен|помен|замен|добав|убер|перекрас|сделай|фон|edit|удали|надень|надет|очки|шапк|achki|ochki|naden|nadet|shapku|glasses|wear|put on|remove|\badd\b)/i.test(t)) return true;
    if (/[?？]$/.test(t)) return false;
    if (/^(что|как|кто|где|зачем|почему|why|what|how|who)\b/i.test(t)) return false;
    return true;
  }
  async function fetchT(url, opts, ms) {
    const ac = new AbortController();
    const id = setTimeout(() => ac.abort(), ms || 620000);
    const upstream = opts && opts.signal;
    if (upstream) {
      if (upstream.aborted) ac.abort();
      else upstream.addEventListener("abort", () => ac.abort(), { once: true });
    }
    try { return await fetch(url, Object.assign({}, opts, { signal: ac.signal })); }
    finally { clearTimeout(id); }
  }
  async function fetchRetry(url, opts, ms, tries) {
    const n = tries || 2;
    let last = null;
    for (let i = 0; i < n; i++) {
      try {
        return await fetchT(url, opts, ms);
      } catch (e) {
        last = e;
        if (i + 1 < n) await new Promise((res) => setTimeout(res, 700));
      }
    }
    throw last;
  }
  async function readJsonSafe(r) {
    try { return await r.json(); }
    catch (e) { return { detail: r && r.status ? ("HTTP " + r.status) : "сервер вернул пустой ответ" }; }
  }
  function netErrText(e) {
    if (e && e.name === "AbortError") return "Сервер долго не отвечает. Попробуй ещё раз.";
    const msg = (e && e.message) ? String(e.message) : "";
    if (msg && !/Failed to fetch|NetworkError|Load failed|network/i.test(msg)) return msg;
    return "Не удалось связаться с ИИ. Проверь адрес сервера.";
  }
  function payloadBase() {
    return { session_id: chatId, chat_id: chatId, bot_id: currentBotId, photo_model_id: currentModelId, background: true, stream: true, model: currentChatModel || null };
  }
  function setSending(on) {
    $("sendBtn").classList.toggle("hidden", !!on);
    $("stopBtn").classList.toggle("hidden", !on);
    $("retryBtn").classList.toggle("hidden", !lastFailedText);
  }
  function historyForApi() {
    const src = historyMsgs || [];
    let lastUser = -1;
    for (let i = src.length - 1; i >= 0; i--) {
      if (src[i] && src[i].role === "user") { lastUser = i; break; }
    }
    return src.map((m, i) => {
      let content = m.content;
      if (i !== lastUser && Array.isArray(content)) {
        content = content.map((p) => (p && p.type === "image_url") ? { type: "text", text: "[изображение]" } : p);
      }
      return { role: m.role, content };
    });
  }
  function messagesForRequest() {
    const all = historyForApi();
    if (!chatId || all.length <= 1) return all;
    for (let i = all.length - 1; i >= 0; i--) {
      if (all[i] && all[i].role === "user") return [all[i]];
    }
    return all;
  }
  async function readAssistantSse(r, bubbleEl) {
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let answer = "";
    let donePayload = null;
    const applyEvent = (event, data) => {
      if (event === "token" && data && data.text) {
        answer += data.text;
        if (bubbleEl) bubbleEl.textContent = answer;
      } else if (event === "done") {
        donePayload = data || {};
        if (donePayload.answer) answer = donePayload.answer;
      } else if (event === "error") {
        throw new Error((data && data.detail) || "ошибка модели");
      }
    };
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buf += dec.decode(chunk.value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const block of parts) {
        if (!block || block[0] === ":") continue;
        let event = "message";
        const dataLines = [];
        block.split("\n").forEach((line) => {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        });
        if (!dataLines.length) continue;
        let data = {};
        try { data = JSON.parse(dataLines.join("\n")); } catch (e) { data = { text: dataLines.join("\n") }; }
        applyEvent(event, data);
      }
    }
    if (!donePayload) donePayload = { type: "chat", answer: answer || "" };
    if (!donePayload.answer) donePayload.answer = answer;
    donePayload._http_ok = r.ok;
    donePayload._stream = true;
    return donePayload;
  }
  async function postAssistant(payload, bubbleEl) {
    const body = Object.assign({ stream: true }, payload);
    let lastErr = null;
    for (let i = 0; i < 2; i++) {
      try {
        const r = await fetchT(API + "/assistant", {
          method: "POST", headers: authH(),
          body: JSON.stringify(body),
          signal: sendAbort ? sendAbort.signal : undefined,
        }, 180000);
        const ct = (r.headers.get("content-type") || "").toLowerCase();
        if (ct.includes("text/event-stream")) {
          if (!r.ok) {
            const d = await readJsonSafe(r);
            d._http_ok = false;
            return d;
          }
          return await readAssistantSse(r, bubbleEl);
        }
        const d = await readJsonSafe(r);
        d._http_ok = r.ok;
        return d;
      } catch (e) {
        lastErr = e;
        if (e && e.name === "AbortError") throw e;
        if (i === 0) await new Promise((res) => setTimeout(res, 700));
      }
    }
    throw lastErr;
  }
  async function reconnectStudio() {
    if (!token()) return;
    try { await checkHealth(); } catch (e) {}
    try { await loadTasks(); } catch (e) {}
    try { await recoverSessionTasks(); } catch (e) {}
  }

  async function showImage(b, d, opts) {
    const src = await resolveMediaSrc(d, d.media_id ? null : d.image_b64, d.mime) || d.url;
    if (!src) {
      b.innerHTML = '<span class="err">Ошибка: sd-node не вернул изображение' + (d.error ? (" — " + esc(d.error)) : "") + "</span>";
      return;
    }
    b.innerHTML = "";
    b.appendChild(photoCard(src, currentModelName || d.photo_model_name || "AYVIA"));
    if (!opts || opts.scroll !== false) b.scrollIntoView({ block: "end" });
  }
  function showCode(b, d) {
    b.innerHTML = "";
    const note = document.createElement("div");
    note.style.whiteSpace = "pre-wrap";
    note.textContent = (d.note || "Готово.") + "\n\nФайлы в архиве:\n" + (d.files || []).map((f) => "• " + f).join("\n");
    b.appendChild(note);
    const a = document.createElement("a");
    a.href = "data:application/zip;base64," + d.zip_b64;
    a.download = d.zip_name || "ayvia-code.zip";
    a.textContent = "Скачать " + (d.zip_name || "код.zip");
    a.className = "primary";
    a.style.cssText = "display:inline-block;margin-top:10px;padding:8px 12px;border-radius:10px";
    b.appendChild(a);
    if (d.preview_url) {
      const pv = document.createElement("a");
      pv.href = (API || "") + d.preview_url;
      pv.target = "_blank"; pv.rel = "noopener";
      pv.textContent = "Открыть живой сайт";
      pv.style.cssText = "display:inline-block;margin:10px 0 0 8px";
      b.appendChild(pv);
    }
  }
  function showSearch(b, d) {
    b.innerHTML = "";
    const ans = document.createElement("div");
    ans.style.whiteSpace = "pre-wrap";
    ans.textContent = d.answer || "";
    b.appendChild(ans);
    if ((d.sources || []).length) {
      const src = document.createElement("div");
      src.style.cssText = "margin-top:12px;font-size:13px";
      src.innerHTML = "<b>Источники:</b><br>" + d.sources.map((s) =>
        '<a href="' + esc(s.url) + '" target="_blank" rel="noopener" style="color:#8B7CFF">' + esc(s.title || s.url) + "</a>"
      ).join("<br>");
      b.appendChild(src);
    }
  }
  function showSlides(b, d) {
    const bytes = Uint8Array.from(atob(d.html_b64), (c) => c.charCodeAt(0));
    const blob = new Blob([bytes], { type: "text/html;charset=utf-8" });
    const bu = URL.createObjectURL(blob);
    b.innerHTML = "";
    const note = document.createElement("div");
    note.textContent = "Готово: «" + (d.title || "") + "» — " + (d.count || 0) + " слайдов.";
    b.appendChild(note);
    const open = document.createElement("a");
    open.href = bu; open.target = "_blank"; open.rel = "noopener"; open.textContent = "Открыть";
    open.style.marginRight = "10px";
    const dl = document.createElement("a");
    dl.href = bu; dl.download = d.file_name || "presentation.html"; dl.textContent = "Скачать";
    b.appendChild(open); b.appendChild(dl);
  }

  async function browseSite(url, question) {
    if (!/^https?:\/\//i.test(url)) url = "https://" + url;
    const b = bubble("ai", "");
    b.innerHTML = TYP + " открываю и изучаю сайт…";
    let answer = "", readOk = false;
    try {
      const leftover = (question || "").replace(url, "").replace(/^https?:\/\/\S+/, "").trim();
      const q = leftover.length > 4 ? leftover : "Кратко расскажи, о чём этот сайт и что на нём есть.";
      const r = await fetch(API + "/read", { method: "POST", headers: authH(), body: JSON.stringify({ url, question: q }) });
      const d = await r.json();
      readOk = r.ok; answer = r.ok ? d.answer : (d.detail || "");
    } catch (e) { answer = ""; }
    b.innerHTML = "";
    if (!readOk && /(not known|getaddrinfo|Name or service|Connection|timed out|ConnectError|ConnectTimeout)/i.test(answer)) {
      b.textContent = "Не удалось открыть «" + url + "». Похоже, сайта по этому адресу нет, он не запущен или в адресе опечатка.";
      return;
    }
    const im = new Image();
    im.alt = "скриншот";
    im.style.cssText = "max-width:100%;border:1px solid #333;border-radius:12px;display:block;margin-bottom:10px";
    const shot = "https://s.wordpress.com/mshots/v1/" + encodeURIComponent(url) + "?w=1200";
    im.src = shot;
    let tries = 0;
    const retry = () => { if (tries++ < 3) setTimeout(() => { im.src = shot + "&r=" + tries; }, 3000); };
    im.onerror = retry; setTimeout(retry, 3500);
    b.appendChild(im);
    const t = document.createElement("div");
    t.style.whiteSpace = "pre-wrap";
    t.textContent = readOk ? answer : "Скриншот готов. Текст этого сайта прочитать не удалось.";
    b.appendChild(t);
  }

  async function send() {
    const inp = $("input");
    const text = inp.value.trim();
    if (!text && !pendingImg) return;
    if (!token()) { showGate(true); return; }
    if (text) lastPrompt = text;
    sendAbort = new AbortController();
    const seq = ++sendSeq;
    setSending(true);
    let img = pendingImg;
    if (!img && isLocalPhotoOp(text)) img = lastChatImage();
    if (img) {
      try { img = await compressDataUrl(img); }
      catch (e) {
        toast((e && e.message) || "не удалось подготовить фото");
        return;
      }
    }
    bubble("me", text, img);
    inp.value = ""; grow(inp); clearPreview();

    if (!img && !currentBotId) {
      const um = text.match(/(https?:\/\/[^\s]+|[a-zA-Zа-яёА-ЯЁ0-9-]+\.(?:am|com|net|org|ru|io|ai|co|me|dev|app|site|online|store|shop|info|biz)[^\s]*)/i);
      if (um && /(скрин|screenshot|scrin|открой|otkroy|изуч|izuch|посмотри сайт|zaydi|зайди)/i.test(text)) {
        try { return await browseSite(um[0], text); }
        finally { sendAbort = null; setSending(false); }
      }
    }
    if (img && shouldEditPhoto(text)) {
      historyMsgs.push({ role: "user", content: [
        { type: "text", text: text || "правка фото" },
        { type: "image_url", image_url: { url: img } },
      ] });
      const b = bubble("ai", "");
      b.innerHTML = TYP + " ставлю правку фото в очередь…";
      try {
        await ensureSession();
        const done = await runPhotoTask("/api/image/edit", {
          image: img,
          instruction: text || "улучши фото",
          session_id: chatId,
          chat_id: chatId,
          bot_id: currentBotId,
          photo_model_id: currentModelId,
          background: true,
        }, b, "image_edit");
        const res = done.result || {};
        if (res.image_b64 || res.media_id || res.media_url || res.url) await showImage(b, res);
        else b.innerHTML = '<span class="err">Ошибка: сервер не вернул изображение</span>';
        refreshHist();
      } catch (e) {
        b.innerHTML = '<span class="err">Ошибка: ' + esc((e && e.message) || "не удалось изменить фото") + "</span>";
        loadTasks();
      }
      editMode = false;
      sendAbort = null;
      setSending(false);
      return;
    }
    if (img) {
      const content = [{ type: "text", text: text || "Опиши это фото" }, { type: "image_url", image_url: { url: img } }];
      historyMsgs.push({ role: "user", content });
      const b = bubble("ai", "");
      b.innerHTML = TYP;
      try {
        await ensureSession();
        const r = await fetchRetry(API + "/chat", {
          method: "POST", headers: authH(),
          body: JSON.stringify({ messages: historyForApi(), session_id: chatId, bot_id: currentBotId }),
        }, 95000, 2);
        const d = await readJsonSafe(r);
        if (!r.ok) {
          historyMsgs.pop();
          b.innerHTML = '<span class="err">' + esc((d.detail && /multimodal/i.test(d.detail))
            ? "Эта модель пока не понимает фото. Пиши текстом."
            : ("Ошибка: " + (d.detail || "модель недоступна"))) + "</span>";
        } else {
          const a = d.answer || "Пустой ответ.";
          b.textContent = a;
          historyMsgs.push({ role: "assistant", content: a });
          refreshHist();
          if (spoken) { speak(a); spoken = false; }
        }
      } catch (e) {
        historyMsgs.pop();
        b.innerHTML = '<span class="err">' + esc((e && e.name === "AbortError")
          ? "Фото обрабатывается дольше обычного. Попробуй ещё раз."
          : netErrText(e)) + "</span>";
      }
      sendAbort = null;
      setSending(false);
      return;
    }

    historyMsgs.push({ role: "user", content: text });
    const b = bubble("ai", "");
    b.innerHTML = TYP;
    try {
      await ensureSession();
      const d = await postAssistant(Object.assign({ messages: messagesForRequest() }, payloadBase()), b);
      if (d.session_id) chatId = d.session_id;
      if (d._http_ok === false) {
        historyMsgs.pop();
        const errText = "Ошибка: " + (d.detail || "сервер недоступен");
        b.innerHTML = '<span class="err">' + esc(errText) + "</span>";
        lastFailedText = text;
        refreshHist();
        return;
      }
      const t = d.type || "chat";
      if (d.voice) applyVoiceState(d);
      if (d.screen_agent && window.ayviaOpenScreenAgent) {
        window.ayviaOpenScreenAgent(d.screen_goal || text);
      }
      if (t === "chat") {
        const a = d.answer || "Пустой ответ.";
        b.innerHTML = "";
        renderRichText(b, a);
        historyMsgs.push({ role: "assistant", content: a });
        lastFailedText = "";
        refreshHist();
        if (d.voice_changed) toast(d.voice_label ? ("Голос: " + d.voice_label) : "Голос изменён");
        if (spoken) { speak(a); spoken = false; }
      } else if (t === "task") {
        const taskId = d.task_id || (d.task && d.task.id);
        const kind = (d.task && d.task.kind) || "";
        b.dataset.taskId = taskId || "";
        b.innerHTML = TYP + " " + esc(progressLabel(kind, "queued"));
        startTaskPoll(); loadTasks();
        try {
          const done = await waitTask(taskId, b, kind);
          if (done.session_id) chatId = done.session_id;
          const res = done.result || {};
          if (res.image_b64 || res.media_id || res.media_url) await showImage(b, res);
          else if (res.html_b64) showSlides(b, res);
          else if (res.sources) showSearch(b, res);
          else if (res.zip_b64 || res.type === "code") {
            showCode(b, res);
            historyMsgs.push({ role: "assistant", content: (res.note || "Готовый проект.") + "\n" + ((res.files || []).join("\n")) });
          }
          else {
            const a = res.answer || res.report || "Готово.";
            b.innerHTML = "";
            renderRichText(b, a);
            historyMsgs.push({ role: "assistant", content: a });
          }
          if (res.avatar_assigned && (res.bot_id || currentBotId)) {
            dropAvatarCache(res.bot_id || currentBotId);
            await loadBots();
          }
          refreshHist(); loadTasks();
        } catch (err) {
          b.innerHTML = '<span class="err">Ошибка фоновой задачи: ' + esc(err && err.message || err) + "</span>";
          loadTasks();
        }
      } else {
        historyMsgs.pop();
        if (t === "code") showCode(b, d);
        else if (t === "image") await showImage(b, d);
        else if (t === "search") showSearch(b, d);
        else if (t === "slides") showSlides(b, d);
        else b.textContent = d.answer || "Готово.";
      }
    } catch (e) {
      historyMsgs.pop();
      const errText = netErrText(e);
      b.innerHTML = '<span class="err">' + errText + "</span>";
      lastFailedText = text;
    }
    refreshHist();
    if (seq === sendSeq) {
      sendAbort = null;
      setSending(false);
    }
  }

  function micOn(on) {
    $("micBtn").classList.toggle("on", on);
    $("micBtn").classList.toggle("mic-on", on);
    $("micBtn").title = on ? "Слушаю… нажми ещё раз, чтобы остановить" : "Голос";
  }
  function startVoice() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { toast("Голосовой ввод работает в Chrome. Разреши микрофон и попробуй ещё раз."); return; }
    if (recog) { try { recog.stop(); } catch (e) {} micOn(false); recog = null; return; }
    recog = new SR(); recog.lang = "ru-RU"; recog.interimResults = true; micOn(true);
    toast("Говори, я слушаю");
    recog.onresult = (e) => {
      const said = e.results[0][0].transcript;
      $("input").value = said;
      grow($("input"));
      if (e.results[0].isFinal) { spoken = true; send(); }
    };
    recog.onerror = (e) => {
      micOn(false); recog = null;
      toast((e && e.error === "not-allowed") ? "Нет доступа к микрофону" : "Голос не распознан, попробуй ещё раз");
    };
    recog.onend = () => { micOn(false); recog = null; };
    try { recog.start(); }
    catch (e) { micOn(false); recog = null; toast("Не удалось включить голосовой ввод"); }
  }
  async function speak(t) {
    t = (t || "").trim(); if (!t) return;
    try {
      const r = await fetch(API + "/tts", {
        method: "POST", headers: authH(),
        body: JSON.stringify({ text: t, voice: currentVoice, bot_id: currentBotId }),
      });
      if (r.ok) {
        const d = await r.json();
        if (d.voice) applyVoiceState(d);
        if (audioEl) { try { audioEl.pause(); } catch (e) {} }
        audioEl = new Audio("data:" + (d.mime || "audio/mpeg") + ";base64," + d.audio_b64);
        audioEl.play();
        return;
      }
    } catch (e) {}
    try {
      if (window.speechSynthesis) {
        const u = new SpeechSynthesisUtterance(t); u.lang = "ru-RU";
        speechSynthesis.cancel(); speechSynthesis.speak(u);
      }
    } catch (e) {}
  }

  function showPreview() {
    const p = $("preview");
    p.classList.add("on");
    p.innerHTML = '<img src="' + pendingImg + '" alt=""><button class="ghost" type="button" id="clearPrevBtn">Убрать</button>';
    $("clearPrevBtn").onclick = clearPreview;
  }
  function clearPreview() {
    pendingImg = null;
    editMode = false;
    $("preview").classList.remove("on");
    $("preview").innerHTML = "";
    $("file").value = "";
    $("input").placeholder = currentBot ? ("Сообщение " + (currentBot.name || "боту") + "…") : "Сообщение AYVIA AI…";
  }
  async function pickImg(e) {
    const f = e.target.files[0]; if (!f) return;
    try {
      pendingImg = await compressFile(f);
      showPreview();
    } catch (err) {
      pendingImg = null;
      toast((err && err.message) || "не удалось прочитать фото, сохраните как JPEG или PNG");
    }
  }

  function renderBots() {
    const box = $("botList");
    if (!bots.length) { box.innerHTML = '<div class="empty">Пока нет ботов</div>'; return; }
    box.innerHTML = bots.map((b) => (
      '<div class="item' + (b.bot_id === currentBotId ? " on" : "") + '" data-bot="' + esc(b.bot_id) + '">' +
      '<span class="bot-ava" data-bot-ava="' + esc(b.bot_id) + '">' + esc(botInitial(b)) + "</span>" +
      '<span class="txt"><b>' + esc(b.name) + "</b><small>" + esc(b.style || "кастомный бот") + "</small></span>" +
      '<span class="acts">' +
      '<button class="mini" type="button" data-edit-bot="' + esc(b.bot_id) + '" title="Изменить"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 20h9M16.5 3.5a2 2 0 0 1 3 3L7 19l-4 1 1-4z"/></svg></button>' +
      '<button class="mini" type="button" data-del-bot="' + esc(b.bot_id) + '" title="Удалить"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M9 7V5h6v2M8 7l1 12h6l1-12"/></svg></button>' +
      "</span></div>"
    )).join("");
    bots.forEach((b) => paintAvatar(box.querySelector('[data-bot-ava="' + b.bot_id + '"]'), b));
  }
  async function loadBots() {
    if (!token()) return;
    try {
      const { r, data } = await api("/bots", { headers: authH() });
      if (!r.ok) return;
      bots = data.bots || [];
      if (currentBotId) currentBot = bots.find((b) => b.bot_id === currentBotId) || currentBot;
      renderBots();
      setHeader();
    } catch (e) {}
  }
  function selectedBotGender() {
    const male = $("botGenderMale");
    return male && male.checked ? "male" : "female";
  }
  function setBotGender(gender) {
    const g = (gender || "female") === "male" ? "male" : "female";
    $("botGenderFemale").checked = g === "female";
    $("botGenderMale").checked = g === "male";
  }
  function botFormBody() {
    const seedRaw = ($("botSeed").value || "").trim();
    const body = {
      name: ($("botName").value || "").trim(),
      style: $("botStyle").value,
      system_prompt: $("botPersona").value,
      gender: selectedBotGender(),
      appearance_prompt: $("botAppearance").value,
    };
    if (seedRaw) {
      const n = parseInt(seedRaw, 10);
      if (!Number.isFinite(n) || n <= 0) throw new Error("Seed должен быть положительным числом");
      body.photo_seed = n;
    }
    return body;
  }
  function setAvatarStatus(text, isError) {
    const el = $("botAvatarStatus");
    if (!el) return;
    el.textContent = text || "";
    el.classList.toggle("err", !!isError);
  }
  function photoGenError(msg) {
    const t = String(msg || "");
    if (/sd-node|Connection refused|ConnectError|Errno 111/i.test(t)) {
      return "Сервис генерации фото сейчас недоступен. Запустите локальный sd-node на порту 7860.";
    }
    return t || "не удалось сгенерировать фото бота";
  }
  async function refreshBotAvatars(botId) {
    if (botId) dropAvatarCache(botId);
    await loadBots();
    const bot = bots.find((b) => b.bot_id === botId) || currentBot;
    if (botId && $("botModal").classList.contains("on")) {
      paintAvatar($("botAvatarPreview"), bot || { name: $("botName").value || "Ф", bot_id: botId, has_avatar: true, updated_at: Date.now() });
    }
  }
  async function waitAvatarTask(taskId, botId) {
    setAvatarStatus("Генерирую фото бота…", false);
    startTaskPoll();
    loadTasks();
    const done = await waitTask(taskId, null, "image");
    const res = done.result || {};
    if (res.avatar_assigned || res.image_b64) {
      await refreshBotAvatars(botId);
      setAvatarStatus("Фото бота готово и стоит на аватарке", false);
      toast("Фото бота поставлено на аватарку");
    } else {
      setAvatarStatus("Генерация завершилась без фото", true);
    }
    return done;
  }
  async function generateBotAvatar() {
    const name = ($("botName").value || "").trim();
    if (!name && !editingBotId) { toast("Укажите имя бота"); return; }
    $("botGenerateAvatarBtn").disabled = true;
    try {
      let id = editingBotId;
      if (!id) {
        const body = botFormBody();
        body.auto_generate_avatar = false;
        const created = await api("/bots", { method: "POST", headers: authH(), body: JSON.stringify(body) });
        if (!created.r.ok) throw new Error((created.data && created.data.detail) || "не удалось сохранить бота");
        id = created.data.bot && created.data.bot.bot_id;
        editingBotId = id;
      } else {
        const body = botFormBody();
        const patched = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id), {
          method: "PATCH", headers: authH(), body: JSON.stringify(body),
        });
        if (!patched.r.ok) throw new Error((patched.data && patched.data.detail) || "не удалось сохранить бота");
      }
      const queued = await api("/api/bots/" + encodeURIComponent(id) + "/generate-avatar", {
        method: "POST", headers: authH(), body: JSON.stringify({}),
      });
      if (!queued.r.ok) throw new Error((queued.data && queued.data.detail) || "не удалось поставить генерацию фото");
      const taskId = queued.data.task_id || (queued.data.task && queued.data.task.id);
      if (!taskId) throw new Error("сервер не вернул task_id");
      await waitAvatarTask(taskId, id);
    } catch (e) {
      const msg = photoGenError((e && e.message) || "не удалось сгенерировать фото бота");
      setAvatarStatus(msg, true);
    } finally {
      $("botGenerateAvatarBtn").disabled = false;
    }
  }
  function openBotModal(bot) {
    editingBotId = bot ? bot.bot_id : null;
    pendingBotAvatar = null;
    clearBotAvatar = false;
    $("botModalTitle").textContent = bot ? "Изменить бота" : "Новый бот";
    $("botName").value = bot ? (bot.name || "") : "";
    $("botPersona").value = bot ? (bot.system_prompt || "") : "";
    $("botStyle").value = bot ? (bot.style || "") : "";
    $("botAppearance").value = bot ? (bot.appearance_prompt || "") : "";
    $("botSeed").value = bot && bot.photo_seed ? String(bot.photo_seed) : "";
    setBotGender(bot ? bot.gender : "female");
    $("botAvatarFile").value = "";
    $("botAutoAvatar").checked = true;
    $("botAutoAvatarWrap").classList.toggle("hidden", !!bot);
    setAvatarStatus("");
    paintAvatar($("botAvatarPreview"), bot || { name: $("botName").value || "Ф" });
    $("botModal").classList.add("on");
    $("botName").focus();
  }
  async function saveBot() {
    let body;
    try { body = botFormBody(); }
    catch (e) { toast((e && e.message) || "проверьте поля бота"); return; }
    if (!body.name) { toast("Укажите имя бота"); return; }
    const creating = !editingBotId;
    if (creating) body.auto_generate_avatar = !!($("botAutoAvatar").checked && !pendingBotAvatar);
    let r, data;
    if (editingBotId) {
      ({ r, data } = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(editingBotId), {
        method: "PATCH", headers: authH(), body: JSON.stringify(body),
      }));
    } else {
      ({ r, data } = await api("/bots", { method: "POST", headers: authH(), body: JSON.stringify(body) }));
    }
    if (!r.ok) { toast((data && data.detail) || "не удалось сохранить бота"); return; }
    const id = editingBotId || (data.bot && data.bot.bot_id);
    if (id && pendingBotAvatar) {
      const up = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id) + "/avatar", {
        method: "POST", headers: authH(), body: JSON.stringify({ image_b64: pendingBotAvatar }),
      });
      if (!up.r.ok) { toast((up.data && up.data.detail) || "фото бота не сохранилось"); return; }
      dropAvatarCache(id);
    } else if (id && clearBotAvatar) {
      const del = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id) + "/avatar", {
        method: "DELETE", headers: authH(),
      });
      if (!del.r.ok && del.r.status !== 404) { toast((del.data && del.data.detail) || "фото бота не удалилось"); return; }
      dropAvatarCache(id);
    }
    pendingBotAvatar = null;
    clearBotAvatar = false;
    $("botModal").classList.remove("on");
    await loadBots();
    if (id) await selectBot(id);
    const avatarTaskId = data.task_id || (data.avatar_task && data.avatar_task.id);
    if (creating && avatarTaskId && id) {
      toast("Генерирую фото бота и поставлю его на аватарку");
      waitAvatarTask(avatarTaskId, id).catch((e) => toast(photoGenError((e && e.message) || "фото бота не сгенерировалось")));
    }
  }
  async function selectBot(id) {
    currentBotId = id;
    currentBot = bots.find((b) => b.bot_id === id) || null;
    try {
      const metaR = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id), { headers: authH() });
      if (metaR.r.ok) currentBot = metaR.data;
      await refreshHist();
      if (chats.length) await openChat(chats[0].id);
      else {
        historyMsgs = []; chatId = null; $("messages").innerHTML = "";
        const hist = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id) + "/history", { headers: authH() });
        if (hist.r.ok && (hist.data.history || []).length) {
          showChat();
          historyMsgs = hist.data.history.map((m) => ({ role: m.role, content: m.content }));
          historyMsgs.forEach((m) => bubble(m.role === "user" ? "me" : "ai", typeof m.content === "string" ? m.content : "", null));
        } else showWelcome();
      }
    } catch (e) {}
    renderBots();
    setHeader();
    await loadMemory();
    await loadVoice();
    closeDrawers();
  }
  async function deleteBot(id) {
    const { r, data } = await api("/bots/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id), {
      method: "DELETE", headers: authH(),
    });
    if (!r.ok) { toast((data && data.detail) || "не удалось удалить бота"); return; }
    if (currentBotId === id) { currentBotId = null; currentBot = null; newChat(); }
    await loadBots();
    await loadMemory();
  }
  function selectMainChat() {
    currentBotId = null; currentBot = null;
    newChat();
    loadMemory();
    loadVoice();
    renderBots();
  }

  async function portraitHtml(m) {
    let face = esc((m.name || "?").slice(0, 1).toUpperCase());
    const ref = (m.refs || []).find((x) => x.exists !== false);
    if (ref) {
      const url = await blobUrl("/photo-models/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(m.id) + "/refs/" + encodeURIComponent(ref.id));
      if (url) face = '<img src="' + url + '" alt="">';
    }
    return face;
  }
  async function renderModels() {
    const side = $("modelSideList");
    const gal = $("modelGallery");
    const menu = $("modelMenu");
    $("modelPillText").textContent = currentChatModel || currentModelName || "Модель чата";
    menu.innerHTML = '<button type="button" data-pick-chat="">Модель сервера</button>' +
      ollamaModels.map((name) => '<button type="button" data-pick-chat="' + esc(name) + '"' + (name === currentChatModel ? ' class="on"' : "") + ">" + esc(name) + "</button>").join("") +
      '<button type="button" data-pick-model="">Без фото-модели</button>' +
      models.map((m) => '<button type="button" data-pick-model="' + esc(m.id) + '"' + (m.id === currentModelId ? ' class="on"' : "") + ">" + esc(m.name) + "</button>").join("");
    if (!models.length) {
      side.innerHTML = '<div class="empty">Пока нет моделей</div>';
      gal.innerHTML = '<div class="empty">Создайте именную модель, чтобы использовать её в генерации.</div>';
      return;
    }
    side.innerHTML = models.map((m) => (
      '<button class="item' + (m.id === currentModelId ? " on" : "") + '" type="button" data-pick-model="' + esc(m.id) + '">' +
      '<span class="txt"><b>' + esc(m.name) + "</b><small>seed " + esc(m.seed) + "</small></span></button>"
    )).join("");
    const cards = [];
    for (const m of models) {
      const face = await portraitHtml(m);
      cards.push(
        '<article class="portrait' + (m.id === currentModelId ? " on" : "") + '" data-pick-model="' + esc(m.id) + '">' +
        '<button class="mini more" type="button" data-edit-model="' + esc(m.id) + '" title="Изменить">⋯</button>' +
        '<div class="face">' + face + "</div>" +
        "<b>" + esc(m.name) + "</b>" +
        "<small>" + esc(m.description || m.appearance || "именная модель") + "</small>" +
        '<span class="seed">Seed: ' + esc(m.seed) + "</span>" +
        '<div class="row-acts" style="justify-content:center">' +
        '<button class="mini" type="button" data-ref-model="' + esc(m.id) + '" title="Загрузить референс">фото</button>' +
        '<button class="mini" type="button" data-del-model="' + esc(m.id) + '" title="Удалить">✕</button>' +
        "</div></article>"
      );
    }
    gal.innerHTML = cards.join("");
  }
  async function loadOllamaModels() {
    if (!token()) return;
    try {
      const { r, data } = await api("/ollama/models", { headers: authH() });
      if (!r.ok) return;
      ollamaModels = data.models || [];
      if (currentChatModel && !ollamaModels.includes(currentChatModel)) currentChatModel = "";
      await renderModels();
    } catch (e) {}
  }
  async function loadModels() {
    if (!token()) return;
    try {
      const { r, data } = await api("/photo-models", { headers: authH() });
      if (!r.ok) return;
      models = data.models || [];
      if (currentModelId && !models.some((m) => m.id === currentModelId)) {
        currentModelId = null; currentModelName = "";
      }
      await renderModels();
    } catch (e) {}
  }
  function openModelModal(model) {
    editingModelId = model ? model.id : null;
    $("modelModalTitle").textContent = model ? "Изменить модель" : "Новая именная модель";
    $("pmName").value = model ? (model.name || "") : "";
    $("pmAppearance").value = model ? (model.appearance || "") : "";
    $("pmDesc").value = model ? (model.description || "") : "";
    $("pmSeed").value = model && model.seed != null ? String(model.seed) : "";
    $("pmRef").value = "";
    $("modelModal").classList.add("on");
    $("pmName").focus();
  }
  async function saveModel() {
    const name = ($("pmName").value || "").trim();
    if (!name) { toast("Укажите имя модели"); return; }
    const seedRaw = ($("pmSeed").value || "").trim();
    const body = { name, appearance: $("pmAppearance").value, description: $("pmDesc").value };
    if (seedRaw) body.seed = parseInt(seedRaw, 10);
    let r, data;
    if (editingModelId) {
      ({ r, data } = await api("/photo-models/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(editingModelId), {
        method: "PATCH", headers: authH(), body: JSON.stringify(body),
      }));
    } else {
      ({ r, data } = await api("/photo-models", { method: "POST", headers: authH(), body: JSON.stringify(body) }));
    }
    if (!r.ok) { toast((data && data.detail) || "не удалось сохранить модель"); return; }
    const id = editingModelId || (data.model && data.model.id);
    const f = $("pmRef").files[0];
    if (f && id) {
      const b64 = await new Promise((res) => { const rd = new FileReader(); rd.onload = () => res(rd.result); rd.readAsDataURL(f); });
      const up = await api("/photo-models/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id) + "/refs", {
        method: "POST", headers: authH(), body: JSON.stringify({ image_b64: b64 }),
      });
      if (!up.r.ok) toast((up.data && up.data.detail) || "референс не сохранился");
    }
    $("modelModal").classList.remove("on");
    await loadModels();
    if (id) selectModel(id);
  }
  function selectModel(id) {
    if (!id) { currentModelId = null; currentModelName = ""; }
    else {
      const m = models.find((x) => x.id === id);
      currentModelId = id;
      currentModelName = m ? m.name : "";
    }
    $("modelMenu").classList.remove("on");
    renderModels();
  }
  async function uploadRefFor(id) {
    const inp = document.createElement("input");
    inp.type = "file"; inp.accept = "image/*";
    inp.onchange = async () => {
      const f = inp.files[0]; if (!f) return;
      const b64 = await new Promise((res) => { const rd = new FileReader(); rd.onload = () => res(rd.result); rd.readAsDataURL(f); });
      const { r, data } = await api("/photo-models/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id) + "/refs", {
        method: "POST", headers: authH(), body: JSON.stringify({ image_b64: b64 }),
      });
      if (!r.ok) { toast((data && data.detail) || "референс не сохранился"); return; }
      blobCache.forEach((u, k) => { if (k.includes(id)) { URL.revokeObjectURL(u); blobCache.delete(k); } });
      await loadModels();
    };
    inp.click();
  }
  async function deleteModel(id) {
    const { r, data } = await api("/photo-models/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(id), {
      method: "DELETE", headers: authH(),
    });
    if (!r.ok) { toast((data && data.detail) || "не удалось удалить модель"); return; }
    if (currentModelId === id) { currentModelId = null; currentModelName = ""; }
    await loadModels();
  }

  async function loadMemory() {
    const list = $("memoryList");
    if (!list || !token()) return;
    const q = currentBotId ? ("?bot_id=" + encodeURIComponent(currentBotId)) : "";
    const { r, data } = await api("/memory/" + encodeURIComponent(userId()) + q, { headers: authH() });
    if (!r.ok) { list.innerHTML = '<div class="empty">' + esc((data && data.detail) || "память недоступна") + "</div>"; return; }
    const facts = data.facts || [];
    list.innerHTML = facts.map((m) => (
      '<div class="mem-item"><b>' + esc(m.key) + "</b><small>" + esc(m.value) + "</small>" +
      '<div class="row-acts"><button class="danger" type="button" data-del-mem="' + esc(m.key) + '">Удалить</button></div></div>'
    )).join("") || '<div class="empty">Память пуста</div>';
  }
  async function saveMemory() {
    const key = ($("memKey").value || "").trim();
    const value = ($("memVal").value || "").trim();
    if (!key || !value) { toast("Укажите ключ и значение"); return; }
    const { r, data } = await api("/memory/" + encodeURIComponent(userId()), {
      method: "POST", headers: authH(),
      body: JSON.stringify({ key, value, bot_id: currentBotId }),
    });
    if (!r.ok) { toast((data && data.detail) || "не сохранилось"); return; }
    $("memKey").value = ""; $("memVal").value = "";
    await loadMemory();
  }
  async function deleteMemory(key) {
    const q = currentBotId ? ("?bot_id=" + encodeURIComponent(currentBotId)) : "";
    const { r, data } = await api("/memory/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(key) + q, {
      method: "DELETE", headers: authH(),
    });
    if (!r.ok) { toast((data && data.detail) || "не удалилось"); return; }
    await loadMemory();
  }

  function applyVoiceState(d) {
    if (!d) return;
    if (d.voice) currentVoice = d.voice;
    if (d.voice_label) currentVoiceLabel = d.voice_label;
    else if (d.voice) currentVoiceLabel = d.voice;
  }
  async function loadVoice() {
    if (!token()) return;
    try {
      const q = currentBotId ? ("?bot_id=" + encodeURIComponent(currentBotId)) : "";
      const { r, data } = await api("/voice" + q, { headers: authH() });
      if (r.ok) applyVoiceState(data);
    } catch (e) {}
  }
  function applyTaskResult(bubbleEl, task, opts) {
    if (!bubbleEl || !task) return;
    const res = task.result || {};
    if (taskFailed(task.status)) {
      bubbleEl.removeAttribute("data-task-id");
      bubbleEl.innerHTML = '<span class="err">Ошибка фоновой задачи: ' + esc(task.error || "ошибка") + "</span>";
      return;
    }
    if (task.status !== "done") {
      bubbleEl.innerHTML = TYP + " " + esc(progressLabel(task.kind, task.status));
      return;
    }
    bubbleEl.removeAttribute("data-task-id");
    if (res.image_b64 || res.media_id || res.media_url) showImage(bubbleEl, res, opts);
    else if (res.html_b64) showSlides(bubbleEl, res);
    else if (res.sources) showSearch(bubbleEl, res);
    else bubbleEl.textContent = res.answer || res.report || "Готово.";
  }
  function syncTaskBubbles() {
    document.querySelectorAll("[data-task-id]").forEach((el) => {
      const id = el.getAttribute("data-task-id");
      const t = tasks.find((x) => x.id === id);
      if (!t) return;
      if (t.status === "done" || taskFailed(t.status)) applyTaskResult(el, t, { scroll: false });
      else el.innerHTML = TYP + " " + esc(progressLabel(t.kind, t.status));
    });
  }
  async function recoverSessionTasks() {
    if (!chatId || !token()) return;
    await loadTasks();
    const mine = tasks.filter((t) => (t.session_id || "") === chatId);
    const pending = mine.filter((t) => t.status === "queued" || t.status === "running");
    const last = historyMsgs[historyMsgs.length - 1];
    const needsResult = last && last.role === "user";
    const done = mine.filter((t) => t.status === "done" || taskFailed(t.status));
    if (needsResult && done.length) {
      const t = done[0];
      const b = bubble("ai", "");
      b.dataset.taskId = t.id;
      applyTaskResult(b, t);
    }
    for (const t of pending) {
      const b = bubble("ai", "");
      b.dataset.taskId = t.id;
      b.innerHTML = TYP + " " + esc(progressLabel(t.kind, t.status));
      waitTask(t.id, b, t.kind).then((finished) => {
        applyTaskResult(b, finished);
        refreshHist();
        loadTasks();
      }).catch((err) => {
        b.innerHTML = '<span class="err">Ошибка фоновой задачи: ' + esc(err && err.message || err) + "</span>";
        loadTasks();
      });
    }
  }

  function taskBucket(t) {
    if (t.status === "failed" || t.status === "error") return "failed";
    if (t.status === "done") return "done";
    return "queue";
  }
  function renderTasks() {
    const active = tasks.filter((t) => t.status === "queued" || t.status === "running").length;
    $("taskCount").textContent = active + " активных";
    $("taskBar").style.width = tasks.length ? Math.round((tasks.filter((t) => t.status === "done").length / tasks.length) * 100) + "%" : "0%";
    const shown = tasks.filter((t) => taskBucket(t) === taskTab);
    const labels = { queued: "в очереди", running: "выполняется", done: "готово", failed: "ошибка", error: "ошибка" };
    const html = shown.map((t) => {
      const title = (t.payload && (t.payload.prompt || t.payload.query || t.payload.topic || t.payload.instruction)) || t.kind;
      return '<div class="task-item" data-task="' + esc(t.id) + '"><b>' + esc(t.kind) +
        '</b><span class="status ' + esc(t.status) + '">' + esc(labels[t.status] || t.status) + "</span>" +
        "<small>" + esc(title) + "</small><small>" + esc(fmtTime(t.finished_at || t.started_at || t.created_at)) + "</small>" +
        (t.error ? '<small class="err">' + esc(t.error) + "</small>" : "") + "</div>";
    }).join("") || '<div class="empty">В этой вкладке задач нет</div>';
    if (html === lastTaskListHtml) return;
    lastTaskListHtml = html;
    $("taskList").innerHTML = html;
  }
  async function loadTasks() {
    if (!token() || !userId()) return;
    try {
      const { r, data } = await api("/tasks/" + encodeURIComponent(userId()), { headers: authH() });
      if (!r.ok) return;
      tasks = data.tasks || [];
      renderTasks();
      syncTaskBubbles();
    } catch (e) {}
  }
  function taskPrompt(t) {
    const p = (t && t.payload) || {};
    return p.prompt || p.query || p.topic || p.instruction || "";
  }
  function setTaskViewerOpen(on) {
    const overlay = $("taskViewer");
    overlay.classList.toggle("on", !!on);
    overlay.setAttribute("aria-hidden", on ? "false" : "true");
  }
  function closeTaskViewer() {
    setTaskViewerOpen(false);
    taskViewerSrc = "";
    taskViewerSessionId = "";
    $("taskViewerBody").innerHTML = "";
  }
  function openTaskViewerShell(metaText, promptText) {
    $("taskViewerTitle").textContent = "Результат задачи";
    $("taskViewerMeta").textContent = metaText || "";
    $("taskViewerPrompt").textContent = promptText || "";
    $("taskViewerBody").innerHTML = "";
    $("taskViewerDownload").classList.add("hidden");
    $("taskViewerEdit").classList.add("hidden");
    $("taskViewerOpenChat").classList.add("hidden");
    taskViewerSrc = "";
    taskViewerSessionId = "";
    setTaskViewerOpen(true);
  }
  function fillTaskViewer(t) {
    const labels = { queued: "в очереди", running: "выполняется", done: "готово", failed: "ошибка", error: "ошибка" };
    const kind = t.kind || "задача";
    const status = labels[t.status] || t.status || "";
    $("taskViewerTitle").textContent = kind;
    $("taskViewerMeta").textContent = kind + (status ? (" · " + status) : "");
    $("taskViewerPrompt").textContent = taskPrompt(t);
    const body = $("taskViewerBody");
    body.innerHTML = "";
    taskViewerSrc = "";
    taskViewerSessionId = t.session_id || "";
    const res = t.result || {};
    if (res.media_id || res.media_url) {
      resolveMediaSrc(res, null, res.mime).then((src) => {
        taskViewerSrc = src || "";
        if (!src) return;
        const img = document.createElement("img");
        img.src = src;
        img.alt = "сгенерированное фото";
        img.loading = "lazy";
        body.appendChild(img);
        $("taskViewerDownload").classList.toggle("hidden", !taskViewerSrc);
        $("taskViewerEdit").classList.toggle("hidden", !taskViewerSrc);
      });
    } else if (res.image_b64) {
      taskViewerSrc = "data:" + (res.mime || "image/png") + ";base64," + res.image_b64;
      const img = document.createElement("img");
      img.src = taskViewerSrc;
      img.alt = "сгенерированное фото";
      body.appendChild(img);
    } else if (res.answer || res.report || res.title) {
      const p = document.createElement("div");
      p.className = "task-viewer-text";
      p.textContent = res.answer || res.report || res.title;
      body.appendChild(p);
    } else if (t.error) {
      const p = document.createElement("div");
      p.className = "task-viewer-text err";
      p.textContent = t.error;
      body.appendChild(p);
    } else {
      const p = document.createElement("div");
      p.className = "task-viewer-text";
      p.textContent = status ? ("Статус: " + status) : "Результат ещё не готов";
      body.appendChild(p);
    }
    $("taskViewerDownload").classList.toggle("hidden", !taskViewerSrc);
    $("taskViewerEdit").classList.toggle("hidden", !taskViewerSrc);
    $("taskViewerOpenChat").classList.toggle("hidden", !taskViewerSessionId);
  }
  async function showTask(taskId) {
    const box = $("taskDetail");
    if (box) box.innerHTML = "";
    openTaskViewerShell("Загрузка…", "");
    const loading = document.createElement("div");
    loading.className = "task-viewer-text";
    loading.textContent = "Открываю результат…";
    $("taskViewerBody").appendChild(loading);
    try {
      const { r, data } = await api("/tasks/" + encodeURIComponent(userId()) + "/" + encodeURIComponent(taskId), { headers: authH() });
      if (!r.ok) {
        fillTaskViewer({ kind: "задача", status: "error", error: (data && data.detail) || "задача не найдена" });
        return;
      }
      fillTaskViewer(data.task || {});
    } catch (e) {
      fillTaskViewer({ kind: "задача", status: "error", error: "не удалось открыть задачу" });
    }
  }
  function startTaskPoll() {
    if (taskTimer) return;
    taskTimer = setInterval(async () => {
      if (document.hidden || !token()) return;
      await loadTasks();
    }, 2500);
  }

  function bind() {
    $("loginBtn").onclick = doLogin;
    $("registerBtn").onclick = doRegister;
    $("logoutBtn").onclick = doLogout;
    $("walletBtn").onclick = () => { window.open("wallet.html", "_blank", "noopener"); };
    $("userMenuBtn").onclick = (e) => { e.stopPropagation(); $("userMenu").classList.toggle("on"); };
    $("newChatBtn").onclick = () => { selectMainChat(); };
    $("navChats").onclick = () => { selectMainChat(); };
    $("newBotBtn").onclick = () => openBotModal(null);
    $("botCancelBtn").onclick = () => $("botModal").classList.remove("on");
    $("botSaveBtn").onclick = saveBot;
    $("botGenerateAvatarBtn").onclick = generateBotAvatar;
    $("botAvatarFile").onchange = (e) => {
      const f = e.target.files[0];
      if (!f) return;
      const rd = new FileReader();
      rd.onload = () => {
        pendingBotAvatar = rd.result;
        clearBotAvatar = false;
        $("botAvatarPreview").innerHTML = '<img src="' + pendingBotAvatar + '" alt="">';
      };
      rd.readAsDataURL(f);
    };
    $("botAvatarClearBtn").onclick = () => {
      pendingBotAvatar = null;
      clearBotAvatar = true;
      $("botAvatarFile").value = "";
      $("botAvatarPreview").textContent = botInitial({ name: $("botName").value || "Ф" });
    };
    $("botName").oninput = () => {
      if (!pendingBotAvatar && ($("botAvatarPreview").querySelector("img") == null)) {
        $("botAvatarPreview").textContent = botInitial({ name: $("botName").value || "Ф" });
      }
    };
    $("newModelBtn").onclick = () => openModelModal(null);
    $("newModelSideBtn").onclick = () => openModelModal(null);
    $("modelCancelBtn").onclick = () => $("modelModal").classList.remove("on");
    $("modelSaveBtn").onclick = saveModel;
    $("memSaveBtn").onclick = saveMemory;
    $("sendBtn").onclick = send;
    $("stopBtn").onclick = () => { if (sendAbort) sendAbort.abort(); };
    $("retryBtn").onclick = () => {
      if (!lastFailedText) return;
      $("input").value = lastFailedText;
      send();
    };
    $("attachBtn").onclick = () => $("file").click();
    $("file").onchange = pickImg;
    $("micBtn").onclick = startVoice;
    $("input").oninput = function () { grow(this); };
    $("input").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
    $("modelPill").onclick = (e) => { e.stopPropagation(); $("modelMenu").classList.toggle("on"); };
    $("openSideBtn").onclick = openSidebar;
    $("openInspBtn").onclick = openInspector;
    $("closeInspBtn").onclick = closeDrawers;
    $("drawerBack").onclick = closeDrawers;
    $("taskSummary").onclick = () => { openInspector(); };
    $("healthBadge").onclick = checkHealth;
    $("taskTabs").onclick = (e) => {
      const btn = e.target.closest("[data-tab]");
      if (!btn) return;
      taskTab = btn.getAttribute("data-tab");
      [...$("taskTabs").children].forEach((x) => x.classList.toggle("on", x === btn));
      renderTasks();
    };
    document.querySelectorAll("[data-quick]").forEach((btn) => {
      btn.onclick = () => { $("input").value = btn.getAttribute("data-quick"); send(); };
    });
    document.querySelectorAll("[data-search-chip]").forEach((btn) => {
      btn.onclick = () => {
        $("input").value = "Найди в интернете: ";
        $("input").focus();
        grow($("input"));
      };
    });
    $("chatList").onclick = (e) => {
      const del = e.target.closest("[data-del-chat]");
      if (del) { e.stopPropagation(); deleteChat(del.getAttribute("data-del-chat")); return; }
      const item = e.target.closest("[data-chat]");
      if (item) openChat(item.getAttribute("data-chat"));
    };
    $("botList").onclick = (e) => {
      const edit = e.target.closest("[data-edit-bot]");
      if (edit) { e.stopPropagation(); const b = bots.find((x) => x.bot_id === edit.getAttribute("data-edit-bot")); openBotModal(b); return; }
      const del = e.target.closest("[data-del-bot]");
      if (del) { e.stopPropagation(); deleteBot(del.getAttribute("data-del-bot")); return; }
      const item = e.target.closest("[data-bot]");
      if (item) selectBot(item.getAttribute("data-bot"));
    };
    $("modelSideList").onclick = (e) => {
      const item = e.target.closest("[data-pick-model]");
      if (item) selectModel(item.getAttribute("data-pick-model"));
    };
    $("modelGallery").onclick = (e) => {
      const edit = e.target.closest("[data-edit-model]");
      if (edit) { e.stopPropagation(); openModelModal(models.find((m) => m.id === edit.getAttribute("data-edit-model"))); return; }
      const ref = e.target.closest("[data-ref-model]");
      if (ref) { e.stopPropagation(); uploadRefFor(ref.getAttribute("data-ref-model")); return; }
      const del = e.target.closest("[data-del-model]");
      if (del) { e.stopPropagation(); deleteModel(del.getAttribute("data-del-model")); return; }
      const card = e.target.closest("[data-pick-model]");
      if (card) selectModel(card.getAttribute("data-pick-model"));
    };
    $("modelMenu").onclick = (e) => {
      const chatBtn = e.target.closest("[data-pick-chat]");
      if (chatBtn) {
        currentChatModel = chatBtn.getAttribute("data-pick-chat") || "";
        $("modelMenu").classList.remove("on");
        renderModels();
        return;
      }
      const btn = e.target.closest("[data-pick-model]");
      if (btn) selectModel(btn.getAttribute("data-pick-model"));
    };
    $("memoryList").onclick = (e) => {
      const btn = e.target.closest("[data-del-mem]");
      if (btn) deleteMemory(btn.getAttribute("data-del-mem"));
    };
    $("taskList").onclick = (e) => {
      const item = e.target.closest("[data-task]");
      if (item) showTask(item.getAttribute("data-task"));
    };
    $("taskViewerClose").onclick = () => closeTaskViewer();
    $("taskViewer").onclick = (e) => {
      if (e.target === $("taskViewer")) closeTaskViewer();
    };
    $("taskViewerDownload").onclick = () => downloadImageSrc(taskViewerSrc);
    $("taskViewerEdit").onclick = () => {
      const src = taskViewerSrc;
      closeTaskViewer();
      closeDrawers();
      startPhotoEdit(src);
    };
    $("taskViewerOpenChat").onclick = () => {
      const sid = taskViewerSessionId;
      closeTaskViewer();
      if (sid) openChat(sid);
    };
    document.addEventListener("click", () => {
      $("userMenu").classList.remove("on");
      $("modelMenu").classList.remove("on");
    });
    window.addEventListener("online", () => { reconnectStudio(); });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) reconnectStudio();
    });
    $("userCard").addEventListener("click", (e) => e.stopPropagation());
    $("modelPill").parentElement.addEventListener("click", (e) => e.stopPropagation());
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && $("taskViewer").classList.contains("on")) {
        e.preventDefault();
        closeTaskViewer();
        return;
      }
      if (e.ctrlKey && e.altKey && e.shiftKey && (e.key === "Tab" || e.code === "Tab" || (e.key || "").toLowerCase() === "a")) {
        e.preventDefault(); location.href = "admin.html";
      }
    });
  }

  bind();
  if (token()) afterAuth();
  else { showGate(true); renderChats(); }
})();
