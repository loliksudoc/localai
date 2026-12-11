(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const thread = $("thread");
  const composer = $("composer");
  const promptField = $("prompt");
  const sendButton = $("send");
  const stopButton = $("stop");
  const statusLine = $("status");
  const gate = $("gate");
  const authPanel = $("authPanel");
  const conversation = $("conversation");
  const memoryPanel = $("memory");
  const factsList = $("factsList");
  const mark = $("markFoot");

  const state = { history: [], busy: false, controller: null, user: null, facts: [] };

  const setStatus = (text) => { statusLine.textContent = text; };

  const setBusy = (value) => {
    state.busy = value;
    sendButton.disabled = value;
    stopButton.hidden = !value;
    promptField.disabled = value;
    mark.classList.toggle("live", value);
  };

  const describeError = (code) => ({
    too_fast: "Слишком часто. Подождите несколько секунд.",
    daily_limit: "Дневной лимит запросов исчерпан.",
    already_generating: "Дождитесь конца текущего ответа.",
    busy: "Сервер занят. Попробуйте через минуту.",
    locked: "Сессия истекла. Войдите заново.",
    timeout: "Ответ не пришёл за отведённое время.",
    generation_failed: "Не удалось сгенерировать ответ.",
    invalid_request: "Сообщение не прошло проверку.",
    bad_credentials: "Никнейм или пароль не подходят.",
    unauthorised: "Нужно войти в аккаунт.",
    bad_audio: "Этот формат записи не поддерживается.",
    empty_audio: "Запись оказалась пустой.",
    payload_too_large: "Запись слишком длинная.",
    audio_too_long: "Запись слишком длинная.",
    voice_unavailable: "Распознавание речи на сервере не установлено.",
    voice_disabled: "Голосовой ввод выключен.",
    transcription_failed: "Не удалось расшифровать запись.",
  }[code] || "Что-то пошло не так.");

  const api = async (path, body) => {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await response.json().catch(() => ({}));
    return { ok: response.ok, data };
  };

  const addTurn = (role, text) => {
    const turn = document.createElement("div");
    turn.className = role === "user" ? "turn from-user" : "turn from-model";

    const who = document.createElement("div");
    who.className = "who";
    who.textContent = role === "user" ? (state.user ? state.user.nickname : "Вы") : "Модель";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    const meta = document.createElement("div");
    meta.className = "meta";

    turn.append(who, bubble, meta);
    thread.append(turn);
    thread.scrollTop = thread.scrollHeight;
    $("starters").hidden = true;
    return { bubble, meta };
  };

  const sourceNote = (found) => {
    const note = document.createElement("span");
    note.className = "source";
    note.append(document.createTextNode("Из статьи: "));
    if (/^https?:\/\//.test(found.url || "")) {
      const link = document.createElement("a");
      link.href = found.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = found.title;
      note.append(link);
    } else {
      note.append(document.createTextNode(found.title));
    }
    note.append(document.createTextNode(" — не сочинено моделью"));
    return note;
  };

  const renderFacts = () => {
    factsList.replaceChildren();
    if (!state.facts.length) {
      const empty = document.createElement("li");
      empty.className = "muted";
      empty.textContent = "Пусто. Расскажите о себе в разговоре.";
      factsList.append(empty);
      return;
    }
    state.facts.forEach((fact, index) => {
      const item = document.createElement("li");
      const text = document.createElement("span");
      text.textContent = fact;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "quiet tiny";
      remove.textContent = "Убрать";
      remove.addEventListener("click", async () => {
        const next = state.facts.filter((_, i) => i !== index);
        const { ok, data } = await api("/api/memory", { facts: next });
        if (ok) {
          state.facts = data.facts;
          renderFacts();
        }
      });
      item.append(text, remove);
      factsList.append(item);
    });
  };

  const renderReadout = (info) => {
    const container = $("readout");
    container.replaceChildren();
    [["параметров", (info.parameters / 1e6).toFixed(1) + " млн"],
     ["слоёв", info.layers],
     ["контекст", info.context]].forEach(([label, value]) => {
      const group = document.createElement("div");
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = String(value);
      group.append(dt, dd);
      container.append(group);
    });
  };

  const showChat = () => {
    gate.hidden = true;
    authPanel.hidden = true;
    conversation.hidden = false;
    promptField.focus();
  };

  const applyInfo = (info) => {
    renderReadout(info);
    if (info.voice_seconds) voice.limit = info.voice_seconds;
    micButton.hidden = !(info.voice && canRecord());

    if (info.locked) {
      gate.hidden = false;
      authPanel.hidden = true;
      conversation.hidden = true;
      return;
    }

    state.user = info.user;
    $("account").hidden = !info.user;
    if (info.user) {
      $("whoAmI").textContent = info.user.nickname;
      state.facts = info.facts || [];
      renderFacts();
      if (info.history && info.history.length && !state.history.length) {
        state.history = info.history;
        info.history.forEach((item) => addTurn(item.role, item.content));
      }
      showChat();
    } else if (conversation.hidden && authPanel.hidden) {
      authPanel.hidden = false;
    }
  };

  async function loadInfo() {
    try {
      const response = await fetch("/api/info", { headers: { Accept: "application/json" } });
      if (response.ok) applyInfo(await response.json());
    } catch {
      setStatus("Нет связи с сервером");
    }
  }

  $("gateForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const error = $("gateError");
    error.hidden = true;
    const { ok, data } = await api("/api/unlock", { code: $("code").value });
    if (ok) {
      $("code").value = "";
      gate.hidden = true;
      authPanel.hidden = false;
      loadInfo();
      return;
    }
    error.textContent = data.error === "invalid_code" ? "Код не подходит." : describeError(data.error);
    error.hidden = false;
  });

  $("skipAuth").addEventListener("click", () => {
    showChat();
    setStatus("Без аккаунта — модель ничего не запомнит");
  });

  $("authForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const error = $("authError");
    error.hidden = true;
    const { ok, data } = await api("/api/login", {
      nickname: $("nickname").value,
      password: $("password").value,
    });
    if (ok) {
      $("password").value = "";
      await loadInfo();
      showChat();
      setStatus("Вы вошли как " + data.nickname);
      return;
    }
    error.textContent = describeError(data.error);
    error.hidden = false;
  });

  $("logout").addEventListener("click", async () => {
    await api("/api/logout");
    state.user = null;
    state.history = [];
    state.facts = [];
    thread.querySelectorAll(".turn").forEach((node) => node.remove());
    $("account").hidden = true;
    memoryPanel.hidden = true;
    conversation.hidden = true;
    authPanel.hidden = false;
    setStatus("Вы вышли");
  });

  $("memoryToggle").addEventListener("click", () => {
    memoryPanel.hidden = !memoryPanel.hidden;
  });

  $("factForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const field = $("factInput");
    const value = field.value.trim();
    if (!value) return;
    const { ok, data } = await api("/api/memory", { facts: state.facts.concat(value) });
    if (ok) {
      state.facts = data.facts;
      field.value = "";
      renderFacts();
    }
  });

  $("forget").addEventListener("click", async () => {
    const { ok, data } = await api("/api/forget");
    if (ok) {
      state.facts = data.facts;
      state.history = [];
      thread.querySelectorAll(".turn").forEach((node) => node.remove());
      renderFacts();
      setStatus("Память очищена");
    }
  });

  composer.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.busy) return;

    const text = promptField.value.trim();
    if (!text) return;

    promptField.value = "";
    promptField.style.height = "auto";
    addTurn("user", text);
    state.history.push({ role: "user", content: text });

    const { bubble, meta } = addTurn("assistant", "");
    const caret = document.createElement("span");
    caret.className = "caret";
    bubble.append(caret);

    setBusy(true);
    setStatus("Модель отвечает");

    const started = performance.now();
    let answer = "";
    let tokens = 0;
    let found = null;
    state.controller = new AbortController();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: state.history.slice(-12),
          temperature: 0.7,
          top_p: 0.9,
          max_new_tokens: 256,
        }),
        signal: state.controller.signal,
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        caret.remove();
        bubble.textContent = describeError(data.error);
        setStatus("Запрос отклонён");
        setBusy(false);
        state.history.pop();
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split("\n\n");
        buffer = chunks.pop();

        for (const chunk of chunks) {
          if (!chunk.startsWith("data: ")) continue;
          let event;
          try {
            event = JSON.parse(chunk.slice(6));
          } catch {
            continue;
          }
          if (event.type === "token") {
            answer += event.text;
            tokens += 1;
            bubble.textContent = answer.replace(/^\s+/, "");
            bubble.append(caret);
            thread.scrollTop = thread.scrollHeight;
          } else if (event.type === "done" && event.found) {
            found = event.found;
          } else if (event.type === "error") {
            bubble.textContent = describeError(event.reason);
          }
        }
      }

      answer = answer.replace(/^\s+/, "");
      if (answer) {
        state.history.push({ role: "assistant", content: answer });
        if (found) {
          meta.replaceChildren(sourceNote(found));
        } else {
          meta.textContent = tokens + " фрагментов за " + ((performance.now() - started) / 1000).toFixed(1) + " с";
        }
        requestAnimationFrame(() => { thread.scrollTop = thread.scrollHeight; });
      } else if (!bubble.textContent) {
        bubble.textContent = "Ответ пустой.";
      }
      setStatus("Готово");
      if (state.user) loadInfo();
    } catch (error) {
      if (error.name === "AbortError") {
        setStatus("Остановлено");
        if (answer) state.history.push({ role: "assistant", content: answer });
      } else {
        bubble.textContent = "Соединение прервалось.";
        setStatus("Ошибка связи");
        state.history.pop();
      }
    } finally {
      caret.remove();
      state.controller = null;
      setBusy(false);
    }
  });

  stopButton.addEventListener("click", () => state.controller?.abort());

  $("reset").addEventListener("click", () => {
    if (state.busy) return;
    state.history = [];
    thread.querySelectorAll(".turn").forEach((node) => node.remove());
    $("starters").hidden = false;
    setStatus("Диалог очищен");
  });

  promptField.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  promptField.addEventListener("input", () => {
    promptField.style.height = "auto";
    promptField.style.height = Math.min(promptField.scrollHeight, 170) + "px";
  });

  const micButton = $("mic");
  const recorder = $("recorder");
  const actions = $("composerActions");
  const recTime = $("recTime");
  const levelBox = $("level");
  const BARS = 14;
  const voice = {
    recorder: null, stream: null, audio: null, analyser: null,
    chunks: [], frame: 0, ticker: 0, started: 0, cancelled: false, limit: 60,
  };

  for (let i = 0; i < BARS; i += 1) levelBox.appendChild(document.createElement("i"));
  const bars = Array.from(levelBox.children);

  const pickMime = () => {
    const wanted = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
    return wanted.find((type) => window.MediaRecorder?.isTypeSupported?.(type)) || "";
  };

  const canRecord = () => Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);

  const clock = () => {
    const seconds = Math.floor((Date.now() - voice.started) / 1000);
    recTime.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    if (seconds >= voice.limit) finishRecording();
  };

  const drawLevel = () => {
    if (!voice.analyser) return;
    const data = new Uint8Array(voice.analyser.frequencyBinCount);
    voice.analyser.getByteTimeDomainData(data);
    const step = Math.floor(data.length / BARS);
    bars.forEach((bar, index) => {
      let peak = 0;
      for (let i = index * step; i < (index + 1) * step; i += 1) {
        peak = Math.max(peak, Math.abs(data[i] - 128));
      }
      const height = Math.min(22, 3 + Math.round((peak / 42) * 19));
      bar.style.height = `${height}px`;
      bar.classList.toggle("hot", height > 9);
    });
    voice.frame = requestAnimationFrame(drawLevel);
  };

  const releaseMic = () => {
    cancelAnimationFrame(voice.frame);
    clearInterval(voice.ticker);
    voice.stream?.getTracks().forEach((track) => track.stop());
    voice.audio?.close().catch(() => {});
    voice.stream = null;
    voice.audio = null;
    voice.analyser = null;
    bars.forEach((bar) => { bar.style.height = "3px"; bar.classList.remove("hot"); });
  };

  const showRecorder = (on) => {
    recorder.hidden = !on;
    actions.hidden = on;
    composer.classList.toggle("recording", on);
  };

  async function startRecording() {
    if (state.busy || voice.recorder) return;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (error) {
      setStatus(error && error.name === "NotAllowedError"
        ? "Доступ к микрофону не разрешён"
        : "Микрофон не найден");
      return;
    }

    const mime = pickMime();
    try {
      voice.recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    } catch {
      stream.getTracks().forEach((track) => track.stop());
      setStatus("Браузер не умеет записывать звук");
      return;
    }

    voice.stream = stream;
    voice.chunks = [];
    voice.cancelled = false;
    voice.started = Date.now();

    try {
      voice.audio = new (window.AudioContext || window.webkitAudioContext)();
      voice.analyser = voice.audio.createAnalyser();
      voice.analyser.fftSize = 1024;
      voice.audio.createMediaStreamSource(stream).connect(voice.analyser);
      drawLevel();
    } catch {
      voice.analyser = null;
    }

    voice.recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size) voice.chunks.push(event.data);
    });
    voice.recorder.addEventListener("stop", () => sendRecording(mime));
    voice.recorder.start();

    recTime.textContent = "0:00";
    recorder.classList.remove("working");
    showRecorder(true);
    voice.ticker = setInterval(clock, 250);
    setStatus("Идёт запись");
  }

  const finishRecording = () => {
    if (voice.recorder && voice.recorder.state !== "inactive") voice.recorder.stop();
  };

  const cancelRecording = () => {
    voice.cancelled = true;
    finishRecording();
  };

  async function sendRecording(mime) {
    const blob = new Blob(voice.chunks, { type: mime || "audio/webm" });
    voice.recorder = null;
    releaseMic();

    if (voice.cancelled) {
      showRecorder(false);
      setStatus("Запись отменена");
      return;
    }
    if (blob.size < 1200) {
      showRecorder(false);
      setStatus("Слишком короткая запись");
      return;
    }

    recorder.classList.add("working");
    recTime.textContent = "расшифровка";
    setStatus("Расшифровываю запись");
    try {
      const response = await fetch("/api/transcribe", {
        method: "POST",
        headers: { "Content-Type": (mime || "audio/webm").split(";")[0] },
        body: blob,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setStatus(describeError(data.error));
        return;
      }
      const text = (data.text || "").trim();
      if (!text) {
        setStatus("Речь не распознана");
        return;
      }
      promptField.value = promptField.value.trim()
        ? `${promptField.value.trim()} ${text}`
        : text;
      promptField.dispatchEvent(new Event("input"));
      promptField.focus();
      setStatus(`Распознано за ${data.seconds} с — проверьте текст`);
    } catch {
      setStatus("Не удалось отправить запись");
    } finally {
      recorder.classList.remove("working");
      showRecorder(false);
    }
  }

  Array.from($("starters").children).forEach((item, index) => {
    const button = item.firstElementChild;
    button.style.setProperty("--i", index);
    button.addEventListener("click", () => {
      if (state.busy) return;
      promptField.value = button.textContent;
      promptField.dispatchEvent(new Event("input"));
      composer.requestSubmit();
    });
  });

  micButton.addEventListener("click", startRecording);
  $("recStop").addEventListener("click", finishRecording);
  $("recCancel").addEventListener("click", cancelRecording);

  loadInfo();
})();
