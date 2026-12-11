(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const form = $("signupForm");
  const error = $("error");
  const done = $("done");
  const submit = $("submit");

  const describeError = (code) => ({
    nickname_taken: "Этот никнейм уже занят.",
    bad_nickname: "В никнейме есть недопустимые знаки.",
    bad_invite: "Код приглашения не подходит.",
    registration_closed: "Регистрация закрыта.",
    too_fast: "Слишком часто. Подождите несколько секунд.",
    daily_limit: "Дневной лимит попыток исчерпан.",
    invalid_request: "Проверьте никнейм и пароль.",
  }[code] || "Создать аккаунт не удалось.");

  const show = (node, text) => {
    error.hidden = true;
    done.hidden = true;
    node.textContent = text;
    node.hidden = false;
  };

  const renderReadout = (info) => {
    const container = $("readout");
    container.replaceChildren();
    [["параметров", (info.parameters / 1e6).toFixed(1) + " млн"],
     ["слоёв", info.layers],
     ["размер словаря", info.vocabulary],
     ["контекст, токенов", info.context]].forEach(([label, value]) => {
      const group = document.createElement("div");
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = String(value);
      group.append(dt, dd);
      container.append(group);
    });
  };

  const applyMode = (mode) => {
    $("inviteField").hidden = mode !== "invite";
    $("invite").required = mode === "invite";
    if (mode === "closed") {
      form.hidden = true;
      show(error, "Новые аккаунты сейчас не создаются. Напишите владельцу сервиса.");
    }
  };

  (async () => {
    try {
      const response = await fetch("/api/info", { headers: { Accept: "application/json" } });
      if (!response.ok) return;
      const info = await response.json();
      renderReadout(info);
      applyMode(info.signup);
      if (info.user) {
        form.hidden = true;
        show(done, "Вы уже вошли как " + info.user.nickname + ".");
      }
    } catch {
      show(error, "Нет связи с сервером.");
    }
  })();

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    error.hidden = true;
    done.hidden = true;

    const nickname = $("nickname").value.trim();
    const password = $("password").value;

    if (password !== $("repeat").value) {
      show(error, "Пароли не совпадают.");
      return;
    }

    submit.disabled = true;
    submit.textContent = "Создаём аккаунт";

    try {
      const response = await fetch("/api/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nickname, password, invite: $("invite").value }),
      });
      const data = await response.json().catch(() => ({}));
      if (response.ok) {
        show(done, "Аккаунт создан. Открываем разговор.");
        window.location.assign("/");
        return;
      }
      show(error, describeError(data.error));
    } catch {
      show(error, "Нет связи с сервером.");
    } finally {
      submit.disabled = false;
      submit.textContent = "Создать аккаунт";
    }
  });
})();
