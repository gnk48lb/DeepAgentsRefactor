"use strict";

(function () {
  var loadingView = document.getElementById("loading-view");
  var loginView = document.getElementById("login-view");
  var meView = document.getElementById("me-view");
  var loginForm = document.getElementById("login-form");
  var codeInput = document.getElementById("code-input");
  var loginBtn = document.getElementById("login-btn");
  var loginError = document.getElementById("login-error");
  var roleText = document.getElementById("role-text");
  var logoutBtn = document.getElementById("logout-btn");
  var meError = document.getElementById("me-error");

  // TEMPORARY: Step 2 SSE smoke start（真机过 Cloudflare Tunnel 验收后整块删除）
  var sseStateEl = document.getElementById("sse-state");
  var sseElapsedEl = document.getElementById("sse-elapsed");
  var sseLastNEl = document.getElementById("sse-last-n");
  var sseStartBtn = document.getElementById("sse-start-btn");
  var sseStopBtn = document.getElementById("sse-stop-btn");
  var sseLogEl = document.getElementById("sse-log");
  var sseSource = null;
  var sseTimer = null;
  var sseStartedAt = 0;
  var sseLogs = [];

  function sseElapsedSeconds() {
    if (!sseStartedAt) {
      return 0;
    }
    return Math.floor((Date.now() - sseStartedAt) / 1000);
  }

  function appendSseLog(line) {
    sseLogs.push("[+" + sseElapsedSeconds() + "s] " + line);
    if (sseLogs.length > 20) {
      sseLogs = sseLogs.slice(sseLogs.length - 20);
    }
    sseLogEl.textContent = sseLogs.join("\n");
  }

  function stopSseSmoke(stateLabel) {
    if (sseSource) {
      sseSource.close();
      sseSource = null;
    }
    if (sseTimer) {
      clearInterval(sseTimer);
      sseTimer = null;
    }
    sseStartBtn.disabled = false;
    sseStopBtn.disabled = true;
    sseStateEl.textContent = stateLabel || "已停止";
  }

  function startSseSmoke() {
    stopSseSmoke("连接中…");
    sseLogs = [];
    sseLogEl.textContent = "";
    sseLastNEl.textContent = "-";
    sseElapsedEl.textContent = "0";
    sseStartedAt = Date.now();
    sseStartBtn.disabled = true;
    sseStopBtn.disabled = false;
    sseStateEl.textContent = "连接中…";
    appendSseLog("connecting /api/sse-smoke");

    sseTimer = setInterval(function () {
      sseElapsedEl.textContent = String(sseElapsedSeconds());
    }, 1000);

    var es = new EventSource("/api/sse-smoke");
    sseSource = es;

    es.addEventListener("open", function () {
      sseStateEl.textContent = "已连接";
      appendSseLog("open");
    });

    es.addEventListener("tick", function (event) {
      var nText = "?";
      try {
        var parsed = JSON.parse(event.data);
        if (parsed && typeof parsed.n !== "undefined") {
          nText = String(parsed.n);
        }
      } catch (_err) {
        nText = "?";
      }
      sseLastNEl.textContent = nText;
      appendSseLog("tick n=" + nText + " (id=" + (event.lastEventId || "-") + ")");
    });

    es.addEventListener("error", function () {
      if (es.readyState === EventSource.CONNECTING) {
        sseStateEl.textContent = "重连中…";
        appendSseLog("error -> reconnecting");
      } else {
        stopSseSmoke("已断开");
        appendSseLog("closed");
      }
    });
  }

  sseStartBtn.addEventListener("click", startSseSmoke);
  sseStopBtn.addEventListener("click", function () {
    stopSseSmoke("已停止");
    appendSseLog("stopped by user");
  });
  // TEMPORARY: Step 2 SSE smoke end

  function setError(el, message) {
    if (!message) {
      el.textContent = "";
      el.hidden = true;
      return;
    }
    el.textContent = message;
    el.hidden = false;
  }

  function showView(view) {
    loadingView.hidden = view !== "loading";
    loginView.hidden = view !== "login";
    meView.hidden = view !== "me";
  }

  function roleLabel(role) {
    if (role === "owner") {
      return "管理员";
    }
    if (role === "member") {
      return "成员";
    }
    return "未知";
  }

  function showMe(role) {
    roleText.textContent = roleLabel(role);
    setError(loginError, "");
    setError(meError, "");
    showView("me");
  }

  function showLogin(message) {
    // TEMPORARY: Step 2 SSE smoke
    stopSseSmoke("未连接");
    setError(meError, "");
    setError(loginError, message || "");
    showView("login");
  }

  function checkSession() {
    fetch("/api/me", {
      method: "GET",
      credentials: "same-origin",
      cache: "no-store",
    })
      .then(function (resp) {
        if (resp.status === 200) {
          return resp.json().then(function (data) {
            showMe(data.role);
          });
        }
        if (resp.status === 403) {
          showLogin("当前账号无法使用网页入口。");
          return;
        }
        showLogin("");
      })
      .catch(function () {
        showLogin("网络异常，请稍后刷新重试。");
      });
  }

  loginForm.addEventListener("submit", function (event) {
    event.preventDefault();
    var code = codeInput.value.trim();
    if (!code) {
      setError(loginError, "请输入登录码。");
      return;
    }
    loginBtn.disabled = true;
    setError(loginError, "");
    fetch("/api/login", {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: code }),
    })
      .then(function (resp) {
        if (resp.status === 200) {
          codeInput.value = "";
          return resp.json().then(function (data) {
            showMe(data.role);
          });
        }
        if (resp.status === 429) {
          setError(loginError, "尝试过于频繁，请稍后再试。");
          return;
        }
        if (resp.status === 403) {
          setError(loginError, "请求校验未通过，请确认使用 HTTPS 并刷新页面重试。");
          return;
        }
        setError(loginError, "登录码无效或已过期，请在 QQ 重新发送 /web 获取。");
      })
      .catch(function () {
        setError(loginError, "网络异常，请稍后重试。");
      })
      .finally(function () {
        loginBtn.disabled = false;
      });
  });

  logoutBtn.addEventListener("click", function () {
    logoutBtn.disabled = true;
    setError(meError, "");
    fetch("/api/logout", {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    })
      .then(function (resp) {
        if (resp.status === 200) {
          codeInput.value = "";
          showLogin("");
          return;
        }
        setError(meError, "退出失败，请稍后重试。");
      })
      .catch(function () {
        setError(meError, "网络异常，请稍后重试。");
      })
      .finally(function () {
        logoutBtn.disabled = false;
      });
  });

  checkSession();
})();
