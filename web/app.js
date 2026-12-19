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
