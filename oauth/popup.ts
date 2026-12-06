import { isTrustedOrigin } from '../auth/token.js';
import type { Profile } from './config.js';

export function resolveTrustedPopupOrigin(origin?: string | null): string {
  if (typeof origin === 'string') {
    const trimmed = origin.trim();
    if (isTrustedOrigin(trimmed)) return trimmed;
  }
  return 'https://app.rawchunks.space';
}

export function safeScriptJson(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

function renderPopupPage(title: string, statusHtml: string, script: string): string {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${title}</title>
  <style>
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background: #06060a;
      color: #f4f4f6;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      text-align: center;
      padding: 24px;
    }
    .card {
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.03);
      padding: 24px 28px;
      max-width: 360px;
    }
    .brand {
      font-size: 13px;
      letter-spacing: 0.18em;
      color: #00f5d4;
      margin-bottom: 10px;
      font-weight: 700;
    }
    .status {
      font-size: 12px;
      line-height: 1.5;
      color: rgba(255, 255, 255, 0.8);
      word-break: break-word;
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="brand">RAWCHUNKS</div>
    ${statusHtml}
  </div>
  <script>
${script}
  </script>
</body>
</html>`;
}

export function renderPopupResultHtml(params: {
  success: boolean;
  authResult?: any;
  socialProfile?: Profile;
  errorString?: string;
  targetOrigin?: string | null;
}): string {
  const payloadJson = safeScriptJson({
    source: 'rawchunks-oauth',
    eventType: params.success ? 'oauthSuccessResult' : 'oauthFailureResult',
    authResult: params.authResult,
    socialProfile: params.socialProfile,
    errorString: params.errorString,
  });
  const targetOriginJson = safeScriptJson(resolveTrustedPopupOrigin(params.targetOrigin));
  const statusText = params.success
    ? 'CONNECTED TO RAWCHUNKS'
    : `AUTHENTICATION FAILED: ${params.errorString}`;
  const escapedStatus = statusText.replace(/</g, '&lt;').replace(/>/g, '&gt;');

  return renderPopupPage(
    'RawChunks Authentication',
    `<div class="status">${escapedStatus}</div>`,
    `    (function () {
      var payload = ${payloadJson};
      var targetOrigin = ${targetOriginJson};
      try {
        if (window.opener && !window.opener.closed) {
          window.opener.postMessage(payload, targetOrigin);
        }
      } catch (e) {}
      setTimeout(function () {
        try { window.close(); } catch (e) {}
      }, 150);
    })();`,
  );
}

export function renderTelegramCallbackHtml(state: string, targetOrigin?: string | null): string {
  const safeState = safeScriptJson(state);
  const targetOriginJson = safeScriptJson(resolveTrustedPopupOrigin(targetOrigin));

  return renderPopupPage(
    'RawChunks Telegram Authentication',
    '<div class="status" id="status">VERIFYING TELEGRAM ACCOUNT...</div>',
    `    (function () {
      var state = ${safeState};
      var targetOrigin = ${targetOriginJson};
      var hash = window.location.hash || "";
      var match = hash.match(/[#?&]tgAuthResult=([A-Za-z0-9\\-_=]+)/);
      var tgAuthResult = match ? match[1] : null;
      if (!tgAuthResult) {
        var params = new URLSearchParams(window.location.search);
        if (params.get("id") && params.get("hash")) {
          var obj = {};
          params.forEach(function (v, k) {
            if (k !== "state") obj[k] = v;
          });
          tgAuthResult = obj;
        }
      }
      if (!tgAuthResult) {
        if (window.opener && !window.opener.closed) {
          window.opener.postMessage({
            source: "rawchunks-oauth",
            eventType: "oauthFailureResult",
            errorString: "Telegram authentication cancelled"
          }, targetOrigin);
        }
        setTimeout(function () { window.close(); }, 200);
        return;
      }
      fetch("/api/oauth/telegram/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ state: state, tgAuthResult: tgAuthResult })
      })
        .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, data: d }; }); })
        .then(function (res) {
          if (!res.ok) throw new Error(res.data.error || "Telegram verification failed");
          if (window.opener && !window.opener.closed) {
            window.opener.postMessage({
              source: "rawchunks-oauth",
              eventType: "oauthSuccessResult",
              authResult: res.data.authResult,
              socialProfile: res.data.socialProfile
            }, targetOrigin);
          }
          document.getElementById("status").textContent = "CONNECTED TO RAWCHUNKS";
          setTimeout(function () { window.close(); }, 150);
        })
        .catch(function (err) {
          var msg = err && err.message ? err.message : "Telegram verification failed";
          document.getElementById("status").textContent = msg;
          if (window.opener && !window.opener.closed) {
            window.opener.postMessage({
              source: "rawchunks-oauth",
              eventType: "oauthFailureResult",
              errorString: msg
            }, targetOrigin);
          }
          setTimeout(function () { window.close(); }, 1200);
        });
    })();`,
  );
}
