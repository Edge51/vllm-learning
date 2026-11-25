/* live-reload.js — 静态 deck 的文件变更自动刷新
 *
 * 用法：在 deck 的 index.html 末尾加
 *     <script src="../live-reload.js"></script>
 * （路径按 deck 相对本文件的位置调整）
 *
 * 行为：
 *   - 只在 http(s) 下生效；用 file:// 双击打开时自动跳过（fetch 会被同源策略拦住）
 *   - 每 1.5s 拉一次 index.html 和 style.css，内容指纹变了就 reload
 *   - reload 前 runtime.js 已经把当前页写进 location.hash，所以刷新后停在原页
 *   - 页面在后台标签页时不刷新，切回来时立刻补一次检查
 *   - 演讲者弹窗（window.opener 存在）和 ?preview=N 的预览 iframe 不刷新，避免打断计时器
 *   - 用 sessionStorage 记次数，页面里可用 window.__lrReloads 查看到底刷过几次
 */
(function () {
  if (location.protocol === 'file:') return;
  if (window.__liveReloadInit) return;
  if (window.opener && window.opener !== window) return;
  if (/[?&]preview=/.test(location.search)) return;
  window.__liveReloadInit = true;

  var WATCH = ['./index.html', './style.css'];
  var INTERVAL = 1500;

  var sig = null;
  var busy = false;

  window.__lrReloads = parseInt(sessionStorage.getItem('__lr_reloads') || '0', 10);
  document.documentElement.setAttribute('data-lr-reloads', String(window.__lrReloads));

  function fingerprint(text) {
    var h = 2166136261;
    for (var i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = (h * 16777619) >>> 0;
    }
    return h.toString(16) + ':' + text.length;
  }

  function readAll() {
    var jobs = WATCH.map(function (url, i) {
      return fetch(url + '?__lr=' + Date.now() + '-' + i, { cache: 'no-store' })
        .then(function (r) { return r.ok ? r.text() : null; })
        .then(function (t) { return t === null ? null : fingerprint(t); })
        .catch(function () { return null; });
    });
    return Promise.all(jobs).then(function (parts) {
      if (parts.indexOf(null) !== -1) return null;
      return parts.join('|');
    });
  }

  function tick() {
    if (busy) return;
    if (document.visibilityState !== 'visible') return;
    busy = true;
    readAll().then(function (next) {
      busy = false;
      if (next === null) return;
      if (sig === null) { sig = next; return; }
      if (next !== sig) {
        sig = next;
        sessionStorage.setItem('__lr_reloads', String(window.__lrReloads + 1));
        location.reload();
      }
    });
  }

  document.addEventListener('visibilitychange', function () {
    if (document.visibilityState === 'visible') tick();
  });
  setInterval(tick, INTERVAL);
  tick();
})();
