/* wheel-nav.js — 滚轮 / 触控板上下翻页
 *
 * 用法：在 deck 的 index.html 末尾、runtime.js 之后加
 *     <script src="../wheel-nav.js"></script>
 *
 * 为什么要单独一层：runtime.js 只处理键盘和触摸手势，没有 wheel。
 * 这里不直接调 runtime 的内部函数（它不在闭包外），而是派发一个合成的
 * ArrowRight / ArrowLeft keydown，走的还是它原本的导航路径。
 *
 * 两种输入分开处理：
 *   - 鼠标滚轮：一格 deltaY 通常 ≥ 100，当成一次「离散」翻页，200ms 冷却
 *   - 触控板：一次滑动会产生几十个小 delta，用「一次手势只翻一页」的模型，
 *     手指停下 150ms 才算手势结束，避免惯性滑行连翻好几页
 */
(function () {
  if (window.__wheelNavInit) return;
  if (/[?&]preview=/.test(location.search)) return;
  window.__wheelNavInit = true;

  var DISCRETE = 40;      // 单个事件超过这个量，认为是鼠标滚轮
  var THRESHOLD = 60;     // 触控板累积到这个量才翻页
  var COOLDOWN = 200;     // 两次翻页之间至少间隔
  var IDLE = 150;         // 这么久没有 wheel 事件 = 手势结束

  var acc = 0;
  var lastNav = 0;
  var navInGesture = false;
  var idleTimer = null;

  function overlayOpen() {
    return !!document.querySelector('.overview.open, .notes-overlay.open');
  }

  function press(key) {
    document.dispatchEvent(new KeyboardEvent('keydown', { key: key, bubbles: true }));
  }

  function turn(dir) {
    var now = Date.now();
    if (now - lastNav < COOLDOWN) return false;
    lastNav = now;
    press(dir > 0 ? 'ArrowRight' : 'ArrowLeft');
    return true;
  }

  window.addEventListener('wheel', function (e) {
    if (e.ctrlKey || e.metaKey) return;          // 触控板捏合缩放，别抢
    if (overlayOpen()) return;                    // 总览 / 笔记面板开着时不翻页
    if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;  // 横向滚动不管

    var d = e.deltaY;
    if (e.deltaMode === 1) d *= 16;              // 按行
    else if (e.deltaMode === 2) d *= 400;        // 按页

    if (idleTimer) clearTimeout(idleTimer);
    idleTimer = setTimeout(function () {
      acc = 0;
      navInGesture = false;
    }, IDLE);

    if (Math.abs(d) >= DISCRETE) {
      // 鼠标滚轮：一格一页
      acc = 0;
      if (turn(d)) e.preventDefault();
      return;
    }

    // 触控板：一次手势只翻一页
    if (navInGesture) return;
    acc += d;
    if (Math.abs(acc) >= THRESHOLD) {
      acc = 0;
      if (turn(d)) {
        navInGesture = true;
        e.preventDefault();
      }
    }
  }, { passive: false });
})();
