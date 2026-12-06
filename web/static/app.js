/* web/static/app.js - 本地控制台前端（C-255）
 * 纯原生 JS，无打包器。三大视图 + 小游戏高优接管保护。
 *
 * 接管保护约定（对应 SKILL.md Phase 7）：
 *  - override_active 为真时：暂停 frame / minimap_frame / topology/live 轮询，
 *    居中显示「小游戏高优接管中」卡片，屏蔽断连与"无画面"横幅；
 *  - 每次 await 之后都重新检查接管与生命周期代号（guard），丢弃过期响应；
 *  - override_active 回到 false：自动隐藏卡片并恢复轮询，无需刷新页面。
 */
'use strict';

const $ = (sel) => document.querySelector(sel);
const APP = {
  override: false,
  life: 0,             // 生命周期代号：切接管 / 切视图时 +1，用于丢弃过期响应
  view: 'overview',
  topo: null,
  live: null,
  frameTimer: null,
  liveTimer: null,
  stateTimer: null,
  lastFrameUrl: null,
  miniOpen: false,
  devInit: false,        // C-259：推理设备只初始化一次
  devTouched: false,     // C-259：用户手动改过就不再被轮询覆盖
  stateSeq: 0,           // C-264：pullState 请求序号（防晚到响应覆写）
  winTouched: false,
  playerTouched: false,
  inputTouched: false,
  keysTouched: false,    // C-265：用户改过键位就不被轮询覆盖
  combatInit: false,     // C-263：战斗配置只初始化一次
  combatTouched: false,  // C-263：用户改过就不被轮询覆盖
  jobInit: false,        // C-261：职业只初始化一次
  jobTouched: false,     // C-261：用户手动改过就不再被轮询覆盖
  skills: null,          // C-260：后端技能槽快照
  skillTouched: false,   // C-260：用户改过技能表单就不再被回显覆盖
  lastState: null,       // C-278：最近一次 /api/state 快照（角色下拉联动用）
};

/* ---------------- 基础请求 ---------------- */
async function api(path, opt) {
  const life = APP.life;
  const res = await fetch(path, Object.assign({cache: 'no-store'}, opt || {}));
  if (life !== APP.life) return null;          // 过期响应直接丢弃
  if (APP.override && /\/api\/(frame|minimap_frame|topology\/live)/.test(path)) return null;
  return res;
}

async function cmd(action, params) {
  const life = APP.life;
  const res = await api('/api/command', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: action, params: params || {}}),
  });
  if (!res) return null;
  const data = await res.json().catch(() => ({ok: false, error: '响应解析失败'}));
  if (life !== APP.life) return null;          // await 后再查一次
  if (data && data.ok) APP.stateSeq += 1;      // C-264：写操作后作废在途 pullState
  if (!data.ok) toast(data.error || '操作失败');
  return data;
}

function toast(msg) {
  const box = $('#logBox');
  if (!box) return;
  const line = document.createElement('div');
  line.className = 'ln err';
  line.textContent = '[提示] ' + msg;
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
}

/* ---------------- C-278：角色预设（config ∪ assets/players/） ---------------- */
function escapeAttr(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

/** 把当前选中角色的模板目录 / 模型 / 职业写到下拉框下方（比 title 更可见）。 */
function renderProfileHint(st) {
  const el = $('#playerProfileHint');
  if (!el) return;
  const cur = st.player_profile || 'default';
  const m = (st.player_profile_meta || {})[cur] || {};
  if (!st.player_profiles || !st.player_profiles.length) {
    el.textContent = '未发现角色（assets/players/<角色名>/ 里放 player_nametag.png 即可）';
    return;
  }
  const bits = ['模板 ' + (m.template_dir || 'assets/templates')];
  bits.push(m.model ? '模型 ' + m.model : '模型 = config 默认');
  if (m.job) bits.push('职业 ' + m.job);
  if (m.player_hat_to_feet != null) bits.push('帽底到脚 ' + m.player_hat_to_feet + 'px');
  if (m.template_dir_exists === false) bits.push('⚠ 目录不存在');
  el.textContent = bits.join(' ｜ ');
}

/* ---------------- 视图切换 ---------------- */
document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    APP.view = btn.dataset.view;
    document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('on', b === btn));
    ['overview', 'topology', 'vision'].forEach((v) => {
      const el = document.getElementById('view-' + v);
      if (el) el.classList.toggle('hide', v !== APP.view);
    });
    APP.life += 1;                 // 切视图 → 旧请求作废
    if (APP.view === 'topology') loadTopology();
    if (APP.view === 'vision') drawReach();
    restartTimers();
  });
});

/* ---------------- 接管卡片 ---------------- */
function applyOverride(active, st) {
  const mask = $('#overrideMask');
  if (active === APP.override) {
    if (active) fillOverride(st || {});
    return;
  }
  APP.override = !!active;
  APP.life += 1;                    // 状态翻转 → 丢弃所有在途响应
  if (APP.override) {
    mask.classList.add('on');
    fillOverride(st || {});
    stopLiveTimers();
  } else {
    mask.classList.remove('on');
    restartTimers();
  }
}

function fillOverride(st) {
  $('#ovType').textContent = st.override_game_type || '未知小游戏';
  $('#ovPhase').textContent = st.override_phase || '进行中';
  const t = Number(st.override_started_at || 0);
  $('#ovStart').textContent = t ? new Date(t * 1000).toLocaleTimeString('zh-CN') : '-';
}

/* ---------------- 轮询控制 ---------------- */
function stopLiveTimers() {
  if (APP.frameTimer) { clearInterval(APP.frameTimer); APP.frameTimer = null; }
  if (APP.liveTimer) { clearInterval(APP.liveTimer); APP.liveTimer = null; }
}

function restartTimers() {
  stopLiveTimers();
  if (APP.override) return;                        // 接管中不轮询
  if (APP.view === 'overview') {
    APP.frameTimer = setInterval(pullFrame, 180);
  }
  if (APP.view === 'topology') {
    APP.liveTimer = setInterval(pullLive, 60);     // ≥15Hz
    pullLive();
  }
}

/* ---------------- 状态 ---------------- */
async function pullState() {
  const seq = ++APP.stateSeq;          // C-264：每次拉取递增
  const res = await api('/api/state');
  if (!res || !res.ok) return;
  const st = await res.json();
  if (seq !== APP.stateSeq) return;    // C-264：晚到的旧响应直接丢弃
  if (!st || APP.override) return;
  APP.lastState = st;                  // C-278：下拉联动用最近一次快照
  applyOverride(!!st.override_active, st);

  $('#pillConn').textContent = '连接：正常';
  $('#pillConn').className = 'pill ok';
  $('#pillMap').textContent = '地图：' + (st.map_name || st.map_id || '-');
  $('#pillFps').textContent = '帧率：' + (st.fps ? Number(st.fps).toFixed(1) : '-');
  $('#pillUp').textContent = '已运行：' + fmtTime(st.elapsed || 0);

  APP.lastRunning = !!st.running;      // C-264：热键分支用
  $('#ovRun').textContent = st.paused ? '已暂停'
    : (st.running ? '运行中' : '未运行');
  if ($('#btnPause')) {
    $('#btnPause').textContent = st.paused ? '恢复运行（F9）' : '暂停（F9）';
  }
  $('#ovHunt').textContent = st.hunt_enabled ? '开启' : '关闭';
  $('#ovPlat').textContent = st.platform_id == null ? '-' : '#' + st.platform_id;
  $('#ovPos').textContent = (st.world_x == null) ? '-'
    : '(' + Math.round(st.world_x) + ', ' + Math.round(st.world_y) + ')';
  // C-280：经验三指标（总 / 平均每小时 / 最近 5 分钟实时每小时）
  const fmtInt = (v) => (v == null ? '-' : Math.round(Number(v)).toLocaleString('zh-CN'));
  const fmtHour = (v) => (v == null ? '-' : Math.round(Number(v)).toLocaleString('zh-CN') + ' / 时');
  $('#ovExpH').textContent = fmtHour(st.exp_per_hour);
  if ($('#ovExpTotal')) $('#ovExpTotal').textContent = fmtInt(st.total_exp_gain);
  if ($('#ovExpAvg')) $('#ovExpAvg').textContent = fmtHour(st.avg_exp_per_hour);
  if ($('#ovExpRT')) $('#ovExpRT').textContent = fmtHour(st.realtime_exp_per_hour);
  $('#ovFsm').textContent = st.fsm_state || '-';

  // C-280：遥测健康度（主程序没跑 / 超过 stale_sec 没更新 → 明确标出来）
  const tele = st.telemetry || {};
  const pt = $('#pillTele');
  if (pt) {
    if (!st.running) {
      pt.textContent = '遥测：主程序未运行';
      pt.className = 'pill';
    } else if (tele.ok) {
      pt.textContent = '遥测：实时' + (tele.age != null ? ' · ' + Number(tele.age).toFixed(1) + 's' : '');
      pt.className = 'pill ok';
    } else {
      pt.textContent = '遥测：无数据（回退本地抓屏）';
      pt.className = 'pill warn';
    }
  }
  renderExpHint(st);

  setBar('hp', st.hp); setBar('mp', st.mp); setBar('exp', st.exp);
  if (st.skills) {
    APP.skills = st.skills;
    fillSkillForm();          // C-260：首次拉取即回显当前槽位
  }
  // C-263：战斗配置（挂机模式 / 技能模式 / 攻击方式 / 拟人参数）
  if (!APP.combatTouched) fillCombat(st);
  // C-261：职业下拉（与推理设备同款防覆盖）
  const jobSel = $('#inJob');
  if (jobSel && st.job) {
    if (!APP.jobInit) {
      jobSel.value = st.job;
      APP.jobInit = true;
    } else if (!APP.jobTouched && document.activeElement !== jobSel) {
      jobSel.value = st.job;
    }
  }
  // C-259：首次（或用户未手动改动、未聚焦时）同步后端推理设备
  const devSel = $('#inComputeDevice');
  if (devSel && st.compute_device) {
    if (!APP.devInit) {
      devSel.value = st.compute_device;
      APP.devInit = true;
    } else if (!APP.devTouched && document.activeElement !== devSel) {
      devSel.value = st.compute_device;
    }
  }
  if (st.map_id && !$('#inMap').value) $('#inMap').value = st.map_id;
}

// C-280：EXP 来源与 OCR 健康度（读不到就说读不到，绝不显示 0% 冒充）
function renderExpHint(st) {
  const el = $('#expHint');
  if (!el) return;
  const ocr = (st.telemetry || {}).ocr || {};
  if (!st.running) { el.textContent = 'EXP OCR：主程序未运行'; return; }
  if (!ocr || Object.keys(ocr).length === 0) {
    el.textContent = 'EXP OCR：尚未采样（1Hz 低频线程）';
    return;
  }
  if (!ocr.ok) {
    el.textContent = 'EXP OCR：' + (ocr.reason || '读不到经验条') + '（不影响打怪）';
    return;
  }
  const cur = st.exp_current == null ? '-' : Number(st.exp_current).toLocaleString('zh-CN');
  const pct = st.exp_percent == null ? '-' : Number(st.exp_percent).toFixed(2) + '%';
  el.textContent = 'EXP OCR：' + cur + '（' + pct + '）· 采样 ' + (ocr.samples || 0)
    + ' 次 · ' + (ocr.ocr_ms != null ? Number(ocr.ocr_ms).toFixed(0) + 'ms/次' : '-');
}

function setBar(id, ratio) {
  // C-284：null / 非数值 → 文本显示 '-' 且**保留上一次条宽**。
  // 旧写法会把"读不到(None)"渲染成 0%，误导操作员以为血空了。
  const bar = $('#bar' + cap(id));
  const txt = $('#txt' + cap(id));
  const num = (ratio == null || ratio === '') ? NaN : Number(ratio);
  if (!isFinite(num)) {
    txt.textContent = '-';
    return;                      // 条宽不动：等下一个有效读数再刷新
  }
  const v = Math.max(0, Math.min(1, num));
  bar.style.width = (v * 100).toFixed(1) + '%';
  txt.textContent = (v * 100).toFixed(0) + '%';
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}

/* ---------------- 画面 ---------------- */
async function pullFrame() {
  if (APP.override) return;
  const life = APP.life;
  let res;
  try {
    res = await fetch('/api/frame', {cache: 'no-store'});
  } catch (e) {
    return;                      // 断连不刷横幅
  }
  if (life !== APP.life || APP.override) return;
  if (res.status === 204) {
    if (res.headers.get('X-Override-Active') === '1') return;   // 接管休眠
    return;                                                    // 无变化
  }
  if (res.status === 503) return;                              // 等待首帧，不刷错
  if (!res.ok) return;
  const blob = await res.blob();
  if (life !== APP.life || APP.override) return;               // await 后再查
  const url = URL.createObjectURL(blob);
  const img = $('#frameImg');
  img.src = url;
  img.classList.remove('hide');
  $('#framePh').classList.add('hide');
  if (APP.lastFrameUrl) URL.revokeObjectURL(APP.lastFrameUrl);
  APP.lastFrameUrl = url;
}

/* ---------------- 日志 ---------------- */
async function pullLogs() {
  const res = await api('/api/logs?limit=200');
  if (!res || !res.ok) return;
  const data = await res.json();
  if (APP.override) return;
  const box = $('#logBox');
  if (!box) return;
  box.innerHTML = '';
  const lines = (data.lines || []).concat(data.tail || []);
  lines.slice(-200).forEach((ln) => {
    const div = document.createElement('div');
    div.className = 'ln' + (ln.level === 'error' ? ' err' : '');
    div.innerHTML = '<span class="ts">' + (ln.ts || '') + '</span>' + escapeHtml(ln.text || '');
    box.appendChild(div);
  });
  box.scrollTop = box.scrollHeight;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

/* ---------------- 拓扑 ---------------- */
async function loadTopology() {
  const mapId = ($('#topoMap').value || '').trim();
  const life = APP.life;
  let res;
  try {
    res = await api('/api/topology?map=' + encodeURIComponent(mapId));
  } catch (e) { return; }
  if (!res || !res.ok) return;
  const data = await res.json();
  if (life !== APP.life || APP.override) return;
  APP.topo = data.ok ? data : null;
  $('#topoInfo').textContent = data.ok
    ? (data.name || '未命名') + ' · 平台 ' + data.platforms.length + ' 个 · 绳索 ' + data.ropes.length + ' 条'
    : '该地图暂无数据';
  TOPOVIEW.reset();
  drawTopo();
}

async function pullLive() {
  if (APP.override) return;
  const life = APP.life;
  let res;
  try {
    res = await fetch('/api/topology/live', {cache: 'no-store'});
  } catch (e) { return; }
  if (life !== APP.life || APP.override) return;
  if (!res.ok) return;
  const data = await res.json();
  if (life !== APP.life || APP.override) return;      // await 后再查
  APP.live = data;
  drawLive();
}

const TOPOVIEW = {
  scale: 1, tx: 0, ty: 0, box: null,
  reset() { this.scale = 1; this.tx = 0; this.ty = 0; this.box = null; },
};

function topoBounds() {
  const t = APP.topo;
  if (!t || !t.platforms.length) return {x0: 0, x1: 100, y0: 0, y1: 100};
  const xs = [], ys = [];
  // C-258：优先用 lines 的真实端点（斜坡/台阶都在里面），无 lines 才回退 x_min/x_max/y
  t.platforms.forEach((p) => {
    if (Array.isArray(p.lines) && p.lines.length) {
      p.lines.forEach((l) => { xs.push(l.x1, l.x2); ys.push(l.y1, l.y2); });
    } else {
      xs.push(p.x_min, p.x_max); ys.push(p.y);
    }
  });
  t.ropes.forEach((r) => { xs.push(r.x); ys.push(r.y1, r.y2); });
  const pad = 40;
  return {x0: Math.min.apply(null, xs) - pad, x1: Math.max.apply(null, xs) + pad,
          y0: Math.min.apply(null, ys) - pad, y1: Math.max.apply(null, ys) + pad};
}

function fitBox() {
  if (TOPOVIEW.box) return TOPOVIEW.box;
  const svg = $('#topoSvg');
  const W = svg.clientWidth || 900, H = svg.clientHeight || 460;
  const b = topoBounds();
  const s = Math.min(W / Math.max(1, b.x1 - b.x0), H / Math.max(1, b.y1 - b.y0));
  TOPOVIEW.box = {W: W, H: H, b: b, s: s};
  return TOPOVIEW.box;
}

function px(x) {
  const f = fitBox();
  return (x - f.b.x0) * f.s * TOPOVIEW.scale + TOPOVIEW.tx;
}
function py(y) {
  const f = fitBox();
  return (y - f.b.y0) * f.s * TOPOVIEW.scale + TOPOVIEW.ty;
}

function drawTopo() {
  const svg = $('#topoSvg');
  const f = fitBox();
  svg.setAttribute('viewBox', '0 0 ' + f.W + ' ' + f.H);
  const t = APP.topo;
  let out = '';
  if (!t) { svg.innerHTML = ''; return; }
  t.platforms.forEach((p) => {
    const hasLines = Array.isArray(p.lines) && p.lines.length > 0;
    if (hasLines) {
      // C-258：按真实折线段画（斜坡 y1≠y2 也画出来），圆角端点
      p.lines.forEach((l) => {
        out += '<line x1="' + px(l.x1) + '" y1="' + py(l.y1) + '" x2="' + px(l.x2)
            + '" y2="' + py(l.y2) + '" stroke="rgba(0,122,255,.62)" stroke-width="4"'
            + ' stroke-linecap="round"/>';
      });
      const cxp = px(p.center_x == null ? (p.x_min + p.x_max) / 2 : p.center_x);
      const cyp = py(p.center_y == null ? p.y : p.center_y);
      out += '<text x="' + (cxp + 4) + '" y="' + (cyp - 9)
          + '" font-size="10" fill="#6E6E73">#' + p.id + '</text>';
    } else {
      const x = px(p.x_min), w = Math.max(4, px(p.x_max) - px(p.x_min)), y = py(p.y);
      out += '<rect x="' + x + '" y="' + (y - 3) + '" width="' + w + '" height="6" rx="3"'
          + ' fill="rgba(0,122,255,.55)" stroke="rgba(255,255,255,.9)" stroke-width="1"/>';
      if (w > 46) {
        out += '<text x="' + (x + 4) + '" y="' + (y - 8)
            + '" font-size="10" fill="#6E6E73">#' + p.id + '</text>';
      }
    }
  });
  t.ropes.forEach((r) => {
    out += '<line x1="' + px(r.x) + '" y1="' + py(r.y1) + '" x2="' + px(r.x)
        + '" y2="' + py(r.y2) + '" stroke="rgba(52,199,89,.9)" stroke-width="2.5"'
        + ' stroke-linecap="round"/>';
  });
  (t.portals || []).forEach((p) => {
    out += '<circle cx="' + px(p.x) + '" cy="' + py(p.y) + '" r="4"'
        + ' fill="rgba(175,82,222,.9)" stroke="#fff" stroke-width="1.5"/>';
  });
  out += '<g id="topoLive"></g>';
  svg.innerHTML = out;
  drawLive();
}

function drawLive() {
  const g = document.getElementById('topoLive');
  if (!g) return;
  const lv = APP.live;
  if (!lv || !lv.ok || lv.world_x == null) { g.innerHTML = ''; return; }
  const feet = Number(lv.feet_offset || 0);
  const x = px(lv.world_x);
  const y = py(lv.world_y) + feet * (fitBox().s * TOPOVIEW.scale);   // 应用 feet_offset
  let out = '';
  // C-286：拓扑图**只画世界坐标围栏**（fence_world_lo/hi，地图坐标口径）。
  // 旧实现拿 fence_lo/hi（屏幕 band，如 77~1289 的画面像素）喂 px()，
  // 世界≠屏幕导致高亮带画到 #1 偏左、和角色世界位置对不上（实机截图教训）。
  // 屏幕 band 只由主程序画进视频叠加层，永不到拓扑投影里来。
  // 数据链：_world_fence → dbg.fence_world_* → run_grind 遥测 → live()。
  // 防陈旧：fence_world_age > 2s（围栏解析停更，如黄点丢失期）不画；
  // fence_src 标注来源（custom/asym/default），屏幕兜底期 world 字段为空自然不画。
  const fwLo = lv.fence_world_lo, fwHi = lv.fence_world_hi;
  const fwAge = lv.fence_world_age;
  if (fwLo != null && fwHi != null && APP.topo
      && (fwAge == null || Number(fwAge) <= 2.0)) {
    const fpid = lv.fence_pid != null ? lv.fence_pid : lv.platform_id;
    const plat = (APP.topo.platforms || []).find((p) => String(p.id) === String(fpid));
    if (plat) {
      const fy = py(plat.center_y != null ? plat.center_y
                  : (Array.isArray(plat.lines) && plat.lines.length
                     ? plat.lines[0].y1 : plat.y));
      const lo = px(Number(fwLo)), hi = px(Number(fwHi));
      const src = String(lv.fence_src || '');
      out += '<rect x="' + Math.min(lo, hi) + '" y="' + (fy - 14) + '"'
          + ' width="' + Math.max(4, Math.abs(hi - lo)) + '" height="20" rx="6"'
          + ' fill="rgba(255,159,10,.14)" stroke="none"/>';
      for (const fx of [lo, hi]) {
        out += '<line x1="' + fx + '" y1="' + (fy - 16) + '" x2="' + fx + '" y2="' + (fy + 8)
            + '" stroke="rgba(255,159,10,.9)" stroke-width="2" stroke-dasharray="5 4"/>';
      }
      out += '<text x="' + (Math.min(lo, hi) + 3) + '" y="' + (fy - 19)
          + '" font-size="10" fill="#FF9F0A">围栏 ' + Math.round(Number(fwLo))
          + '~' + Math.round(Number(fwHi)) + (src ? '·' + src : '') + '</text>';
    }
  }
  const path = lv.path || [];
  if (path.length > 1) {
    const pts = path.map((n) => px(n.world_x) + ',' + py(n.world_y)).join(' ');
    out += '<polyline points="' + pts + '" fill="none" stroke="rgba(255,159,10,.9)"'
        + ' stroke-width="2.5" stroke-dasharray="6 5"/>';
  }
  out += '<circle cx="' + x + '" cy="' + y + '" r="7" fill="rgba(255,59,48,.92)"'
      + ' stroke="#fff" stroke-width="2"/>';
  out += '<text x="' + (x + 11) + '" y="' + (y + 4)
      + '" font-size="11" font-weight="700" fill="#FF3B30">角色</text>';
  g.innerHTML = out;
}

/* 缩放 / 平移 */
(function bindTopoPan() {
  const wrap = $('#topoWrap');
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
  wrap.addEventListener('pointerdown', (e) => {
    dragging = true; wrap.classList.add('drag');
    sx = e.clientX; sy = e.clientY; ox = TOPOVIEW.tx; oy = TOPOVIEW.ty;
    wrap.setPointerCapture(e.pointerId);
  });
  wrap.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    TOPOVIEW.tx = ox + (e.clientX - sx);
    TOPOVIEW.ty = oy + (e.clientY - sy);
    drawTopo();
  });
  wrap.addEventListener('pointerup', () => { dragging = false; wrap.classList.remove('drag'); });
  wrap.addEventListener('wheel', (e) => {
    e.preventDefault();
    const k = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    TOPOVIEW.scale = Math.max(0.3, Math.min(6, TOPOVIEW.scale * k));
    drawTopo();
  }, {passive: false});
})();



/* ---------------- 战斗配置（C-263） ---------------- */
function fmtRange(r) {
  if (Array.isArray(r) && r.length >= 2) return Number(r[0]) + ', ' + Number(r[1]);
  return '';
}

function fillCombat(st) {
  const set = (sel, val) => { const el = $(sel); if (el && val != null) el.value = val; };
  set('#inGrindMode', st.grind_mode || 'patrol');
  set('#inSkillMode', st.skills_mode || 'coexist');
  set('#inAttackMode', st.attack_mode || 'tap');
  const hh = st.attack_hold_human || {};
  set('#inRepress', fmtRange(hh.repress_interval_range));
  set('#inReleaseMs', fmtRange(hh.release_ms_range));
  set('#inBurstProb', hh.tap_burst_prob != null ? hh.tap_burst_prob : '');
  set('#inTapIv', fmtRange(hh.tap_interval_range));
  // C-265：键位设置（与技能槽 key 联动）
  const sk = APP.skills || {};
  const keyOf = (slot) => (sk[slot] && sk[slot].key) || '';
  if (!APP.keysTouched) {
    set('#inJumpKey', st.jump_key || 'alt');
    set('#inTeleportKey', st.teleport_key || '');
    set('#inTpTrigger', st.teleport_trigger_dist != null ? st.teleport_trigger_dist : 260);
    set('#inSingleKey', keyOf('single') || st.attack_key || 'w');
    set('#inAoeKey', keyOf('aoe') || '');
    set('#inPushKey', keyOf('melee_push') || '');
  }
  // C-266：窗口 / 人物 / 输入 / 药水
  if (!APP.winTouched) {
    set('#inWinTitle', st.window_title || '冒险岛怀旧服');
    set('#inWinProc', st.window_process || 'Maplestory_Classic.exe');
    set('#inWinHwnd', st.window_hwnd || 0);
  }
  if (!APP.playerTouched) {
    set('#inPlayerMode', st.player_detector_mode || 'fusion');
    set('#inHatToFeet', st.player_hat_to_feet != null ? st.player_hat_to_feet : 62);
    set('#inPlayerConf', st.player_yolo_confidence != null ? st.player_yolo_confidence : 0.5);
    const nm = $('#inNametagMasked');
    if (nm) nm.checked = !!st.player_nametag_masked;
    const pp = $('#inPlayerProfile');
    if (pp && Array.isArray(st.player_profiles) && st.player_profiles.length) {
      const cur = st.player_profile || 'default';
      const meta = st.player_profile_meta || {};
      const names = st.player_profiles.join('|');
      if (pp.dataset.names !== names) {
        pp.innerHTML = st.player_profiles.map((n) => {
          const m = meta[n] || {};
          const label = m.model ? n + ' · 有模型' : n;
          const tip = [m.template_dir || '', m.job ? '职业 ' + m.job : '',
                       m.model || '（用 config 默认模型）',
                       m.template_dir_exists === false ? '目录不存在' : '']
                       .filter(Boolean).join(' ｜ ');
          return '<option value="' + escapeAttr(n) + '" title="' + escapeAttr(tip) + '">'
                 + escapeAttr(label) + '</option>';
        }).join('');
        pp.dataset.names = names;
      }
      pp.value = cur;
      renderProfileHint(st);
    }
  }
  if (!APP.inputTouched) {
    set('#inInputDriver', st.input_driver || 'auto');
    set('#inInputMode', st.input_mode || 'foreground');
    const pc = st.potions_cfg || {};
    const pchk = $('#inPotions');
    if (pchk) pchk.checked = !!pc.enabled;
    set('#inHpKey', pc.hp_key || '1');
    set('#inMpKey', pc.mp_key || '2');
    set('#inHpThr', pc.hp_threshold != null ? pc.hp_threshold : 0.55);
    set('#inMpThr', pc.mp_threshold != null ? pc.mp_threshold : 0.30);
    set('#inPotCd', pc.cooldown_sec != null ? pc.cooldown_sec : 0.6);
    set('#inPotHz', pc.eval_hz != null ? pc.eval_hz : 10);
  }
  // C-285：虚拟围栏设置回显
  if (!APP.fenceTouched) {
    const fc = st.fence_cfg || {};
    set('#inFenceMargin', fc.fence_margin_px != null ? fc.fence_margin_px : 80);
    set('#inFenceLeft', fc.fence_left_margin_px != null ? fc.fence_left_margin_px : '');
    set('#inFenceRight', fc.fence_right_margin_px != null ? fc.fence_right_margin_px : '');
    set('#inFenceRelease', fc.fence_release_extra_px != null ? fc.fence_release_extra_px : 70);
  }
  APP.combatInit = true;
}

function parseRange(text, fallback) {
  const parts = String(text || '').replace(/[\[\]]/g, ' ').replace(/，/g, ',')
    .split(/[,\s]+/).filter(Boolean).map(Number);
  if (parts.length >= 2 && parts.every((n) => Number.isFinite(n))) return [parts[0], parts[1]];
  return fallback;
}

['#inGrindMode', '#inSkillMode', '#inAttackMode', '#inRepress', '#inReleaseMs',
 '#inBurstProb', '#inTapIv'].forEach((sel) => {
  const el = $(sel);
  if (!el) return;
  el.addEventListener('input', () => { APP.combatTouched = true; });
  el.addEventListener('change', () => { APP.combatTouched = true; });
});

if ($('#btnCombat')) {
  $('#btnCombat').addEventListener('click', async () => {
    await cmd('update_params', {mode: $('#inGrindMode').value});
    await cmd('update_params', {attack_mode: $('#inAttackMode').value});
    await cmd('update_params', {skills_mode: $('#inSkillMode').value});
    await cmd('update_params', {attack_hold_human: {
      repress_interval_range: parseRange($('#inRepress').value, [0.8, 1.8]),
      release_ms_range: parseRange($('#inReleaseMs').value, [45, 110]),
      tap_burst_prob: Number($('#inBurstProb').value || 0.25),
      tap_interval_range: parseRange($('#inTapIv').value, [0.45, 0.85]),
    }});
    APP.combatTouched = false;     // 已保存 → 允许回显
    await pullState();
  });
}

/* ---------------- 虚拟围栏（C-285） ---------------- */
[['#inFenceMargin', 'fenceTouched'], ['#inFenceLeft', 'fenceTouched'],
 ['#inFenceRight', 'fenceTouched'], ['#inFenceRelease', 'fenceTouched'],
 ['#inFencePid', 'fenceTouched'], ['#inFenceBounds', 'fenceTouched']].forEach(
  (p) => markTouched(p[0], p[1]));

function fenceNum(sel, fallback) {
  const raw = String($(sel).value || '').trim();
  if (raw === '') return null;                 // 留空 = 跟随默认/通用
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}

if ($('#btnFenceSave')) {
  $('#btnFenceSave').addEventListener('click', async () => {
    // ① 通用边距 / 左右独立边距 / 滞回释放余量
    const margin = fenceNum('#inFenceMargin', 80);
    if (margin != null && margin < 20) { alert('通用边距最小 20px'); return; }
    const left = fenceNum('#inFenceLeft', null);
    const right = fenceNum('#inFenceRight', null);
    if (left != null && left < 20) { alert('左边距最小 20px'); return; }
    if (right != null && right < 20) { alert('右边距最小 20px'); return; }
    const release = fenceNum('#inFenceRelease', 70);
    await cmd('update_params', {fence: {
      fence_margin_px: margin,
      fence_left_margin_px: left,
      fence_right_margin_px: right,
      fence_release_extra_px: release,
    }});
    // ② 当前图 + 平台 的自定义区间（留空 = 恢复默认）
    const pid = ($('#inFencePid').value || '').trim();
    const mapId = ($('#inMap').value || (APP.lastState && APP.lastState.map_id) || '').trim();
    if (pid !== '') {
      if (!mapId) { alert('请先填地图 ID（或等主程序回显）'); return; }
      const raw = ($('#inFenceBounds').value || '').trim();
      let bounds = null;
      if (raw !== '') {
        bounds = parseRange(raw, null);
        if (!bounds) { alert('区间格式应为 lo, hi'); return; }
        if (!(bounds[0] < bounds[1])) { alert('区间需 lo < hi'); return; }
      }
      await cmd('update_params', {custom_fence_bounds:
        {[mapId]: {[pid]: bounds}}});          // null = 恢复该平台默认
    }
    APP.fenceTouched = false;
    await pullState();
  });
}

if ($('#btnFenceClear')) {
  $('#btnFenceClear').addEventListener('click', async () => {
    const mapId = ($('#inMap').value || (APP.lastState && APP.lastState.map_id) || '').trim();
    if (!mapId) { alert('请先填地图 ID（或等主程序回显）'); return; }
    await cmd('update_params', {custom_fence_bounds: {[mapId]: null}});  // 整图恢复默认
    APP.fenceTouched = false;
    $('#inFencePid').value = '';
    $('#inFenceBounds').value = '';
    await pullState();
  });
}


/* ---------------- 键位设置（C-265） ---------------- */
['#inJumpKey', '#inTeleportKey', '#inTpTrigger', '#inSingleKey', '#inAoeKey',
 '#inPushKey'].forEach((sel) => {
  const el = $(sel);
  if (!el) return;
  el.addEventListener('input', () => { APP.keysTouched = true; });
  el.addEventListener('change', () => { APP.keysTouched = true; });
});

if ($('#btnKeys')) {
  $('#btnKeys').addEventListener('click', async () => {
    const single = ($('#inSingleKey').value || '').trim().toLowerCase();
    await cmd('update_params', {jump_key: ($('#inJumpKey').value || '').trim()});
    await cmd('update_params', {teleport_key: ($('#inTeleportKey').value || '').trim()});
    const trig = Number($('#inTpTrigger').value);
    if (Number.isFinite(trig)) await cmd('update_params', {teleport_trigger_dist: trig});
    // 单攻键：同时写 grind.attack_key 与 skills.single.key（后端已双向同步）
    if (single) await cmd('update_params', {attack_key: single});
    // 置空 = 明确清空该槽位按键（不传 key 才会保留旧值，所以这里显式传空串）
    const aoeKey = ($('#inAoeKey').value || '').trim().toLowerCase();
    await cmd('set_skill', {id: 'aoe', key: aoeKey});
    const pushKey = ($('#inPushKey').value || '').trim().toLowerCase();
    await cmd('set_skill', {id: 'melee_push', key: pushKey});
    APP.keysTouched = false;
    APP.skillTouched = false;      // 让技能表单按新 key 重新回显
    await pullState();
  });
}

/* ---------------- 窗口 / 人物 / 输入（C-266） ---------------- */
function markTouched(sel, flag) {
  ['input', 'change'].forEach((ev) => {
    const el = $(sel);
    if (el) el.addEventListener(ev, () => { APP[flag] = true; });
  });
}
[['#inWinTitle', 'winTouched'], ['#inWinProc', 'winTouched'], ['#inWinHwnd', 'winTouched'],
 ['#inPlayerMode', 'playerTouched'], ['#inHatToFeet', 'playerTouched'],
 ['#inPlayerConf', 'playerTouched'], ['#inNametagMasked', 'playerTouched'],
 ['#inPlayerProfile', 'playerTouched'],
 ['#inInputDriver', 'inputTouched'], ['#inInputMode', 'inputTouched'],
 ['#inPotions', 'inputTouched'], ['#inHpKey', 'inputTouched'], ['#inMpKey', 'inputTouched'],
 ['#inHpThr', 'inputTouched'], ['#inMpThr', 'inputTouched'],
 ['#inPotCd', 'inputTouched'], ['#inPotHz', 'inputTouched']].forEach(
  (p) => markTouched(p[0], p[1]));

// C-278：换下拉立刻把该角色的模板/模型/职业显示出来（不必先点保存）
if ($('#inPlayerProfile')) {
  $('#inPlayerProfile').addEventListener('change', () => {
    const cur = $('#inPlayerProfile').value;
    const base = APP.lastState || {};
    const meta = base.player_profile_meta || {};
    renderProfileHint({player_profile: cur, player_profile_meta: meta,
                       player_profiles: base.player_profiles || []});
    const m = meta[cur] || {};
    if (m.player_hat_to_feet != null && $('#inHatToFeet')) {
      $('#inHatToFeet').value = m.player_hat_to_feet;   // 联动帽底到脚距离
    }
  });
}

if ($('#btnWinList')) {
  $('#btnWinList').addEventListener('click', async () => {
    const r = await cmd('list_windows');
    const sel = $('#inWinPick');
    if (!sel) return;
    const wins = (r && r.windows) || [];
    sel.innerHTML = '<option value="">（选择窗口）</option>' + wins.map(
      (w) => '<option value="' + w.hwnd + '">' + (w.process || '?') + ' · '
        + (w.title || '').slice(0, 28) + ' · ' + w.width + 'x' + w.height + '</option>').join('');
  });
  $('#inWinPick').addEventListener('change', () => {
    const v = $('#inWinPick').value;
    if (v) { const el = $('#inWinHwnd'); if (el) { el.value = v; APP.winTouched = true; } }
  });
}

if ($('#btnWinSave')) {
  $('#btnWinSave').addEventListener('click', async () => {
    await cmd('update_params', {window_title: ($('#inWinTitle').value || '').trim()});
    await cmd('update_params', {window_process: ($('#inWinProc').value || '').trim()});
    const h = Number($('#inWinHwnd').value || 0);
    if (Number.isFinite(h)) await cmd('update_params', {window_hwnd: h});
    APP.winTouched = false;
    await pullState();
  });
}

if ($('#btnPlayerSave')) {
  $('#btnPlayerSave').addEventListener('click', async () => {
    await cmd('update_params', {player_detector_mode: $('#inPlayerMode').value});
    const hat = Number($('#inHatToFeet').value);
    if (Number.isFinite(hat)) await cmd('update_params', {player_hat_to_feet: hat});
    const conf = Number($('#inPlayerConf').value);
    if (Number.isFinite(conf)) await cmd('update_params', {player_yolo_confidence: conf});
    await cmd('update_params', {player_nametag_masked: $('#inNametagMasked').checked});
    await cmd('update_params', {player_profile: $('#inPlayerProfile').value});
    APP.playerTouched = false;
    await pullState();
  });
}

if ($('#btnInputSave')) {
  $('#btnInputSave').addEventListener('click', async () => {
    await cmd('update_params', {input_driver: $('#inInputDriver').value});
    await cmd('update_params', {input_mode: $('#inInputMode').value});
    await cmd('update_params', {potions: {
      enabled: $('#inPotions').checked,
      hp_key: $('#inHpKey').value,
      mp_key: $('#inMpKey').value,
      hp_threshold: Number($('#inHpThr').value),
      mp_threshold: Number($('#inMpThr').value),
      cooldown_sec: Number($('#inPotCd').value || 0.6),
      eval_hz: Number($('#inPotHz').value || 10),
    }});
    APP.inputTouched = false;
    await pullState();
  });
}

/* ---------------- 技能槽（C-260） ---------------- */
function setSkillKeyHint(key) {
  const el = $('#skillKeyHint');
  if (el) el.textContent = key ? key : '（未绑定，请在「键位设置」里设置）';
}

function fillSkillForm(force) {
  const sk = APP.skills;
  const sel = $('#inSkillId');
  if (!sk || !sel) return;
  if (!force && APP.skillTouched) return;          // 用户改过就不覆盖
  const _act = document.activeElement;
  if (!force && _act && _act.id && /^in(Reach|Height|MinTargets|Cooldown|Aoe)$/
      .test(_act.id)) return;                        // C-264：正在编辑技能输入框就不覆盖
  const slot = sel.value === 'aoe' ? sk.aoe
    : (sel.value === 'melee_push' ? sk.melee_push : sk.single);
  if (!slot) {
    // 槽位未配置：按槽位给一套合理默认，避免显示上一次的残留
    if (sel.value === 'melee_push') {
      setSkillKeyHint('');
      $('#inReach').value = 80;
      $('#inHeight').value = 90;
      $('#inAoe').checked = true;
      $('#inMinTargets').value = 1;
      $('#inCooldown').value = 0.5;
      drawReach();
      return;
    }
    if (sel.value === 'aoe') {
      setSkillKeyHint('');
      $('#inReach').value = 150;
      $('#inHeight').value = 100;
      $('#inAoe').checked = true;
      $('#inMinTargets').value = 2;
      $('#inCooldown').value = 0.6;
      drawReach();
      return;
    }
  }
  if (!slot) return;
  setSkillKeyHint(slot.key || '');
  $('#inReach').value = slot.reach != null ? slot.reach : 150;
  $('#inHeight').value = slot.height != null ? slot.height : 100;
  $('#inAoe').checked = !!slot.aoe;
  $('#inMinTargets').value = slot.min_targets != null ? slot.min_targets : (sel.value === 'aoe' ? 2 : 1);
  $('#inCooldown').value = slot.cooldown != null ? slot.cooldown : 0.65;
  drawReach();
}

if ($('#inSkillId')) {
  $('#inSkillId').addEventListener('change', () => {
    APP.skillTouched = false;
    fillSkillForm(true);
  });
  ['#inReach', '#inHeight', '#inMinTargets', '#inCooldown'].forEach((sel) => {
    const el = $(sel);
    if (el) el.addEventListener('input', () => { APP.skillTouched = true; });
  });
  const aoeBox = $('#inAoe');
  if (aoeBox) aoeBox.addEventListener('change', () => {
    APP.skillTouched = true;
    // C-284：aoe_only 模式下 1 只即打，别强制抬到 2；coexist 才维持 ≥2 下限
    const modeAoeOnly = APP.skills && APP.skills.mode === 'aoe_only';
    if (aoeBox.checked && !modeAoeOnly && Number($('#inMinTargets').value) < 2) {
      $('#inMinTargets').value = 2;
    }
    drawReach();
  });
}

/* ---------------- 攻击范围预览 ---------------- */
function drawReach() {
  const svg = $('#reachSvg');
  const reach = Number($('#inReach').value) || 150;
  const height = Number($('#inHeight').value) || 100;
  const aoe = $('#inAoe').checked;
  const cx = 210, cy = 150;
  const k = Math.min(1.4, 340 / Math.max(120, reach * 2));
  const w = reach * k, h = height * k;
  let out = '<rect x="' + (cx - w) + '" y="' + (cy - h) + '" width="' + (2 * w)
      + '" height="' + (h + 30) + '" rx="14" fill="rgba(0,122,255,.14)"'
      + ' stroke="rgba(0,122,255,.6)" stroke-width="1.5"/>';
  if (aoe) {
    out += '<rect x="' + (cx - w * 1.35) + '" y="' + (cy - h) + '" width="' + (2 * w * 1.35)
        + '" height="' + (h + 30) + '" rx="18" fill="none"'
        + ' stroke="rgba(255,159,10,.75)" stroke-width="1.5" stroke-dasharray="6 5"/>';
  }
  out += '<circle cx="' + cx + '" cy="' + cy + '" r="7" fill="rgba(255,59,48,.9)"'
      + ' stroke="#fff" stroke-width="2"/>';
  out += '<text x="' + (cx + 12) + '" y="' + (cy + 4) + '" font-size="11" fill="#FF3B30">角色</text>';
  // C-284：明确"射程 = 单侧半径"的方向语义，别再让人以为是总宽
  out += '<text x="14" y="20" font-size="11" fill="#6E6E73">射程 ' + reach
      + ' px（单侧半径' + (aoe ? ' · 左右各 ' + reach + '，总宽 ' + (2 * reach) : ' · 仅面朝前方')
      + '）· 高度 ' + height + ' px' + (aoe ? ' · 群体' : ' · 单体') + '</text>';
  svg.innerHTML = out;
}

/* ---------------- 事件绑定 ---------------- */
$('#btnStart').addEventListener('click', async () => {
  // C-261：时长留空 = 一直运行（传 "0"），不要对空串做意外回退
  const secRaw = ($('#inSeconds').value || '').trim();
  const params = {
    seconds: secRaw === '' ? '0' : Number(secRaw),
    map_id: ($('#inMap').value || '').trim(),
    home_pid: ($('#inHome').value || '').trim(),
    dry_run: $('#inDry').checked,
  };
  await cmd('start', params);
  await pullState();
  await pullLogs();
});

$('#btnStop').addEventListener('click', async () => {
  await cmd('stop');
  await pullState();
});

$('#btnHunt').addEventListener('click', async () => {
  const on = !APP.live || !APP.live.hunt_enabled;
  await cmd('update_params', {hunt_enabled: !!on});
  await pullState();
});

$('#btnRefreshLogs').addEventListener('click', pullLogs);

/* ---------------- 暂停 / 恢复（C-258） ---------------- */
async function togglePause() {
  const res = await cmd('toggle_pause');
  if (res && typeof res.paused === 'boolean') {
    flashPause(res.paused);
  }
  await pullState();
}

function flashPause(paused) {
  const pill = $('#pillPause');
  if (pill) {
    pill.textContent = paused ? '已暂停' : '运行中';
    pill.className = 'pill ' + (paused ? 'warn' : 'ok');
    return;
  }
  APP.paused = !!paused;
}

if ($('#btnPause')) $('#btnPause').addEventListener('click', togglePause);

/* 快捷键：F9 暂停 / 恢复 · F10 停止运行；输入框内或接管中一律忽略 */
window.addEventListener('keydown', async (ev) => {
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || ev.target.isContentEditable) {
    return;                        // 不抢输入
  }
  if (APP.override) return;        // 接管中不动作
  // C-264：F9 启动 · F10 暂停/恢复 · F12 急停
  if (ev.key === 'F9') {
    ev.preventDefault();
    await pullState();                 // 先刷新一次 running 状态
    if (APP.lastRunning) return;       // C-268：已在跑就不重复启动（后端全局 F9 也可能刚触发）
    if ($('#btnStart') && !$('#btnStart').disabled) {
      $('#btnStart').click();          // 等同点击「开始运行」
    }
    await pullState();
    if (typeof pullLogs === 'function') await pullLogs();   // 立刻看到 [热键]/[失败] 日志
  } else if (ev.key === 'F10') {
    ev.preventDefault();
    // 主程序在跑时由 ControlWorker 全局 GetAsyncKeyState(0x79) 接管，前端只同步显示
    if (APP.lastRunning) { await pullState(); }
    else { await togglePause(); }
  } else if (ev.key === 'F12') {
    ev.preventDefault();
    await cmd('stop');
    await pullState();
  }
});

$('#btnTopoLoad').addEventListener('click', loadTopology);
$('#btnTopoReset').addEventListener('click', () => { TOPOVIEW.reset(); drawTopo(); });

$('#btnMini').addEventListener('click', async () => {
  const dlg = $('#dlgMini');
  APP.miniOpen = true;
  dlg.showModal();
  await refreshMini();
});
$('#btnMiniClose').addEventListener('click', () => {
  APP.miniOpen = false;
  $('#dlgMini').close();
});

async function refreshMini() {
  if (!APP.miniOpen || APP.override) return;
  const life = APP.life;
  let res;
  try {
    res = await fetch('/api/minimap_frame', {cache: 'no-store'});
  } catch (e) { return; }
  if (life !== APP.life || APP.override) return;
  if (res.status !== 200) return;         // 204/503 都不刷错
  const blob = await res.blob();
  if (life !== APP.life || APP.override) return;
  $('#miniImg').src = URL.createObjectURL(blob);
}

$('#btnPatrol').addEventListener('click', async () => {
  const raw = ($('#inPatrol').value || '').replace(/，/g, ',');
  const list = raw.split(',').map((s) => Number(s.trim())).filter((n) => Number.isFinite(n));
  await cmd('select_patrol', {platforms: list});
});

$('#btnPhys').addEventListener('click', async () => {
  await cmd('update_params', {
    speed_pct: Number($('#inSpeed').value),
    teleport_distance: Number($('#inTp').value),
  });
});

$('#btnVision').addEventListener('click', async () => {
  await cmd('update_params', {
    model: $('#inModel').value,
    stride: Number($('#inStride').value),
    facing_detect: $('#inFacing').checked,
    compute_device: $('#inComputeDevice').value,   // C-259：下次启动主程序生效
  });
  APP.devTouched = false;      // 已保存 → 允许后续轮询再同步
});

if ($('#inJob')) {
  $('#inJob').addEventListener('change', async () => {
    APP.jobTouched = true;
    await cmd('update_params', {job: $('#inJob').value});
    APP.jobTouched = false;      // 已保存 → 允许后续轮询同步
    await pullState();
  });
}

if ($('#inComputeDevice')) {
  $('#inComputeDevice').addEventListener('change', () => { APP.devTouched = true; });
}

$('#btnSkill').addEventListener('click', async () => {
  const id = $('#inSkillId').value;
  await cmd('set_skill', {
    id: id,
    reach: Number($('#inReach').value),
    height: Number($('#inHeight').value),
    aoe: $('#inAoe').checked,
    min_targets: Number($('#inMinTargets').value
                        || (id === 'aoe' ? 2 : (id === 'melee_push' ? 1 : 1))),
    cooldown: Number($('#inCooldown').value || 0.65),
  });
  APP.skillTouched = false;      // 已保存 → 允许回显
  drawReach();
  await pullState();
});

$('#btnKeyTest').addEventListener('click', async () => {
  const key = ($('#inKeyTest').value || '').trim();
  const box = $('#keyLog');
  const res = await cmd('key_test', {key: key});
  const line = document.createElement('div');
  line.className = 'ln';
  line.textContent = '[' + new Date().toLocaleTimeString('zh-CN') + '] 按键测试：'
    + key + ' → ' + ((res && res.note) || '已记录');
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
});

['#inReach', '#inHeight', '#inAoe'].forEach((sel) => {
  const el = $(sel);
  el.addEventListener('input', drawReach);
  el.addEventListener('change', drawReach);
});

/* ---------------- 启动 ---------------- */
function boot() {
  pullState().then(pullLogs);
  APP.stateTimer = setInterval(pullState, 700);
  APP.logTimer = setInterval(pullLogs, 2000);
  restartTimers();
  drawReach();
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopLiveTimers();
  } else {
    restartTimers();
    pullState();
  }
});

boot();
