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
  dualTouched: false,    // C-302：双机采集卡与串口硬件输出表单守卫
  keysTouched: false,    // C-265：用户改过键位就不被轮询覆盖
  combatInit: false,     // C-263：战斗配置只初始化一次
  combatTouched: false,  // C-263：用户改过就不被轮询覆盖
  jobInit: false,        // C-261：职业只初始化一次
  jobTouched: false,     // C-261：用户手动改过就不再被轮询覆盖
  skills: null,          // C-260：后端技能槽快照
  skillTouched: false,   // C-260：用户改过技能表单就不再被回显覆盖
  lastState: null,       // C-278：最近一次 /api/state 快照（角色下拉联动用）
  mapTouched: false,     // C-288：用户正在搜索/刚改过地图 → pullState 不覆盖
  mapPending: '',        // C-292：已提交 set_map、后端还没回显的地图（别被旧快照盖回）
  mapRestored: false,    // C-291：浏览器记忆值是否已处理过（只在首帧做一次）
  tpTouched: false,      // C-290：用户正在改瞬移设置 → pullState 不覆盖
  mapsLoaded: false,     // C-288：/api/maps 是否已拉取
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

/* ---------------- C-288：地图选择（可搜索下拉组合框） ----------------
 * 两条输入（#inMap 总览 / #topoMap 拓扑）共用一套逻辑：
 *  - 输入编号（21104）或地图名/地区名（雪域、蚂蚁洞）实时过滤；
 *  - 选中项 → 把**纯 map_id** 写回输入框（btnStart / 载入地图 / custom_fence_bounds
 *    仍然拿标准 id），并在输入框下方回显完整中文名；
 *  - 允许直接输入尚未导出的新 map_id（纯数字原样保留，不强制命中清单）；
 *  - 轮询回显（pullState）遇到「用户正在聚焦 / mapTouched」时绝不覆盖输入内容。
 */
const MAPS = {
  list: [],        // [{id,name,street,street_src,has_model}]
  byId: {},
  loading: false,
};

/** 搜索归一化：全角数字 → 半角、罗马数字 Ⅰ~Ⅴ → 1~5、去空白、小写。 */
function normMapText(s) {
  return String(s == null ? '' : s).toLowerCase()
    .replace(/[ⅠⅡⅢⅣⅤ]/g, (c) => String('ⅠⅡⅢⅣⅤ'.indexOf(c) + 1))
    .replace(/[０-９]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xFEE0))
    .replace(/\s+/g, '');
}

/** 一行的显示文本：`211040000 · 结冰的平原Ⅱ（冰峰雪域·推定）`。 */
function mapText(m) {
  if (!m) return '';
  const bits = [String(m.id)];
  if (m.name) bits.push(m.name);
  if (m.street) bits.push('（' + m.street + (m.street_src === 'town' ? '·推定' : '') + '）');
  if (m.has_model) bits.push('有模型');
  return bits.join(' · ').replace(' · （', '（');
}

/** 模糊过滤：编号 > 名精确 > 名前缀 > 名包含 > 地区包含；同分有模型优先。 */
function filterMaps(query, limit) {
  const key = normMapText(query);
  const max = limit || 80;
  if (!key) return MAPS.list.slice(0, max);
  const scored = [];
  MAPS.list.forEach((m) => {
    const id = String(m.id);
    const name = normMapText(m.name);
    const street = normMapText(m.street);
    let score = -1;
    if (id === key) score = 0;
    else if (id.startsWith(key)) score = 1;
    else if (id.indexOf(key) >= 0) score = 2;
    else if (name && name === key) score = 3;
    else if (name && name.indexOf(key) === 0) score = 4;
    else if (name && name.indexOf(key) >= 0) score = 5;
    else if (street && street.indexOf(key) >= 0) score = 6;
    if (score >= 0) scored.push({score: score, m: m});
  });
  scored.sort((a, b) => a.score - b.score
    || (b.m.has_model ? 1 : 0) - (a.m.has_model ? 1 : 0)
    || String(a.m.id).localeCompare(String(b.m.id)));
  return scored.slice(0, max).map((s) => s.m);
}

/** 输入内容的精确解析：纯数字 → 直接当 map_id（允许未缓存）；名字 → 精确命中项。 */
function resolveMapInput(text) {
  const raw = String(text == null ? '' : text).trim();
  if (!raw) return null;
  if (/^\d+$/.test(raw)) {
    return MAPS.byId[raw] || {id: raw, name: '', street: '', street_src: '', has_model: false};
  }
  const key = normMapText(raw);
  const hit = MAPS.list.filter((m) => normMapText(m.name) === key)[0];
  return hit || null;
}

/** 从输入框取标准 map_id（空串 = 没填或名字没匹配）。 */
function mapIdFromInput(sel) {
  const el = $(sel);
  if (!el) return '';
  const hit = resolveMapInput(el.value);
  return hit ? String(hit.id) : '';
}

/* ---------------- C-291：地图选择记忆 ---------------- */
const MAP_MEM_KEY = 'maple_last_map_id';

/**
 * 后端 `config.last_map_id` 缺失时的兜底图（C-295）。
 *
 * 必须与 `web/runtime_engine.py` 的 `self.cfg.get("last_map_id") or "211040000"`
 * 保持一致 —— 前端靠它区分"后端是用户设过的真值"还是"后端只是兜底默认"，
 * 只有后者才允许浏览器记忆赢（C-292 的原始场景）。
 */
const MAP_FALLBACK_ID = '211040000';

/** 记住这次选中的地图（localStorage；后端另有 config.json: last_map_id）。 */
function rememberMapId(id) {
  id = String(id || '').trim();
  if (!/^\d+$/.test(id)) return;
  try { localStorage.setItem(MAP_MEM_KEY, id); } catch (e) { /* 隐私模式忽略 */ }
}

/** 读取上次记忆的地图编号（没有/非法 → 空串）。 */
function recallMapId() {
  try {
    const v = String(localStorage.getItem(MAP_MEM_KEY) || '').trim();
    return /^\d+$/.test(v) ? v : '';
  } catch (e) { return ''; }
}

/** 初始化回填：输入框为空、且用户没在上面输入时，才把记忆值填进去。 */
function restoreRememberedMap(force) {
  const id = recallMapId();
  if (!id) return false;
  let hit = false;
  [['#inMap', '#inMapName'], ['#topoMap', '#topoMapName']].forEach((pair) => {
    const el = $(pair[0]);
    if (!el) return;
    if (!force) {
      if (String(el.value || '').trim()) return;        // 已有内容：绝不覆盖
      if (document.activeElement === el) return;        // 正在搜索：不打断
    }
    el.value = id;
    hit = true;
    const meta = MAPS.byId[id] || {id: id, name: '', street: '', street_src: '',
                                   has_model: false};
    renderMapName(pair[1], meta);
  });
  return hit;
}

/** 地图输入框是否正被用户编辑（首帧记忆值不该抢用户的手）。 */
function mapInputBusy() {
  const a = $('#inMap'), b = $('#topoMap');
  return !!((a && document.activeElement === a) || (b && document.activeElement === b));
}

/**
 * C-292：首帧**让浏览器记忆值优先于后端默认值**。
 *
 * 现象：`config.last_map_id=211040000`、浏览器记的是 101000000，刷新后页面
 * 仍被切回 211040000 —— 因为 `syncMapInputs()` 先跑并填入了后端值，随后
 * `restoreRememberedMap()` 看到"输入框非空"就跳过，记忆形同虚设。
 *
 * 规则：记忆值存在、与后端不同、后端**没在跑**、用户没在输入框里打字
 *      → 用记忆值覆盖并 `set_map` 同步给后端（顺带落盘 config.last_map_id）。
 *      运行中以实测为准（`st.running`），绝不改动正在跑的地图。
 */
function maybeRestoreMapMemory(st) {
  const id = recallMapId();
  const backId = String((st && st.map_id) || '').trim();
  // C-295：后端是"用户明确设过的图"（不是兜底默认）时，它比浏览器记忆权威。
  // 浏览器里那个旧值多半是旧代码「载入即记忆」留下的 —— 用户只是在拓扑页
  // 看了一眼别的图，就被记成"上次选的图"，再让 C-292 的浏览器优先去顶，
  // 就会把 `config.last_map_id` 又改回去（用户看到的"记忆又失效"）。
  // 只纠正记忆，不动正在跑的地图（运行中以实测为准）。
  if (backId && backId !== MAP_FALLBACK_ID && id && id !== backId
      && !(st && st.running) && !mapInputBusy()) {
    rememberMapId(backId);
    restoreRememberedMap(true);
    return;
  }
  if (!id) return;                           // 无浏览器记忆：交给 syncMapInputs 填后端值
  if (id === backId) {
    // C-295：后端已是记忆值，**也要把输入框对齐一次**。
    // 旧实现直接 return，于是 `#topoMap` 里 HTML 写死的 `value="211040000"`
    // 一直留着；`syncMapInputs` 又把它当成"用户在拓扑页选的别的图"保护起来，
    // 结果拓扑页永远载入结冰的平原Ⅱ。首帧是唯一能安全强写的时机（还没人输入）。
    if (!mapInputBusy()) restoreRememberedMap(true);
    return;
  }
  if (st && st.running) return;              // 运行中以实测为准
  if (mapInputBusy()) return;                // 用户正在输入：不抢
  APP.mapPending = id;                       // 后端追平前，别被旧快照盖回
  restoreRememberedMap(true);
  const meta = MAPS.byId[id] || {id: id, name: '', street: '', street_src: '',
                                 has_model: false};
  const pill = $('#pillMap');
  if (pill) {
    pill.textContent = '地图：' + (meta.name || id);
    pill.title = mapText(meta);
  }
  APP.mapTouched = true;                     // 本帧 syncMapInputs 用旧快照别盖回来
  cmd('set_map', {map_id: id}).then((res) => {
    APP.mapTouched = false;
    if (res && res.ok) {
      APP.mapPending = '';
      if (res.map_name) {
        renderMapName('#inMapName', Object.assign({}, meta, {name: res.map_name}));
        renderMapName('#topoMapName', Object.assign({}, meta, {name: res.map_name}));
        if (pill) pill.textContent = '地图：' + res.map_name;
      }
    } else {
      APP.mapPending = '';                   // 失败 → 下一帧按后端值回显
    }
  }).catch(() => {
    APP.mapTouched = false;
    APP.mapPending = '';
  });
}

/** 输入框下方的小字：完整地图名（含地区与推定标记）。 */
function renderMapName(hintSel, m) {
  const el = $(hintSel);
  if (!el) return;
  if (!m) {
    el.textContent = '可直接输入未缓存编号';
    return;
  }
  const bits = [String(m.id)];
  bits.push(m.name || '（未命名）');
  if (m.street) bits.push(m.street + (m.street_src === 'town' ? '（推定）' : ''));
  el.textContent = bits.join(' · ');
}

/** 选中地图：两个输入框 + 顶部 pill + 后端 state 一次同步。 */
async function applyMapPick(id, from) {
  id = String(id || '').trim();
  if (!/^\d+$/.test(id)) return;
  const meta = MAPS.byId[id] || {id: id, name: '', street: '', street_src: '',
                                has_model: false};
  const inEl = $('#inMap'), topoEl = $('#topoMap');
  if (inEl) inEl.value = id;                 // 总览与拓扑保持一致
  if (topoEl) topoEl.value = id;
  renderMapName('#inMapName', meta);
  renderMapName('#topoMapName', meta);
  const pill = $('#pillMap');
  if (pill) {
    pill.textContent = '地图：' + (meta.name || id);
    pill.title = mapText(meta);
  }
  rememberMapId(id);                         // C-291：浏览器侧记忆（后端另有 config）
  APP.mapTouched = true;                     // 防这一轮 pullState 覆盖
  const res = await cmd('set_map', {map_id: id});
  if (res && res.ok) {
    if (res.map_name) renderMapName('#inMapName', Object.assign({}, meta, {name: res.map_name}));
    if (res.map_name) renderMapName('#topoMapName', Object.assign({}, meta, {name: res.map_name}));
    if (res.map_name && pill) pill.textContent = '地图：' + res.map_name;
  }
  APP.mapTouched = false;                    // 后端已同步，后续轮询可正常回显
  if (from === 'topo') await loadTopology();
  await pullState();
}

/** 绑定一个组合框（输入 + 下拉面板 + 小字回显）。 */
function bindMapCombo(inputSel, panelSel, hintSel, from) {
  const input = $(inputSel), panel = $(panelSel);
  if (!input || !panel) return;
  let items = [], idx = -1;

  function close() {
    panel.classList.add('hide');
    panel.innerHTML = '';
    items = [];
    idx = -1;
  }
  function render(list) {
    items = list;
    idx = list.length ? 0 : -1;
    if (!list.length) {
      panel.innerHTML = '<div class="combo-empty">无匹配地图；可直接输入编号后回车</div>';
    } else {
      panel.innerHTML = list.map((m, i) => (
        '<div class="combo-item' + (i === idx ? ' on' : '') + '" data-i="' + i + '" role="option">'
        + '<b class="cid">' + escapeAttr(m.id) + '</b>'
        + '<span class="cname">' + escapeAttr(m.name || '（未命名）') + '</span>'
        + (m.street ? '<span class="cstreet">' + escapeAttr(m.street)
            + (m.street_src === 'town' ? '·推定' : '') + '</span>' : '')
        + (m.has_model ? '<span class="cbadge">有模型</span>' : '')
        + '</div>')).join('');
    }
    panel.classList.remove('hide');
  }
  function paintActive() {
    Array.prototype.forEach.call(panel.querySelectorAll('.combo-item'), (el, i) => {
      el.classList.toggle('on', i === idx);
    });
    const cur = panel.querySelector('.combo-item.on');
    if (cur && cur.scrollIntoView) cur.scrollIntoView({block: 'nearest'});
  }
  function pick(m) {
    if (!m) return;
    close();
    applyMapPick(m.id, from);
  }

  input.addEventListener('focus', () => {
    if (!MAPS.list.length) return;            // 清单没拉到就不弹空面板
    render(filterMaps(input.value, 80));
  });
  input.addEventListener('input', () => {
    APP.mapTouched = true;
    render(filterMaps(input.value, 80));
    const exact = resolveMapInput(input.value);
    if (exact) renderMapName(hintSel, exact);
  });
  input.addEventListener('change', () => { APP.mapTouched = true; });
  input.addEventListener('keydown', (e) => {
    const open = !panel.classList.contains('hide');
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) { render(filterMaps(input.value, 80)); return; }
      if (!items.length) return;
      idx = (idx + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      paintActive();
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const hit = (open && items.length) ? items[Math.max(0, idx)]
        : (filterMaps(input.value, 1)[0] || resolveMapInput(input.value));
      if (hit) pick(hit);
    } else if (e.key === 'Escape') {
      close();
    }
  });
  input.addEventListener('blur', () => { setTimeout(close, 140); });
  panel.addEventListener('mousedown', (e) => {
    const row = e.target.closest ? e.target.closest('.combo-item') : null;
    if (!row) return;
    e.preventDefault();                       // 别让 input 先 blur 掉面板
    pick(items[Number(row.dataset.i)]);
  });
}

/** 拉取 /api/maps（只读，轻量）；force=true 让后端重建索引（刷新清单按钮）。 */
async function loadMapList(force) {
  if (MAPS.loading) return;
  MAPS.loading = true;
  const life = APP.life;
  let res;
  try {
    res = await api('/api/maps' + (force ? '?refresh=1' : ''));
  } catch (e) {
    MAPS.loading = false;
    return;
  }
  if (!res || !res.ok) { MAPS.loading = false; return; }
  const data = await res.json().catch(() => null);
  MAPS.loading = false;
  if (!data || !data.ok || life !== APP.life) return;   // await 后再查生命周期
  MAPS.list = data.maps || [];
  MAPS.byId = {};
  MAPS.list.forEach((m) => { MAPS.byId[String(m.id)] = m; });
  APP.mapsLoaded = true;
  // 回显：先补已有输入（纯数字）的中文名，不覆盖用户搜索内容
  [['#inMap', '#inMapName'], ['#topoMap', '#topoMapName']].forEach((pair) => {
    const el = $(pair[0]);
    if (!el) return;
    const id = mapIdFromInput(pair[0]);
    if (id) renderMapName(pair[1], MAPS.byId[id]
      || {id: id, name: '', street: '', street_src: '', has_model: false});
  });
  restoreRememberedMap();        // C-291：清单到手后，用记忆值补齐空输入框的名字
}

/** pullState 回显：map_id 变了就把编号同步进输入框，但绝不动用户正在编辑的内容。 */
function syncMapInputs(st, prevMapId) {
  const id = String((st && st.map_id) || '').trim();
  if (!id) return;
  const meta = MAPS.byId[id] || {id: id, name: (st && st.map_name) || '',
                                 street: (st && st.map_street) || '',
                                 street_src: (st && st.map_street_src) || '',
                                 has_model: false};
  // C-292：**只在"输入框空 / 后端确实换图 / 正在运行"时覆写**。
  // 旧实现无条件写 id —— 首帧把浏览器记忆值盖成后端默认值（记忆失效的主因），
  // 轮询期间还会把用户手输、尚未提交的编号冲掉。`prevMapId` 为空表示这是
  // 第一份快照，"后端换图"无从谈起，按"没换"处理。
  const changedBackend = !!String(prevMapId || '') && id !== String(prevMapId || '');
  const running = !!(st && st.running);
  const pairs = [['#inMap', '#inMapName'], ['#topoMap', '#topoMapName']];
  pairs.forEach((pair) => {
    const el = $(pair[0]);
    if (!el) return;
    if (APP.mapTouched || document.activeElement === el) return;  // 搜索中不打断
    // C-292：已提交 set_map、后端还是旧值 → 等它追平，别中途盖回去
    if (APP.mapPending && APP.mapPending !== id) return;
    const cur = String(el.value || '').trim();
    // 拓扑页允许用户载入别的图：只有「空」或「原本跟着后端」才跟随
    if (pair[0] === '#topoMap' && cur && cur !== prevMapId && cur !== id) return;
    if (cur && !changedBackend && !running) return;   // 保留用户输入，不强行覆盖
    el.value = id;
    renderMapName(pair[1], meta);
  });
  const pill = $('#pillMap');
  if (pill) {
    const label = (st && st.map_name) || meta.name || '';
    pill.textContent = '地图：' + (label || id);
    pill.title = mapText(meta.id ? meta : {id: id, name: label});
  }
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
  if (!st) return;
  // C-314：必须先同步接管态再判断早退，否则 APP.override=true 后永远无法自动退出遮罩
  applyOverride(!!st.override_active, st);
  if (APP.override) return;
  const prevMapId = String((APP.lastState && APP.lastState.map_id) || '');
  APP.lastState = st;                  // C-278：下拉联动用最近一次快照

  $('#pillConn').textContent = '连接：正常';
  $('#pillConn').className = 'pill ok';
  // C-288：pillMap 由 syncMapInputs 统一写（地图中文名 + 编号一致）
  // C-292：**首帧先处理浏览器记忆值，再同步后端快照** —— 反过来就会被
  // 后端 `config.last_map_id` 默认值抢走（记忆值形同虚设）。
  if (!APP.mapRestored) {
    APP.mapRestored = true;
    maybeRestoreMapMemory(st);
  }
  syncMapInputs(st, prevMapId);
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
  renderRestStatus(st);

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
  // C-288：地图编号/中文名同步统一走 syncMapInputs（已在函数开头调用），此处不再直接写值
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
  // C-288：输入框可能是关键字（"雪域"）→ 先解析成标准 map_id；解析不了就用当前运行图
  const mapId = mapIdFromInput('#topoMap')
    || String((APP.lastState && APP.lastState.map_id) || '').trim();
  if (!mapId) {
    toast('请先从下拉选一张地图，或直接输入地图编号');
    return;
  }
  const life = APP.life;
  let res;
  try {
    res = await api('/api/topology?map=' + encodeURIComponent(mapId));
  } catch (e) { return; }
  if (!res || !res.ok) return;
  const data = await res.json();
  if (life !== APP.life || APP.override) return;
  APP.topo = data.ok ? data : null;
  // 拓扑返回的名字比名表更权威（读的是这张图的真实元数据）
  const name = data.name && data.name.indexOf('Map_') !== 0 ? data.name : '';
  $('#topoInfo').textContent = data.ok
    ? (name || mapId) + ' · 平台 ' + data.platforms.length + ' 个 · 绳索 ' + data.ropes.length + ' 条'
    : '该地图暂无数据';
  if (data.ok && name) {
    const meta = MAPS.byId[mapId] || {id: mapId, name: name, street: data.street || '',
                                      street_src: '', has_model: false};
    if (!meta.name) meta.name = name;
    if (data.street && !meta.street) meta.street = data.street;
    renderMapName('#topoMapName', meta);
  }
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
  // C-290：瞬移统一开关（用户正在编辑时不被覆盖）
  if (!APP.tpTouched) {
    if ($('#inTpEnabled')) $('#inTpEnabled').checked = st.teleport_enabled !== false;
    set('#inTpKey2', st.teleport_key || '');
    set('#inTpDist', st.teleport_distance != null ? st.teleport_distance : 180);
    set('#inTpCd', st.teleport_cooldown_sec != null ? st.teleport_cooldown_sec : 0.55);
    set('#inTpSettle', st.teleport_settle_sec != null ? st.teleport_settle_sec : 0.39);
    renderTpHint(st);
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
  if (!APP.dualTouched) {
    set('#inCaptureSource', st.capture_source || 'local');
    set('#inInputSink', st.input_sink || 'local');
    const uvc = st.uvc || {};
    set('#inUvcIndex', uvc.device_index != null ? uvc.device_index : 0);
    set('#inUvcWidth', uvc.width != null ? uvc.width : 1920);
    set('#inUvcHeight', uvc.height != null ? uvc.height : 1080);
    set('#inUvcFps', uvc.fps != null ? uvc.fps : 60);
    set('#inUvcFourcc', uvc.fourcc != null ? uvc.fourcc : 'MJPG');
    if ($('#inUvcAutoCrop')) $('#inUvcAutoCrop').checked = !!uvc.auto_crop;
    set('#inUvcCrop', Array.isArray(uvc.crop) && uvc.crop.length === 4 ? uvc.crop.join(',') : '');
    syncUvcCropState();
    const ser = st.serial || {};
    set('#inSerialPort', ser.port || 'COM3');
    set('#inSerialBaud', ser.baud != null ? ser.baud : 921600);
  }
  // C-285：虚拟围栏设置回显
  if (!APP.fenceTouched) {
    const fc = st.fence_cfg || {};
    set('#inFenceMargin', fc.fence_margin_px != null ? fc.fence_margin_px : 80);
    set('#inFenceLeft', fc.fence_left_margin_px != null ? fc.fence_left_margin_px : '');
    set('#inFenceRight', fc.fence_right_margin_px != null ? fc.fence_right_margin_px : '');
    set('#inFenceRelease', fc.fence_release_extra_px != null ? fc.fence_release_extra_px : 70);
    // C-325：锚点巡逻范围回显
    set('#selPatrolRange', fc.patrol_range_mode || 'platform');
    set('#inPatrolLeft', fc.patrol_left_range_px != null ? fc.patrol_left_range_px : 220);
    set('#inPatrolRight', fc.patrol_right_range_px != null ? fc.patrol_right_range_px : 220);
  }
  // C-324：按键审计开关回显 + 最近一份文件名
  if ($('#inKeyAudit')) {
    const _ka = (st.key_audit || {});
    if (!APP.keyAuditTouched) { $('#inKeyAudit').checked = !!_ka.enabled; }
    if ($('#keyAuditLast')) {
      $('#keyAuditLast').textContent = _ka.last_file
        ? (_ka.last_file + '（' + (_ka.last_size_kb != null ? _ka.last_size_kb : 0) + ' KB）')
        : '还没有生成过';
    }
  }
  // C-325：锚点锁定状态（不受 fenceTouched 影响，始终回显）
  if ($('#anchorState')) {
    const _pm = st.patrol_range_mode || (st.fence_cfg || {}).patrol_range_mode || 'platform';
    const _fl = Number((st.fence_cfg || {}).patrol_left_range_px != null
      ? (st.fence_cfg || {}).patrol_left_range_px : 220);
    const _fr = Number((st.fence_cfg || {}).patrol_right_range_px != null
      ? (st.fence_cfg || {}).patrol_right_range_px : 220);
    if (_pm !== 'anchor_center') {
      $('#anchorState').textContent = '锚点：未启用（整台巡逻）';
    } else if (st.anchor_locked && st.anchor_center_x != null) {
      $('#anchorState').textContent = '锚点：x=' + st.anchor_center_x
        + ' 区间 [' + Math.round(st.anchor_center_x - _fl) + ', '
        + Math.round(st.anchor_center_x + _fr) + ']';
    } else {
      $('#anchorState').textContent = '锚点：已启用，等待锁定中点（角色站稳后自动锁）';
    }
  }
  // C-314：定期休息设置回显
  if (!APP.restTouched) {
    const rc = st.rest_cfg || {};
    if ($('#inRestEnabled')) $('#inRestEnabled').checked = !!rc.enabled;
    const gr = Array.isArray(rc.grind_minutes_range) && rc.grind_minutes_range.length >= 2
      ? rc.grind_minutes_range.join(', ') : '25, 45';
    const rr = Array.isArray(rc.rest_minutes_range) && rc.rest_minutes_range.length >= 2
      ? rc.rest_minutes_range.join(', ') : '3, 8';
    set('#inRestGrindRange', gr);
    set('#inRestExpPct', rc.exp_gain_target_pct != null ? rc.exp_gain_target_pct : 30);
    set('#inRestDurationRange', rr);
    set('#inRestSpot', rc.spot_preference || 'auto');
    set('#inRestSeekTimeout', rc.seek_timeout_sec != null ? rc.seek_timeout_sec : 15);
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
 ['#inFencePid', 'fenceTouched'], ['#inFenceBounds', 'fenceTouched'],
 ['#selPatrolRange', 'fenceTouched'], ['#inPatrolLeft', 'fenceTouched'],
 ['#inPatrolRight', 'fenceTouched']].forEach(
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
    const mapId = mapIdFromInput('#inMap')
      || String((APP.lastState && APP.lastState.map_id) || '').trim();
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

if ($('#inKeyAudit')) {
  $('#inKeyAudit').addEventListener('change', async () => {
    APP.keyAuditTouched = true;
    const on = !!$('#inKeyAudit').checked;
    await cmd('update_params', {key_audit_enabled: on});
    toast(on ? '已开启按键审计：下次运行写 logs/key_audit_*.jsonl'
             : '已关闭按键审计');
    APP.keyAuditTouched = false;
    await pullState();
  });
}

if ($('#btnPatrolSave')) {
  $('#btnPatrolSave').addEventListener('click', async () => {
    const mode = String($('#selPatrolRange').value || 'platform');
    const l = fenceNum('#inPatrolLeft', 220);
    const r = fenceNum('#inPatrolRight', 220);
    if (l != null && (l < 40 || l > 1200)) { alert('左半径需在 40~1200px'); return; }
    if (r != null && (r < 40 || r > 1200)) { alert('右半径需在 40~1200px'); return; }
    await cmd('update_params', {
      patrol_range_mode: mode,
      patrol_left_range_px: l == null ? 220 : l,
      patrol_right_range_px: r == null ? 220 : r,
    });
    APP.fenceTouched = false;
    toast('巡逻范围已保存（下次开局生效；中点可点「以当前位置设为中点」热重设）');
    await pullState();
  });
}

if ($('#btnAnchorSet')) {
  $('#btnAnchorSet').addEventListener('click', async () => {
    const res = await cmd('reset_patrol_anchor');
    if (res && res.ok) {
      toast('已请求：以当前位置重设巡逻中点（约 0.4s 后锁定）');
    } else {
      toast((res && res.error) || '重设失败（主程序未运行？）');
    }
  });
}

if ($('#btnFenceClear')) {
  $('#btnFenceClear').addEventListener('click', async () => {
    const mapId = mapIdFromInput('#inMap')
      || String((APP.lastState && APP.lastState.map_id) || '').trim();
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

/* ---------------- 瞬移统一开关（C-290） ---------------- */
function renderTpHint(st) {
  const el = $('#tpHint');
  if (!el) return;
  const on = st.teleport_enabled !== false;
  const key = (st.teleport_key || '').trim();
  const dist = Number(st.teleport_distance || 0);
  let msg;
  if (!on) msg = '当前：已关闭 —— 拓扑不生成瞬移边，PathFSM 全部过滤。';
  else if (!key) msg = '当前：开启但未配键位 —— 等同于关闭（PathFSM 会过滤全部瞬移边）。';
  else if (!(dist > 0)) msg = '当前：开启但距离 ≤ 0 —— 拓扑不会生成瞬移边。';
  else msg = '当前：生效中（键 ' + key + ' · ' + dist + 'px · 冷却 '
    + (st.teleport_cooldown_sec != null ? st.teleport_cooldown_sec : 0.55) + 's）。';
  el.textContent = msg;
}

['#inTpEnabled', '#inTpKey2', '#inTpDist', '#inTpCd', '#inTpSettle'].forEach((sel) => {
  const el = $(sel);
  if (!el) return;
  ['input', 'change'].forEach((ev) => el.addEventListener(ev, () => { APP.tpTouched = true; }));
});
if ($('#inTpEnabled')) {
  // 开关与键位/距离联动：关闭时输入框置灰（值仍保留，方便临时再开）
  $('#inTpEnabled').addEventListener('change', () => {
    const on = $('#inTpEnabled').checked;
    ['#inTpKey2', '#inTpDist', '#inTpCd', '#inTpSettle'].forEach((sel) => {
      const el = $(sel);
      if (el) el.disabled = !on;
    });
    APP.tpTouched = true;
  });
}
if ($('#btnTpSave')) {
  $('#btnTpSave').addEventListener('click', async () => {
    const payload = { teleport_enabled: $('#inTpEnabled') ? !!$('#inTpEnabled').checked : true };
    const key = ($('#inTpKey2').value || '').trim().toLowerCase();
    payload.teleport_key = key;
    const dist = Number($('#inTpDist').value);
    if (Number.isFinite(dist) && dist > 0) payload.teleport_distance = dist;
    const cd = Number($('#inTpCd').value);
    if (Number.isFinite(cd)) payload.teleport_cooldown_sec = cd;
    const settle = Number($('#inTpSettle').value);
    if (Number.isFinite(settle)) payload.teleport_settle_sec = settle;
    await cmd('update_params', { teleport: payload });
    APP.tpTouched = false;
    await pullState();
    // 距离/开关会改变拓扑边集合 → 立刻重载当前地图
    if (typeof loadTopology === 'function') await loadTopology();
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
 ['#inPotCd', 'inputTouched'], ['#inPotHz', 'inputTouched'],
 ['#inCaptureSource', 'dualTouched'], ['#inUvcIndex', 'dualTouched'],
 ['#inUvcWidth', 'dualTouched'], ['#inUvcHeight', 'dualTouched'],
 ['#inUvcFps', 'dualTouched'], ['#inUvcFourcc', 'dualTouched'],
 ['#inUvcAutoCrop', 'dualTouched'], ['#inUvcCrop', 'dualTouched'],
 ['#inInputSink', 'dualTouched'],
 ['#inSerialPort', 'dualTouched'], ['#inSerialBaud', 'dualTouched'],
 ['#inRestEnabled', 'restTouched'], ['#inRestGrindRange', 'restTouched'],
 ['#inRestExpPct', 'restTouched'], ['#inRestDurationRange', 'restTouched'],
 ['#inRestSpot', 'restTouched'], ['#inRestSeekTimeout', 'restTouched']].forEach(
  (p) => markTouched(p[0], p[1]));

function fmtSecMMSS(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0');
}

function renderRestStatus(st) {
  const pill = $('#pillRest');
  const hint = $('#restHint');
  const rc = st.rest_cfg || {};
  const rt = st.rest || {};
  const enabled = rt.enabled != null ? !!rt.enabled : !!rc.enabled;
  let text = '休息：未开启';
  let cls = 'pill';
  if (enabled) {
    const mode = String(rt.state || 'GRIND');
    const expNow = Number(rt.exp_gain_pct || 0);
    const expTgt = Number(rt.exp_target_pct != null ? rt.exp_target_pct : (rc.exp_gain_target_pct || 0));
    const expPart = expTgt > 0 ? ' · EXP ' + expNow.toFixed(1) + '%/' + expTgt.toFixed(0) + '%' : '';
    if (mode === 'RESTING') {
      text = '休息中：剩 ' + fmtSecMMSS(rt.rest_left_sec);
      cls = 'pill warn';
    } else if (mode === 'REST_SEEK') {
      text = '休息：前往安全点';
      cls = 'pill warn';
    } else if (mode === 'REST_EXIT') {
      text = '休息：脱离绳梯';
      cls = 'pill warn';
    } else if (mode === 'REST_RETURN') {
      text = '休息：返回原平台 #' + (rt.pre_rest_platform_id != null ? rt.pre_rest_platform_id : '-');
      cls = 'pill blue';
    } else if (rt.grind_left_sec != null) {
      text = '距下次休息 ' + fmtSecMMSS(rt.grind_left_sec) + expPart;
      cls = 'pill ok';
    } else {
      text = '休息：已开启（等待运行）';
      cls = 'pill blue';
    }
  }
  if (pill) {
    pill.textContent = text;
    pill.className = cls;
  }
  if (hint) {
    hint.textContent = '当前状态：' + text + (rt.cycles ? '（已休息 ' + rt.cycles + ' 轮）' : '');
  }
}

if ($('#btnRestSave')) {
  $('#btnRestSave').addEventListener('click', async () => {
    const gr = parseRange($('#inRestGrindRange').value, [25, 45]);
    const rr = parseRange($('#inRestDurationRange').value, [3, 8]);
    const expPct = Number($('#inRestExpPct').value);
    const seekTo = Number($('#inRestSeekTimeout').value);
    await cmd('update_params', {
      rest: {
        enabled: $('#inRestEnabled') ? !!$('#inRestEnabled').checked : false,
        grind_minutes_range: gr,
        exp_gain_target_pct: Number.isFinite(expPct) ? expPct : 0,
        rest_minutes_range: rr,
        spot_preference: $('#inRestSpot') ? $('#inRestSpot').value : 'auto',
        seek_timeout_sec: Number.isFinite(seekTo) ? seekTo : 15,
      },
    });
    APP.restTouched = false;
    await pullState();
  });
}

function syncUvcCropState() {
  const autoEl = $('#inUvcAutoCrop');
  const cropEl = $('#inUvcCrop');
  if (!autoEl || !cropEl) return;
  const on = !!autoEl.checked;
  cropEl.disabled = on;
  cropEl.title = on ? '已开启 auto_crop（关闭后手动裁剪坐标才生效）' : 'x,y,w,h 留空不裁';
}
if ($('#inUvcAutoCrop')) {
  $('#inUvcAutoCrop').addEventListener('change', syncUvcCropState);
}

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

if ($('#btnDualSave')) {
  $('#btnDualSave').addEventListener('click', async () => {
    const cropTxt = ($('#inUvcCrop') ? $('#inUvcCrop').value : '').trim();
    await cmd('update_params', {
      capture_source: $('#inCaptureSource').value,
      input_sink: $('#inInputSink').value,
      uvc: {
        device_index: Number($('#inUvcIndex').value || 0),
        width: Number($('#inUvcWidth').value || 1920),
        height: Number($('#inUvcHeight').value || 1080),
        fps: Number($('#inUvcFps').value || 60),
        fourcc: ($('#inUvcFourcc').value || 'MJPG').trim(),
        auto_crop: $('#inUvcAutoCrop') ? !!$('#inUvcAutoCrop').checked : false,
        crop: cropTxt || null,
      },
      serial: {
        port: ($('#inSerialPort').value || 'COM3').trim(),
        baud: Number($('#inSerialBaud').value || 921600),
      },
    });
    APP.dualTouched = false;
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
  // C-288：输入框里允许是关键字 → 先解析成标准 map_id（保证 btnStart 拿到编号）
  const rawMap = ($('#inMap').value || '').trim();
  const pickMap = mapIdFromInput('#inMap');
  if (rawMap && !pickMap) {
    toast('地图名未匹配：请从下拉选一项，或直接输入地图编号');
    return;
  }
  const params = {
    seconds: secRaw === '' ? '0' : Number(secRaw),
    map_id: pickMap,
    home_pid: ($('#inHome').value || '').trim(),
    dry_run: $('#inDry').checked,
    record_keys: $('#inKeyAudit') ? $('#inKeyAudit').checked : undefined,
  };
  await cmd('start', params);
  // C-295：**开始运行 = 明确选了这张图**，两端记忆一起写。
  // 旧实现只靠后端 `_start` 落盘 config，浏览器侧不动 —— 手输编号启动后，
  // 下次打开页面 localStorage 还是旧图，C-292 的浏览器优先又会把它顶回来。
  if (pickMap) rememberMapId(pickMap);
  APP.mapTouched = false;       // C-288：已按当前选择启动 → 允许轮询回显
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

/* ---------------- C-288：地图组合框绑定 ---------------- */
bindMapCombo('#inMap', '#inMapList', '#inMapName', 'overview');
bindMapCombo('#topoMap', '#topoMapList', '#topoMapName', 'topo');

$('#btnTopoLoad').addEventListener('click', async () => {
  APP.mapTouched = false;          // 明确按下载入 → 以输入框为准
  // C-295：**「载入地图」≠「选运行图」**。这里绝不写 `maple_last_map_id` ——
  // 那个键是"运行图"的记忆，只由 `applyMapPick`（选图/开始运行）写。
  // 旧实现在这里 `rememberMapId(_tid)`，于是"在拓扑页看了一眼结冰的平原Ⅱ"
  // 会变成"下次打开默认结冰的平原Ⅱ"，而 `maybeRestoreMapMemory` 又让
  // localStorage 压过后端 `config.last_map_id` —— 两处叠加就是记忆失效。
  await loadTopology();
});
$('#btnTopoReset').addEventListener('click', () => { TOPOVIEW.reset(); drawTopo(); });
if ($('#btnMapsRefresh')) {
  $('#btnMapsRefresh').addEventListener('click', async () => {
    await loadMapList(true);       // 后端 refresh=1 强制重建清单
    await loadTopology();
  });
}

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
  loadMapList();                    // C-288：先拉地图清单（下拉框数据源）
  restoreRememberedMap();           // C-291：打开页面先把记忆的地图填回空输入框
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
