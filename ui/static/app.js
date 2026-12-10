'use strict';
/* 9-DoF controller dashboard：实时仿真 / 比较 / 成绩单 / benchmark·调参。数据来自 ui/server.py 的 /api/*。
   实时仿真页的数据由 run.py 的实时通道（8781）经 server.py 转发：横轴 T = MuJoCo 窗口打开以来的总时间，不随循环 / 切换归零。 */

const $ = (s, el = document) => el.querySelector(s);
const S = {
  meta: null, runs: [], data: {}, sel: [], slot: {}, series: {}, jobs: [],
  tab: 'live', scen: 'S3_fig8', sig: 'pos', renderId: 0,
  live: { since: -1, session: null, rows: [], segs: {}, thinT: 0, info: null, ok: false, busy: false, sig: 'pos', synced: false,
          view: { span: 0, follow: true, range: null }, ovAt: 0, bound: false },
};
const MAX_SEL = 8;

const HELP = {
  static_pos_mm: '目标不动、没有外力时，TCP 的位置误差（S1 静止段的平均）',
  static_ori_deg: '同上，姿态误差',
  drift_deg_min: '目标不动时，多出来的 3 个冗余自由度会不会在零空间里慢慢漂（看命令值）',
  push_dev_mm: '在 TCP 上推 10 N 时最多被推开多少：越小越"硬"。只做参考——以后做柔顺任务时，软一点反而是想要的',
  push_residual_mm: '推完 3.8 s 后还剩多少误差（摩擦、静差造成的）',
  track_rms_mm: '跟踪运动目标（圆、8 字、转姿态、靠近限位）时的位置误差 RMS，取最差的场景',
  track_max_mm: '同上，整个过程中的最大误差',
  track_ori_rms_deg: '同上，姿态误差 RMS',
  settle_s: '目标跳一步以后，误差进入 1 mm / 0.5° 并且不再出来所需的时间',
  overshoot_pct: '阶跃时冲过目标多少（占阶跃大小的 %）',
  tau_peak_pct: '所有关节、所有场景里，力矩最大值占该关节上限的百分比（留余量给负载和加速）',
  sat_pct: '有关节力矩顶到上限的时间占比（应为 0）',
  hf_pct: '力矩里 20 Hz 以上的成分占上限的比例：大 = 抖、噪声被放大、电机发热',
  limit_margin_pct: '离关节限位最近的时候，还剩多少行程（占全行程的 %）',
  cyclic_deg: '同一个圆跑 6 圈，每圈回到起点时关节角相差多少（冗余漂移）',
  robust_ratio: 'plant 参数变了（质量、摩擦、延迟、转子惯量……controller 不知道）以后误差变成原来的几倍，取最差的扰动',
  comp_p99_us: '每个 1 kHz tick 的计算时间 p99；*_cpp 显示的是 C++ 核心的时间',
};
const SCEN_NAME = {
  S1_hold: 'S1 保持不动 + 推 10 N', S2_steps: 'S2 阶跃（平移 / 旋转）',
  'S3_circle_0.05': 'S3 水平画圆 0.05 m/s', 'S3_circle_0.10': 'S3 水平画圆 0.10 m/s', 'S3_circle_0.20': 'S3 水平画圆 0.20 m/s',
  S3_fig8: 'S3 竖直 8 字 + 姿态摆动', S4_orient: 'S4 位置不动、只转姿态', S5_limits: 'S5 逼近 wrist 限位', S6_cyclic: 'S6 同一个圆跑 6 圈',
};
const SCEN = {
  S1_hold: '目标静止 6 s，t = 2.0–2.2 s 在 TCP 上推 10 N。看静止精度、零空间漂移、被推以后能不能回来。',
  S2_steps: '平移 5 cm（x、z）和旋转 15°（绕 x、z），每步 1.5 s。看调节时间和超调。',
  'S3_circle_0.05': '水平圆 r = 8 cm，0.05 m/s。低速时摩擦的影响最大。',
  'S3_circle_0.10': '水平圆 r = 8 cm，0.10 m/s。鲁棒性测试也用这个场景。',
  'S3_circle_0.20': '水平圆 r = 8 cm，0.20 m/s。看高速跟踪。',
  S3_fig8: '竖直面 8 字 + 姿态 ±15° 摆动：位置和姿态一起跟踪。',
  S4_orient: 'TCP 位置不动，绕 x / y 倾斜 ±30°、绕工具轴转 ±90°：看 arm 和 wrist 怎么分工。',
  S5_limits: '倾斜 75°、绕工具轴转 170°，把 wrist 逼近限位：看限位余量和冗余怎么分配。',
  S6_cyclic: '同一个圆连续 6 圈：看关节会不会一圈圈漂走。',
};
const SIGNALS = [['pos', 'TCP 位置'], ['ori', 'TCP 姿态'], ['q', '关节角'], ['tau', '关节力矩'], ['err', '误差来源']];
const JOINT_LABEL = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7', 'J8 wrist pitch', 'J9 wrist roll'];

// ---------------------------------------------------------------- 小工具
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = v => (v === null || v === undefined) ? NaN : v === 'inf' ? Infinity : v === '-inf' ? -Infinity : +v;
function fmt(v) {
  v = num(v);
  if (Number.isNaN(v)) return '—';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  const a = Math.abs(v);
  return v.toFixed(a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3);
}
function cmpThr(dir, thr, v) {
  if (thr === null || thr === undefined) return null;
  v = num(v);
  if (Number.isNaN(v) || !Number.isFinite(v)) return false;
  return dir === '<' ? v < thr : dir === '<=' ? v <= thr : v > thr;
}
const passes = (key, v) => { const m = S.meta.metrics[key]; return cmpThr(m.dir, m.thr, v); };
async function api(path, body) {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok || (j && j.error)) throw new Error(j.error || r.statusText);
  return j;
}
const store = {
  get(k, d) { try { const v = localStorage.getItem('armctrl.' + k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('armctrl.' + k, JSON.stringify(v)); } catch { /* 隐私模式 */ } },
};
const col = (a, j) => a.map(r => r[j]);

// ---------------------------------------------------------------- Plotly 公共部分
const CFG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'] };
function axis(extra = {}) {
  const g = css('--grid');
  return Object.assign({ gridcolor: g, zerolinecolor: g, linecolor: g, tickcolor: g, automargin: true }, extra);
}
function layout(extra = {}) {
  const { xaxis, yaxis, ...rest } = extra;
  return Object.assign({
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: { color: css('--text'), size: 12, family: getComputedStyle(document.body).fontFamily },
    margin: { l: 56, r: 16, t: 10, b: 42 }, xaxis: axis(xaxis), yaxis: axis(yaxis),
    legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { size: 11 } },
    hoverlabel: { bgcolor: css('--panel'), bordercolor: css('--border'), font: { color: css('--text') } },
  }, rest);
}
const plot = (id, traces, lay) => Plotly.react(id, traces, lay, CFG);
function emptyPlot(id, msg, height) {
  if (height) document.getElementById(id).style.height = height + 'px';
  plot(id, [], layout({ height, xaxis: { visible: false }, yaxis: { visible: false },
    annotations: [{ text: msg, showarrow: false, font: { color: css('--text2') }, xref: 'paper', yref: 'paper', x: 0.5, y: 0.5 }] }));
}

// ---------------------------------------------------------------- 选择（run × controller）
const key = (tag, ctrl) => `${tag}::${ctrl}`;
const parseKey = k => { const i = k.indexOf('::'); return { tag: k.slice(0, i), ctrl: k.slice(i + 2) }; };
const LIVE = '__live__';                                   // 实时仿真的数据源（不是某个 run）
const label = k => {
  if (k === LIVE) return S.live.info ? S.live.info.controller.replace('controllers/', '') : '实际';
  const { tag, ctrl } = parseKey(k); return `${ctrl.replace('controllers/', '')} · ${tag}`;
};
const color = k => css(k === LIVE ? '--s1' : `--s${S.slot[k] || 8}`);
function assignSlot(k) {
  if (S.slot[k]) return;
  const used = new Set(S.sel.map(x => S.slot[x]));
  for (let i = 1; i <= MAX_SEL; i++) if (!used.has(i)) { S.slot[k] = i; return; }
}
function setSelection(keys) {
  S.sel = [];
  S.slot = {};
  for (const k of keys.slice(0, MAX_SEL)) { assignSlot(k); S.sel.push(k); }
  store.set('sel', S.sel);
}
async function toggle(k, on) {
  if (on && !S.sel.includes(k)) {
    if (S.sel.length >= MAX_SEL) { alert(`最多同时比较 ${MAX_SEL} 个`); renderRuns(); return; }
    assignSlot(k);
    S.sel.push(k);
  } else if (!on) {
    S.sel = S.sel.filter(x => x !== k);
    delete S.slot[k];
  }
  store.set('sel', S.sel);
  await refresh();
}
async function ensureRun(tag) {
  if (!S.data[tag]) S.data[tag] = await api(`/api/run?tag=${encodeURIComponent(tag)}`);
  return S.data[tag];
}
function simText(meta) {
  const sim = meta.sim || {};
  const ks = Object.keys(sim);
  return ks.length ? ks.map(k => `${k}=${sim[k]}`).join('  ') : '默认仿真配置';
}

function renderRuns() {
  const el = $('#runs');
  el.innerHTML = S.runs.map(r => {
    const rows = r.controllers.map(c => {
      const k = key(r.tag, c);
      const on = S.sel.includes(k);
      const p = r.params && r.params[c] && Object.keys(r.params[c]).length ? '调好的参数' : '默认参数';
      return `<label><input type="checkbox" data-k="${esc(k)}" ${on ? 'checked' : ''}>
        <span class="sw" style="background:${on ? color(k) : 'transparent'};border:1px solid var(--border)"></span>
        ${esc(c.replace('controllers/', ''))} <span class="muted small">（${p}）</span></label>`;
    }).join('');
    return `<div class="run"><div class="tag">${esc(r.tag)}</div>
      <div class="date">${esc(r.date || '')}${r.robust === false ? ' · 无鲁棒性测试' : ''}${r.has_series ? '' : ' · 无曲线数据'}</div>
      <div class="simtxt">${esc(simText(r))}</div>${rows}</div>`;
  }).join('') || '<p class="muted">results/ 里还没有 benchmark 结果。去「运行」页跑一次。</p>';
  el.querySelectorAll('input[type=checkbox]').forEach(cb => cb.addEventListener('change', () => toggle(cb.dataset.k, cb.checked)));
}

// ---------------------------------------------------------------- 成绩单
function metricsOf(k) {
  const { tag, ctrl } = parseKey(k);
  return S.data[tag] && S.data[tag].metrics[ctrl];
}
function passCount(card) {
  let ok = 0, all = 0;
  for (const m of S.meta.metric_order) {
    if (S.meta.metrics[m].thr === null || card[m] === null || card[m] === undefined) continue;
    all++;
    if (passes(m, card[m])) ok++;
  }
  return { ok, all };
}
function renderScore() {
  const sel = S.sel.filter(metricsOf);
  if (!sel.length) {
    $('#tiles').innerHTML = '';
    $('#scoretable').innerHTML = '<p class="muted">在左边勾选要比较的 controller。</p>';
    emptyPlot('ratiochart', '没有选择');
    emptyPlot('robustchart', '没有选择');
    return;
  }
  // 顶部小卡片：每个 controller 及格几项
  $('#tiles').innerHTML = sel.map(k => {
    const card = metricsOf(k).card, { ok, all } = passCount(card);
    return `<div class="tile"><div class="name"><span class="sw" style="background:${color(k)}"></span>${esc(label(k))}</div>
      <div class="big">${ok}<small> / ${all} 项及格</small></div>
      <div class="bar"><div style="width:${all ? ok / all * 100 : 0}%"></div></div>
      <div class="sub">跟踪 RMS ${fmt(card.track_rms_mm)} mm · 鲁棒 ${fmt(card.robust_ratio)}×</div></div>`;
  }).join('');

  // 成绩单表格
  const M = S.meta.metrics;
  let h = '<table class="score"><thead><tr><th>指标</th><th>及格线</th>' +
    sel.map(k => `<th><span class="sw" style="background:${color(k)}"></span>${esc(label(k))}</th>`).join('') + '</tr></thead><tbody>';
  for (const m of S.meta.metric_order) {
    const d = M[m];
    const thr = d.thr === null ? '参考' : `${d.dir} ${d.thr} ${d.unit}`;
    h += `<tr><td class="lab">${esc(d.label)}<span class="help" title="${esc(HELP[m] || '')}">?</span><div class="src">${esc(d.src)}</div></td><td class="thr">${esc(thr)}</td>`;
    for (const k of sel) {
      const v = metricsOf(k).card[m], p = passes(m, v);
      const cls = p === null ? 'ref' : p ? 'pass' : 'fail';
      const icon = p === null ? '' : p ? '<span class="ok">✓</span> ' : '<span class="bad">✗</span> ';
      h += `<td class="${cls}">${icon}${fmt(v)} <span class="muted small">${esc(d.unit)}</span></td>`;
    }
    h += '</tr>';
  }
  h += '<tr class="sum"><td>及格项</td><td></td>' + sel.map(k => { const { ok, all } = passCount(metricsOf(k).card); return `<td>${ok} / ${all}</td>`; }).join('') + '</tr>';
  $('#scoretable').innerHTML = h + '</tbody></table>';

  // 离及格线多远（比值，对数轴）
  const keys = S.meta.metric_order.filter(m => M[m].thr !== null).reverse();
  const LO = 0.013, HI = 50;                 // 0 值画成一小截（轴从 0.01 开始）
  const ratio = (m, v) => {
    v = num(v);
    const d = M[m];
    if (Number.isNaN(v)) return null;
    if (!Number.isFinite(v)) return HI;
    let r;
    if (d.dir === '>') r = v > 0 ? d.thr / v : HI;
    else r = d.thr > 0 ? v / d.thr : (v <= 0 ? LO : HI);
    return Math.min(HI, Math.max(LO, r));
  };
  const traces = sel.map(k => {
    const card = metricsOf(k).card;
    return {
      type: 'bar', orientation: 'h', name: label(k), y: keys.map(m => M[m].label), x: keys.map(m => ratio(m, card[m])),
      marker: { color: color(k), line: { color: css('--panel'), width: 1 } },
      customdata: keys.map(m => `${fmt(card[m])} ${M[m].unit}（及格线 ${M[m].dir} ${M[m].thr}）`),
      hovertemplate: '%{y}<br>' + esc(label(k)) + '：%{customdata}<extra></extra>',
    };
  });
  plot('ratiochart', traces, layout({
    barmode: 'group', bargap: 0.25, bargroupgap: 0.05, showlegend: sel.length > 1,
    xaxis: { type: 'log', range: [-2, Math.log10(HI)], title: { text: '指标 ÷ 及格线（← 越好）' }, tickvals: [0.013, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50], ticktext: ['≈0', '0.05', '0.1', '0.2', '0.5', '1 = 及格线', '2', '5', '10', '20', '≥50'] },
    yaxis: { automargin: true },
    shapes: [{ type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: css('--bad'), width: 2 } }],
    margin: { l: 10, r: 16, t: 30, b: 50 },
  }));

  // 鲁棒性热力图
  const rsel = sel.filter(k => Object.keys(metricsOf(k).robust || {}).length);
  if (!rsel.length) {
    emptyPlot('robustchart', '选中的 run 都没有跑鲁棒性测试');
    $('#robustnote').textContent = '';
    return;
  }
  const P = S.meta.perturb;
  const z = P.map(p => rsel.map(k => { const r = (metricsOf(k).robust || {})[p]; return r ? Math.min(5, num(r.ratio)) : null; }));
  const ann = [];
  P.forEach((p, i) => rsel.forEach((k, j) => {
    const r = (metricsOf(k).robust || {})[p];
    if (!r) return;
    const v = num(r.ratio), bad = !(v < 2);
    ann.push({ x: j, y: i, text: `${fmt(v)}×${bad ? ' ✗' : ''}`, showarrow: false,
      font: { size: 12, color: Math.min(5, v) > 3 ? '#ffffff' : '#191919' } });
  }));
  plot('robustchart', [{
    type: 'heatmap', z, x: rsel.map((k, j) => j), y: P.map((p, i) => i), zmin: 1, zmax: 5, xgap: 2, ygap: 2,
    colorscale: [[0, '#eef5fe'], [0.25, '#9dc8f7'], [0.5, '#519ced'], [0.75, '#2370cd'], [1, '#0e3d7e']],
    colorbar: { title: { text: '倍' }, tickvals: [1, 2, 3, 4, 5], ticktext: ['1×', '2× 及格线', '3×', '4×', '≥5×'], outlinewidth: 0 },
    customdata: P.map(p => rsel.map(k => `${p} · ${label(k)}`)), hovertemplate: '%{customdata}<br>退化 %{z:.2f}×<extra></extra>',
  }], layout({
    xaxis: { tickvals: rsel.map((k, j) => j), ticktext: rsel.map(label), side: 'top', showgrid: false },
    yaxis: { tickvals: P.map((p, i) => i), ticktext: P, autorange: 'reversed', showgrid: false },
    annotations: ann, margin: { l: 10, r: 10, t: 40, b: 10 }, height: 60 + 38 * P.length,
  }));
  const calib = S.meta.calib.map(c => `${c}：` + rsel.map(k => { const r = (metricsOf(k).robust || {})[c]; return `${label(k)} ${r ? fmt(r.ratio) + '×' : '—'}`; }).join('，')).join('；');
  $('#robustnote').textContent = `只做参考（不计入退化比）：${calib}。标定误差 IK 看不到，只能靠标定消除。`;
}

// ---------------------------------------------------------------- 比较：期望 vs 实际
const SERIES_MAX = 1200;                         // 每条线最多画这么多点（长场景抽稀，SVG 才不卡）
async function getSeries(k, scen) {
  const id = `${k}|${scen}`;
  if (!(id in S.series)) {
    const { tag, ctrl } = parseKey(k);
    let s = null;
    try { s = await api(`/api/series?tag=${encodeURIComponent(tag)}&ctrl=${encodeURIComponent(ctrl)}&scenario=${encodeURIComponent(scen)}`); }
    catch { s = null; }
    if (s && s.t && s.t.length > SERIES_MAX) {
      const step = Math.ceil(s.t.length / SERIES_MAX), n = s.t.length;
      for (const f of Object.keys(s)) if (Array.isArray(s[f]) && s[f].length === n) s[f] = s[f].filter((_, i) => i % step === 0);
    }
    S.series[id] = s;
  }
  return S.series[id];
}

const SIG_NOTE = {
  pos: '虚线 = 场景给的目标轨迹，彩色实线 = 每个 controller 的实际 TCP（相对起点，mm）。x / y / z 的范围是几十毫米，1 mm 的误差在前三张图上看不出来，看第四张误差图。',
  ori: 'TCP 姿态用"绕世界 x / y / z 轴转了多少度（相对起始姿态）"表示。虚线 = 目标，彩色实线 = 实际。第四张是姿态误差。',
  q: '实线 = 实际关节角，同色虚线 = 这个 controller 发给驱动器的关节角命令。两条线之间的差 = 驱动器没跟上（伺服误差）。OSC 是力矩控制、没有关节角命令，所以它的虚线和实线重合。红色点线 = 关节限位（离得近才画）。',
  tau: '实线 = 实际作用在关节上的力矩（限幅后），同色虚线 = 力矩命令（限幅前）。仿真里两条线只在力矩顶到上限时分开；真机上实线会换成测到的力矩。红色点线 = 力矩上限（用到一半以上才画）。',
  err: 'TCP 误差拆成三部分，用来找问题出在哪一层：IK 误差 = controller 自己算的参考轨迹没到位（限位、奇异、速度限幅）；arm / wrist 伺服误差 = 驱动器没跟上参考（换算成 TCP 上的 mm）。OSC 没有关节参考，两项伺服误差约等于 0。',
};

function errLines(f, maxv, scen) {
  // 及格线：只有和曲线同一个量级时才画（否则纵轴被拉开，曲线压成一条线），否则写进标题
  const track = S.meta.track_scenarios.includes(scen);
  let thr = null;
  if (f === 'pos') thr = track ? [5, '最大误差及格线 5 mm'] : scen === 'S1_hold' ? [0.5, '静止及格线 0.5 mm'] : scen === 'S2_steps' ? [1, '调节带 1 mm'] : null;
  if (f === 'ori') thr = scen === 'S1_hold' ? [0.2, '静止及格线 0.2°'] : scen === 'S2_steps' ? [0.5, '调节带 0.5°'] : null;
  if (!thr) return { lines: [], extra: '' };
  return thr[0] <= 2.5 * maxv ? { lines: [thr], extra: '' } : { lines: [], extra: `（${thr[1]}，远在图上方）` };
}

function buildPanels(sig, have, ser, scen = S.scen) {
  const r0 = ser[have[0]];
  const ln = (k, y, what = '', dash = false) => ({
    type: 'scatter', mode: 'lines', x: ser[k].t, y, name: label(k),
    line: { color: color(k), width: dash ? 1.5 : 2, dash: dash ? 'dash' : 'solid' },
    hovertemplate: `${esc(label(k))}${what ? ' ' + what : ''}：%{y:.3f}<extra></extra>`,
  });
  const des = y => ({ type: 'scatter', mode: 'lines', x: r0.t, y, name: '期望',
    line: { color: css('--text'), width: 1.5, dash: 'dash' }, hovertemplate: '期望：%{y:.3f}<extra></extra>' });
  const maxOf = f => Math.max(0, ...have.map(k => Math.max(...ser[k][f].filter(Number.isFinite))));

  if (sig === 'pos' || sig === 'ori') {
    const P = sig === 'pos', unit = P ? 'mm' : '°';
    const f = P ? 'x' : 'r', ft = P ? 'x_tgt' : 'r_tgt', ef = P ? 'pos' : 'ori';
    const base = P ? (r0.base || r0.x_tgt[0]) : [0, 0, 0];     // 实时：起点固定，不随窗口滚动
    const conv = (v, i) => P ? (v - base[i]) * 1e3 : v;
    const panels = [0, 1, 2].map(i => ({
      title: P ? `TCP ${'xyz'[i]}（相对起点）` : `绕世界 ${'xyz'[i]} 轴转了多少（相对起始姿态）`, unit,
      traces: [...have.map(k => ln(k, ser[k][f].map(r => conv(r[i], i)))), des(r0[ft].map(r => conv(r[i], i)))],
    }));
    const { lines, extra } = errLines(ef, maxOf(ef), scen);
    panels.push({ title: `${P ? 'TCP 位置误差' : 'TCP 姿态误差'} = |期望 − 实际|${extra}`, unit, traces: have.map(k => ln(k, ser[k][ef], '误差')),
      y: { rangemode: 'tozero' }, lines });
    return { panels, cols: 1 };
  }
  if (sig === 'q' || sig === 'tau') {
    const Q = sig === 'q', d = Q ? 180 / Math.PI : 1, unit = Q ? '°' : 'N·m';
    const fa = Q ? 'q' : 'tau', fc = Q ? 'q_cmd' : 'tau_cmd';
    const panels = JOINT_LABEL.map((name, j) => {
      const traces = [];
      for (const k of have) {
        traces.push(ln(k, col(ser[k][fc], j).map(v => v * d), '命令', true));
        traces.push(ln(k, col(ser[k][fa], j).map(v => v * d), '实际'));
      }
      let mn = Infinity, mx = -Infinity;
      for (const k of have) for (const r of ser[k][fa]) { const v = r[j] * d; if (v < mn) mn = v; if (v > mx) mx = v; }
      const lines = [];
      let title = name;
      if (Q) {
        const lo = r0.q_lo[j] * d, hi = r0.q_hi[j] * d, near = 0.15 * (hi - lo);
        if (mn - lo < near) lines.push([lo, `下限 ${fmt(lo)}°`]);
        if (hi - mx < near) lines.push([hi, `上限 ${fmt(hi)}°`]);
      } else {
        const lim = r0.tau_max[j];
        title = `${name}（上限 ±${fmt(lim)} N·m）`;
        if (mx > 0.5 * lim) lines.push([lim, '上限']);
        if (mn < -0.5 * lim) lines.push([-lim, '下限']);
      }
      return { title, unit, traces, lines };
    });
    return { panels, cols: 3 };
  }
  // err
  const tcp = errLines('pos', maxOf('pos'), scen);
  return {
    cols: 2, panels: [
      { title: `TCP 位置误差（总）${tcp.extra}`, unit: 'mm', traces: have.map(k => ln(k, ser[k].pos)), y: { rangemode: 'tozero' }, lines: tcp.lines },
      { title: 'IK 误差：参考轨迹本身没到位', unit: 'mm', traces: have.map(k => ln(k, ser[k].ik)), y: { rangemode: 'tozero' } },
      { title: 'arm 伺服误差：Flexiv J1–J7 没跟上', unit: 'mm', traces: have.map(k => ln(k, ser[k].arm)), y: { rangemode: 'tozero' } },
      { title: 'wrist 伺服误差：高擎 J8–J9 没跟上', unit: 'mm', traces: have.map(k => ln(k, ser[k].wrist)), y: { rangemode: 'tozero' } },
    ],
  };
}

// opt（实时页用）：xrange = 横轴范围；vlines = [{x, text, strong}] 竖线（切换 / 下一圈）；xOnly = 拖动只缩放时间轴
function drawGrid(id, panels, cols, opt = {}) {
  const rows = Math.ceil(panels.length / cols);
  const rowH = cols === 1 ? 210 : 250, H = rows * rowH + 60;
  document.getElementById(id).style.height = H + 'px';     // 容器跟着图的高度走（CSS 默认 300px）
  const lay = layout({
    showlegend: false, hovermode: 'x unified', height: H,
    grid: { rows, columns: cols, pattern: 'independent', roworder: 'top to bottom', ygap: 0.34, xgap: cols > 1 ? 0.09 : 0 },
    margin: { l: 50, r: 16, t: 28, b: 46 }, annotations: [], shapes: [],
  });
  const traces = [];
  panels.forEach((p, i) => {
    const sx = i ? String(i + 1) : '';
    const bottom = i >= panels.length - cols;
    for (const t of p.traces) traces.push(Object.assign({}, t, { xaxis: 'x' + sx, yaxis: 'y' + sx }));
    const xa = { showticklabels: bottom };
    if (i) xa.matches = 'x';                                  // 所有小图的时间轴一起缩放
    if (bottom) xa.title = { text: opt.xtitle || 't (s)' };
    if (opt.xrange) xa.range = opt.xrange;
    lay['xaxis' + sx] = axis(xa);
    lay['yaxis' + sx] = axis(Object.assign(opt.xOnly ? { fixedrange: true } : {}, p.y || {}));
    for (const v of opt.vlines || []) {
      lay.shapes.push({ type: 'line', xref: 'x' + sx, x0: v.x, x1: v.x, yref: `y${sx} domain`, y0: 0, y1: 1,
        line: { color: css('--text2'), width: v.strong ? 1.5 : 0.7, dash: v.strong ? 'longdash' : 'dot' } });
      if (v.text && i === 0) lay.annotations.push({ text: esc(v.text), xref: 'x', yref: 'y domain', x: v.x, y: v.y || 0.98, xanchor: 'left', yanchor: 'top',
        showarrow: false, font: { size: 10, color: css(v.strong ? '--text' : '--text2') }, bgcolor: css('--panel'), opacity: 0.9 });
    }
    lay.annotations.push({ text: `<b>${esc(p.title)}</b>  <span style="color:${css('--text2')}">${esc(p.unit)}</span>`, xref: `x${sx} domain`, yref: `y${sx} domain`, x: 0, y: 1.02,
      xanchor: 'left', yanchor: 'bottom', showarrow: false, font: { size: 12, color: css('--text') } });
    for (const [y, text] of p.lines || []) {
      lay.shapes.push({ type: 'line', xref: `x${sx} domain`, x0: 0, x1: 1, yref: 'y' + sx, y0: y, y1: y, line: { color: css('--bad'), width: 1.2, dash: 'dot' } });
      lay.annotations.push({ text: esc(text), xref: `x${sx} domain`, yref: 'y' + sx, x: 1, y, xanchor: 'right', yanchor: 'bottom', showarrow: false, font: { size: 10, color: css('--bad') } });
    }
  });
  plot(id, traces, lay);
}

const lineIcon = (c, dash) => `<svg width="30" height="10" aria-hidden="true"><line x1="1" y1="5" x2="29" y2="5" stroke="${c}" stroke-width="${dash ? 2 : 3}" ${dash ? 'stroke-dasharray="5 3"' : ''} stroke-linecap="round"/></svg>`;
function legendHtml(sig, have) {
  const items = [];
  if (sig === 'pos' || sig === 'ori') items.push(`<span class="li">${lineIcon(css('--text'), true)}期望（场景目标）</span>`);
  for (const k of have) items.push(`<span class="li">${lineIcon(color(k))}${esc(label(k))}</span>`);
  if (sig === 'q') items.push(`<span class="li muted">${lineIcon(css('--text2'), true)}同色虚线 = 这个 controller 的关节角命令</span>`);
  if (sig === 'tau') items.push(`<span class="li muted">${lineIcon(css('--text2'), true)}同色虚线 = 力矩命令（限幅前）</span>`);
  return items.join('');
}

async function renderCompare() {
  const token = ++S.renderId;
  const scSel = $('#cmp-scen');
  scSel.innerHTML = S.meta.scenarios.map(s => `<option value="${esc(s)}" ${s === S.scen ? 'selected' : ''}>${esc(SCEN_NAME[s] || s)}</option>`).join('');
  scSel.onchange = () => { S.scen = scSel.value; store.set('scen', S.scen); renderCompare(); };
  $('#cmp-desc').textContent = SCEN[S.scen] || '';
  $('#cmp-sig').innerHTML = SIGNALS.map(([k, n]) => `<button data-k="${k}" class="${k === S.sig ? 'active' : ''}">${n}</button>`).join('');
  $('#cmp-sig').querySelectorAll('button').forEach(b => b.onclick = () => { S.sig = b.dataset.k; store.set('sig', S.sig); renderCompare(); });
  const sigName = SIGNALS.find(s => s[0] === S.sig)[1];
  $('#cmp-title').textContent = `${sigName}${S.sig === 'err' ? '' : '：期望 vs 实际'} · ${SCEN_NAME[S.scen] || S.scen}`;
  $('#cmp-note').textContent = SIG_NOTE[S.sig];

  const sel = S.sel.filter(metricsOf);
  const ser = {};
  await Promise.all(sel.map(async k => { ser[k] = await getSeries(k, S.scen); }));
  if (token !== S.renderId) return;                          // 用户已经点了别的
  const have = sel.filter(k => ser[k] && ser[k].t && ser[k].tau && ser[k].t.length);
  const miss = sel.filter(k => !have.includes(k));
  $('#cmp-missing').classList.toggle('hidden', !miss.length);
  $('#cmp-missing').textContent = miss.length ? `这些结果没有曲线数据（旧版 benchmark 跑的），在「运行」页用同样的设置重跑一次即可：${miss.map(label).join('，')}` : '';
  $('#cmp-legend').innerHTML = legendHtml(S.sig, have);

  if (!have.length) emptyPlot('cmp-chart', sel.length ? '选中的结果都没有曲线数据' : '在左边勾选要比较的 controller', 320);
  else { const { panels, cols } = buildPanels(S.sig, have, ser); drawGrid('cmp-chart', panels, cols); }
  renderScenTable(sel);
}

// 这个场景的简表：列 = 指标（表头写及格线），行 = controller
function scenCols(scen) {
  const M = S.meta.metrics;
  const track = S.meta.track_scenarios.includes(scen);
  const C = (k, name, unit, thrKey) => { const m = thrKey ? M[thrKey] : null; return { k, name, unit, thr: m ? m.thr : null, dir: m ? m.dir : null, help: thrKey ? HELP[thrKey] : '' }; };
  const cols = [
    C('pos_rms_mm', '位置误差 RMS', 'mm', track ? 'track_rms_mm' : null),
    C('pos_max_mm', '位置误差 max', 'mm', track ? 'track_max_mm' : null),
    C('ori_rms_deg', '姿态误差 RMS', '°', track ? 'track_ori_rms_deg' : null),
    C('ori_max_deg', '姿态误差 max', '°', null),
  ];
  if (scen === 'S1_hold') cols.push(C('static_pos_mm', '静止位置误差', 'mm', 'static_pos_mm'), C('static_ori_deg', '静止姿态误差', '°', 'static_ori_deg'),
    C('drift_deg_min', '零空间漂移', '°/min', 'drift_deg_min'), C('push_dev_mm', '推 10 N 最大偏移', 'mm', 'push_dev_mm'));
  if (scen === 'S2_steps') cols.push(C('settle_s', '调节时间', 's', 'settle_s'), C('overshoot_pct', '超调', '%', 'overshoot_pct'));
  if (scen === 'S6_cyclic') cols.push(C('cyclic_deg', '6 圈后关节漂移', '°', 'cyclic_deg'));
  cols.push(C('tau_peak_pct', '力矩峰值 / 上限', '%', 'tau_peak_pct'), C('sat_pct', '力矩顶到上限的时间', '%', 'sat_pct'),
    C('hf_pct', '力矩高频抖动', '%', 'hf_pct'), C('limit_margin_pct', '最小限位余量', '%', 'limit_margin_pct'));
  return cols;
}
function renderScenTable(sel) {
  if (!sel.length) { $('#cmp-table').innerHTML = '<p class="muted">在左边勾选要比较的 controller。</p>'; return; }
  const cols = scenCols(S.scen);
  let h = '<table class="score cmp"><thead><tr><th>controller</th>' + cols.map(c =>
    `<th title="${esc(c.help)}">${esc(c.name)}<div class="thr">${c.thr === null ? '参考' : `${c.dir} ${c.thr} ${esc(c.unit)}`}</div></th>`).join('') +
    '<th>及格</th></tr></thead><tbody>';
  for (const k of sel) {
    const m = metricsOf(k).scenarios[S.scen] || {};
    let ok = 0, all = 0;
    h += `<tr><td><span class="sw" style="background:${color(k)}"></span> ${esc(label(k))}</td>`;
    for (const c of cols) {
      const v = m[c.k], p = cmpThr(c.dir, c.thr, v);
      if (p !== null) { all++; if (p) ok++; }
      const cls = p === null ? 'ref' : p ? 'pass' : 'fail';
      const icon = p === null ? '' : p ? '<span class="ok">✓</span> ' : '<span class="bad">✗</span> ';
      const jt = c.k === 'limit_margin_pct' && m.limit_joint !== undefined ? ` <span class="muted small">${JOINT_LABEL[m.limit_joint].split(' ')[0]}</span>` : '';
      h += `<td class="${cls}">${icon}${fmt(v)}${jt}</td>`;
    }
    h += `<td><b>${ok} / ${all}</b></td></tr>`;
  }
  $('#cmp-table').innerHTML = h + '</tbody></table>';
}

// ---------------------------------------------------------------- 运行
function paramOptions(ctrl, withDefault = true) {
  const name = ctrl.replace('controllers/', '').replace('.py', '');
  const files = S.meta.param_files;
  const guess = files.find(f => f === `results/tuned/${name.replace('_cpp', '')}.json`);
  return (withDefault ? `<option value="">默认参数</option>` : '') +
    files.map(f => `<option value="${esc(f)}" ${f === guess ? 'selected' : ''}>${esc(f.replace('results/', ''))}</option>`).join('');
}
function simBox(el) {
  const f = S.meta.sim_fields;
  el.innerHTML = `<b class="small">仿真配置</b>
    <label class="small">mount <select data-k="mount"><option value="">0（默认）</option><option value="90">90</option></select></label>
    <label class="small">wrist_kp <input data-k="wrist_kp" placeholder="${esc(f.wrist_kp)}" title="N·m/rad（高擎的 Nm/圈 ÷ 2π）"></label>
    <label class="small">wrist_kd <input data-k="wrist_kd" placeholder="${esc(f.wrist_kd)}" title="N·m·s/rad"></label>
    <label class="small">delay_steps <input data-k="delay_steps" class="num" placeholder="${esc(f.delay_steps)}"></label>
    <button class="ghost" data-act="matched" title="ω = 40 rad/s、ζ = 0.7，空 EE">填入匹配增益</button>
    <button class="ghost" data-act="hw" title="hightorque_s2 实测推荐值">恢复硬件增益</button>
    <label class="small">其他 <input data-k="_extra" class="wide" placeholder="key=value，空格分开，例如 friction_scale=2"></label>`;
  el.querySelector('[data-act=matched]').onclick = () => { el.querySelector('[data-k=wrist_kp]').value = S.meta.matched_gains.wrist_kp; el.querySelector('[data-k=wrist_kd]').value = S.meta.matched_gains.wrist_kd; };
  el.querySelector('[data-act=hw]').onclick = () => { el.querySelector('[data-k=wrist_kp]').value = ''; el.querySelector('[data-k=wrist_kd]').value = ''; };
}
function getSim(el) {
  const sim = {};
  el.querySelectorAll('[data-k]').forEach(i => {
    const v = i.value.trim();
    if (!v) return;
    if (i.dataset.k === '_extra') v.split(/\s+/).forEach(kv => { const [k, x] = kv.split('='); if (k && x) sim[k] = x; });
    else sim[i.dataset.k] = v;
  });
  return sim;
}
function renderRunForms() {
  const C = S.meta.controllers;
  const pre = new Set(['qp', 'osc']);
  $('#bm-ctrls').innerHTML = C.map(c => `<div class="c"><label><input type="checkbox" data-c="${esc(c)}" ${pre.has(c) ? 'checked' : ''}> ${esc(c.replace('controllers/', ''))}</label>
    <select data-p="${esc(c)}">${paramOptions(c)}</select></div>`).join('');
  simBox($('#bm-sim'));
  simBox($('#tn-sim'));
  $('#tn-ctrl').innerHTML = C.map(c => `<option>${esc(c)}</option>`).join('');
}
async function submit(body, btn) {
  btn.disabled = true;
  try { await api('/api/jobs', body); await pollJobs(); }
  catch (e) { alert(e.message); }
  finally { btn.disabled = false; }
}
function bindRunButtons() {
  $('#bm-go').onclick = () => {
    const ctrls = [...document.querySelectorAll('#bm-ctrls [data-c]')].filter(x => x.checked).map(x => x.dataset.c);
    const params = {};
    ctrls.forEach(c => { const v = document.querySelector(`#bm-ctrls [data-p="${CSS.escape(c)}"]`).value; if (v) params[c] = v; });
    submit({ kind: 'benchmark', controllers: ctrls, params, sim: getSim($('#bm-sim')), robust: $('#bm-robust').checked, tag: $('#bm-tag').value.trim() }, $('#bm-go'));
  };
  $('#tn-go').onclick = () => submit({ kind: 'tune', controller: $('#tn-ctrl').value, n: +$('#tn-n').value, rounds: +$('#tn-r').value, out: $('#tn-out').value.trim(), sim: getSim($('#tn-sim')) }, $('#tn-go'));
}
const KIND = { benchmark: 'benchmark', tune: '调参', viewer: 'MuJoCo 仿真' };
let jobsTimer = null;
async function pollJobs() {
  try { S.jobs = await api('/api/jobs'); } catch { return; }
  S.seenDone = S.seenDone || new Set(S.jobs.filter(j => j.status !== 'running').map(j => j.id));   // 页面打开前就结束的不算
  const finished = S.jobs.filter(j => j.kind !== 'viewer' && j.status === 'done' && !S.seenDone.has(j.id));
  finished.forEach(j => S.seenDone.add(j.id));
  renderJobs();
  const running = S.jobs.some(j => j.status === 'running');
  clearTimeout(jobsTimer);
  jobsTimer = setTimeout(pollJobs, running ? 1000 : 5000);
  if (finished.length && S.runs.length) await reloadRuns(false);
}
function renderJobs() {
  const el = $('#jobs');
  if (!S.jobs.length) { el.innerHTML = '<p class="muted">还没有任务。</p>'; return; }
  el.innerHTML = S.jobs.map(j => {
    const pr = j.progress ? `<div class="prog"><div style="width:${j.progress[0] / j.progress[1] * 100}%"></div></div><span class="small muted">${j.progress[0]}/${j.progress[1]}</span>` : '';
    const el_s = Math.round(((j.ended || Date.now() / 1000) - j.started));
    const st = { running: '运行中', done: '完成', failed: '失败', stopped: '已停止' }[j.status];
    const view = j.kind === 'benchmark' && j.status === 'done' ? `<button data-view="${esc(j.info.tag)}">在「比较」页查看</button>` : '';
    const stop = j.status === 'running' ? `<button class="ghost" data-stop="${j.id}">${j.kind === 'viewer' ? '关闭' : '停止'}</button>` : '';
    return `<div class="job"><div class="head"><span class="st ${j.status}">${st}</span><b>${esc(KIND[j.kind] || j.kind)}</b>
      <code>${esc(j.cmd)}</code>${pr}<span class="small muted">${el_s} s</span><span class="spacer"></span>${view}${stop}</div>
      <details ${j.status === 'failed' ? 'open' : ''}><summary class="small muted">日志</summary><pre>${esc(j.log.join('\n'))}</pre></details></div>`;
  }).join('');
  el.querySelectorAll('[data-stop]').forEach(b => b.onclick = async () => { await api('/api/jobs/stop', { id: +b.dataset.stop }); pollJobs(); });
  el.querySelectorAll('[data-view]').forEach(b => b.onclick = async () => {
    await reloadRuns(false);
    const r = S.runs.find(x => x.tag === b.dataset.view);
    if (r) { delete S.data[r.tag]; Object.keys(S.series).forEach(k => { if (k.startsWith(r.tag + '::')) delete S.series[k]; }); setSelection(r.controllers.map(c => key(r.tag, c))); }
    showTab('compare');
  });
}

// ---------------------------------------------------------------- 实时仿真
// 网页 → /api/live（dashboard 转发）→ run.py 的实时通道。MuJoCo 窗口开着时可以直接换 controller / 场景，不用关窗口。
const LIVE_NOTE = {
  pos: '虚线 = 目标（场景轨迹，或你在 MuJoCo 里拖的黄色小球），实线 = 实际 TCP（相对起点，mm）。x / y / z 的范围大，1 mm 的误差在前三张图上看不出来，看第四张误差图。',
  ori: '绕世界 x / y / z 轴转了多少度（相对起始姿态）。虚线 = 目标，实线 = 实际。第四张是姿态误差。',
  q: '实线 = 实际关节角，虚线 = controller 发给驱动器的关节角命令；两条线之间的差 = 驱动器没跟上（伺服误差）。OSC 是力矩控制、没有关节角命令，两条线重合。红色点线 = 关节限位（离得近才画）。',
};
// 历史：最近 60 s 保留 100 Hz 的全部样本；更早的每 0.1 s 只留一个（留这 0.1 s 里 TCP 位置误差最大的那个，尖峰不会被抽掉）；最多留 30 min。
// 横轴 T = MuJoCo 窗口打开以来的总时间：循环播放的下一圈、切换 controller、从头开始都不清空，只画一条竖线。
const LIVE_FULL_S = 60, LIVE_THIN_DT = 0.1, LIVE_MAX_S = 1800, LIVE_PTS = 700;
const SPANS = [[10, '10 s'], [30, '30 s'], [120, '2 min'], [600, '10 min'], [0, '全部']];
const EV_KIND = { start: '开始', switch: '切换', reset: '从头开始' };
const ctrlText = o => `${String(o.controller || '').replace('controllers/', '')}（${o.params ? o.params.replace(/^results\//, '') : '默认参数'}）`;
let liveTimer = null;
function startLive() { if (!liveTimer) { liveTimer = setInterval(pollLive, 250); pollLive(); } }
function stopLive() { clearInterval(liveTimer); liveTimer = null; }

function renderLiveForm(keep = {}) {
  const C = S.meta.controllers, L = S.live;
  const cur = keep.ctrl || (L.info && L.info.controller) || 'qp';
  $('#lv-ctrl').innerHTML = C.map(c => `<option value="${esc(c)}" ${c === cur ? 'selected' : ''}>${esc(c.replace('controllers/', ''))}</option>`).join('');
  const syncParams = (want, fill = true) => {
    $('#lv-params').innerHTML = paramOptions($('#lv-ctrl').value);
    if (want !== undefined) $('#lv-params').value = want;
    $('#lv-file').textContent = S.meta.controller_files[$('#lv-ctrl').value] || $('#lv-ctrl').value;
    if (fill) fillParamSim();
  };
  $('#lv-ctrl').onchange = () => syncParams();
  $('#lv-params').onchange = () => fillParamSim();
  if (!$('#lv-sim').childElementCount) simBox($('#lv-sim'));
  syncParams(keep.params, keep.fill !== false);
  const sc = keep.scen !== undefined ? keep.scen : 'S3_fig8';
  $('#lv-scen').innerHTML = '<option value="">拖动目标（在 MuJoCo 里自己拖黄色小球）</option>' +
    S.meta.scenarios.map(s => `<option value="${esc(s)}" ${s === sc ? 'selected' : ''}>${esc(SCEN_NAME[s] || s)}</option>`).join('');
  $('#lv-sig').innerHTML = SIGNALS.map(([k, n]) => `<button data-k="${k}" class="${k === L.sig ? 'active' : ''}">${n}</button>`).join('');
  $('#lv-sig').querySelectorAll('button').forEach(b => b.onclick = () => {
    L.sig = b.dataset.k; store.set('livesig', L.sig);
    $('#lv-sig').querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
    renderLive(true);
  });
  $('#lv-span').innerHTML = SPANS.map(([v, n]) => `<button data-v="${v}" class="${v === L.view.span ? 'active' : ''}">${n}</button>`).join('');
  $('#lv-span').querySelectorAll('button').forEach(b => b.onclick = () => {
    L.view.span = +b.dataset.v; store.set('livespan', L.view.span);
    $('#lv-span').querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
    liveFollow();
  });
}
// 参数文件是在哪组 wrist 增益下调出来的，就把「打开窗口时的选项」里的 wrist 增益填成那组（不配套的话比较没有意义）
const WRIST_KEYS = ['wrist_kp', 'wrist_kd'];
function paramSim(path) { return (S.meta.param_sims || {})[path] || {}; }
function fillParamSim() {
  const sim = paramSim($('#lv-params').value);
  WRIST_KEYS.forEach(k => { const i = $(`#lv-sim [data-k=${k}]`); if (i) i.value = sim[k] || ''; });
  renderSimHint();
}
function renderSimHint() {
  const want = paramSim($('#lv-params').value), L = S.live;
  const label = WRIST_KEYS.some(k => want[k]) ? `wrist_kp=${want.wrist_kp || '默认'} wrist_kd=${want.wrist_kd || '默认'}` : '硬件实测的 wrist gain（默认）';
  let txt = `这组参数是在 ${label} 下调的，打开窗口时会用这组 wrist gain。`;
  if (L.ok && L.info) {                                         // 窗口已经开着：看现在的 plant 和参数文件配不配套
    const run = L.info.sim || {};
    if (WRIST_KEYS.some(k => (run[k] || '') !== (want[k] || ''))) txt = `⚠ 现在开着的窗口用的 wrist gain 和这组参数不配套（参数是在 ${label} 下调的）：点下面的「重新打开窗口」。`;
  }
  $('#lv-simhint').textContent = txt;
}
const lvChoice = () => ({ controller: $('#lv-ctrl').value, params: $('#lv-params').value, scenario: $('#lv-scen').value, loop: $('#lv-loop').checked });
const viewerJobs = () => S.jobs.filter(j => j.kind === 'viewer' && j.status === 'running');
async function openViewer(btn) {
  await submit(Object.assign({ kind: 'viewer', plot: $('#lv-plot').value, sim: getSim($('#lv-sim')) }, lvChoice()), btn);
}
function bindLive() {
  $('#lv-apply').onclick = async () => {
    const b = $('#lv-apply');
    if (!S.live.ok) return openViewer(b);
    b.disabled = true;
    try { await api('/api/live/cmd', Object.assign({ action: 'switch' }, lvChoice())); }
    catch (e) { alert(e.message); }
    finally { b.disabled = false; }
  };
  $('#lv-reset').onclick = async () => { try { await api('/api/live/cmd', { action: 'reset' }); } catch (e) { alert(e.message); } };
  $('#lv-reopen').onclick = () => openViewer($('#lv-reopen'));
  $('#lv-stop').onclick = async () => {
    const js = viewerJobs();
    if (!js.length && S.live.ok) { alert('这个 MuJoCo 窗口是在终端里打开的，直接关掉那个窗口（或在终端按 Ctrl+C）。'); return; }
    for (const j of js) await api('/api/jobs/stop', { id: j.id });
    pollJobs();
  };
  $('#lv-refresh').onclick = async () => {
    const m = await api('/api/meta');
    S.meta.controllers = m.controllers; S.meta.controller_files = m.controller_files; S.meta.param_files = m.param_files; S.meta.param_sims = m.param_sims;
    renderLiveForm({ ctrl: $('#lv-ctrl').value, params: $('#lv-params').value, scen: $('#lv-scen').value });
    renderRunForms();
  };
  $('#lv-follow').onclick = () => liveFollow();
  $('#lv-segs').onclick = e => {                                // 点一行 → 放大到那一段
    const tr = e.target.closest('tr[data-run]'), g = tr && S.live.segs[tr.dataset.run];
    if (g) { const pad = Math.max(0.5, 0.03 * (g.T1 - g.T0)); liveSetView([g.T0 - pad, Math.max(g.T1, g.T0 + 1) + pad]); }
  };
}

// ---------------------------------------------------------------- 实时数据：接收、按段统计、抽稀
function liveClear() {
  const L = S.live;
  L.rows = []; L.segs = {}; L.thinT = 0; L.view.follow = true; L.view.range = null;
}
function lowerBound(R, T) {                                     // 第一个 R[i].T >= T 的下标
  let lo = 0, hi = R.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (R[m].T < T) lo = m + 1; else hi = m; }
  return lo;
}

async function pollLive() {
  const L = S.live;
  if (L.busy) return;
  L.busy = true;
  try {
    const j = await api(`/api/live?since=${L.since}`);
    if (!j.connected) L.ok = false;
    else {
      L.ok = true;
      L.info = j.info;
      const sid = j.info.session || '';
      if (sid !== L.session) {                                  // 新开的 run.py：清空历史，下一次从它的第一行开始要
        liveClear(); L.session = sid; L.since = -1; L.synced = false;
      } else {
        L.since = j.seq;
        for (const r of j.rows) liveAdd(r);
        liveThin();
      }
      if (!L.synced && L.info.controller) {                     // 第一次连上：下拉框跟正在跑的一致
        L.synced = true;
        renderLiveForm({ ctrl: L.info.controller, params: L.info.params, scen: L.info.scenario, fill: false });
        const run = L.info.sim || {};
        WRIST_KEYS.forEach(k => { const i = $(`#lv-sim [data-k=${k}]`); if (i) i.value = run[k] || ''; });
        $('#lv-loop').checked = !!L.info.loop;
      }
    }
  } catch { L.ok = false; }
  L.busy = false;
  if (S.tab === 'live') renderLive();
}

function liveAdd(r) {
  const L = S.live, info = L.info, R = L.rows;
  if (r.T === undefined || r.T === null) return;                // 旧版 run.py 没有总时间 T：重开一次窗口
  if (R.length && r.T < R[R.length - 1].T) return;
  R.push(r);
  let g = L.segs[r.run];
  if (!g) {                                                     // 新的一段：controller / 场景从事件里取
    const ev = (info.events || []).find(e => e.run === r.run && e.kind !== 'loop');
    g = L.segs[r.run] = { run: r.run, T0: r.T, T1: r.T, known: !!ev, controller: ev ? ev.controller : '', params: ev ? ev.params : '',
      scenario: ev ? ev.scenario : '', n: 0, p2: 0, pmax: 0, o2: 0, omax: 0, tmax: 0, mmin: Infinity, comp: 0, lap: 0 };
  }
  const p = r.pos || 0, o = r.ori || 0;
  g.T1 = r.T; g.n++; g.p2 += p * p; g.o2 += o * o; g.comp += r.comp || 0;
  g.pmax = Math.max(g.pmax, p); g.omax = Math.max(g.omax, o); g.lap = Math.max(g.lap, r.lap || 0);
  const tm = info.tau_max, lo = info.q_lo, hi = info.q_hi;
  if (tm && r.tau) r.tau.forEach((v, j) => { g.tmax = Math.max(g.tmax, Math.abs(v) / tm[j] * 100); });
  if (lo && hi && r.q) r.q.forEach((v, j) => { g.mmin = Math.min(g.mmin, Math.min(v - lo[j], hi[j] - v) / (hi[j] - lo[j]) * 100); });
}

function liveThin() {
  const L = S.live, R = L.rows;
  if (!R.length) return;
  const now = R[R.length - 1].T;
  if (now - R[0].T > LIVE_MAX_S) R.splice(0, lowerBound(R, now - LIVE_MAX_S));
  const cut = Math.floor((now - LIVE_FULL_S) / LIVE_THIN_DT) * LIVE_THIN_DT;
  if (cut - L.thinT < 5) return;                                // 攒够 5 s 再抽一次
  const i0 = lowerBound(R, L.thinT), i1 = lowerBound(R, cut), kept = [];
  let best = null, bucket = null;
  for (let i = i0; i < i1; i++) {
    const r = R[i], b = Math.floor(r.T / LIVE_THIN_DT + 1e-6);
    if (b !== bucket) { if (best) kept.push(best); best = r; bucket = b; }
    else if ((r.pos || 0) > (best.pos || 0)) best = r;
  }
  if (best) kept.push(best);
  R.splice(i0, i1 - i0, ...kept);
  L.thinT = cut;
}

// 从 R[i0..i1) 里挑最多 n 行来画：每个小区间留位置误差最大的那行（尖峰不丢）
function pickRows(R, i0, i1, n) {
  const len = i1 - i0;
  if (len <= n) return R.slice(i0, i1);
  const out = [], step = len / n;
  for (let k = 0; k < n; k++) {
    const s = i0 + Math.floor(k * step), e = i0 + Math.floor((k + 1) * step);
    let best = R[s];
    for (let i = s + 1; i < e; i++) if ((R[i].pos || 0) > (best.pos || 0)) best = R[i];
    out.push(best);
  }
  return out;
}

// ---------------------------------------------------------------- 实时数据：看哪一段（跟随最新 / 用户放大的范围）
function liveRange() {
  const L = S.live, R = L.rows, v = L.view;
  if (!v.follow && v.range) return v.range;
  const t0 = R[0].T, now = R[R.length - 1].T;
  if (!v.span) return [t0, Math.max(now, t0 + 10)];
  return now - t0 > v.span ? [now - v.span, now] : [t0, t0 + v.span];
}
function liveSetView(r) {
  const L = S.live, a = +r[0], b = +r[1];
  if (!(b > a)) return;
  L.view.follow = false; L.view.range = [a, b];
  renderLive(true);
}
function liveFollow() {
  const L = S.live;
  L.view.follow = true; L.view.range = null;
  renderLive(true);
}
function liveZoom(ev, fromOverview) {                           // Plotly 的 relayout 事件：用户在图上拖了 / 双击了
  const keys = Object.keys(ev);
  if (keys.some(k => /^xaxis\d*\.autorange$/.test(k))) return fromOverview ? renderLive(true) : liveFollow();
  for (const k of keys) {
    let m = k.match(/^(xaxis\d*)\.range\[0\]$/);
    if (m && ev[`${m[1]}.range[1]`] !== undefined) return liveSetView([ev[k], ev[`${m[1]}.range[1]`]]);
    m = k.match(/^(xaxis\d*)\.range$/);
    if (m && Array.isArray(ev[k])) return liveSetView(ev[k]);
  }
}
function bindLiveCharts() {
  const L = S.live, ch = $('#lv-chart'), ov = $('#lv-overview');
  if (L.bound || !ch.on || !ov.on) return;
  L.bound = true;
  ch.on('plotly_relayout', ev => liveZoom(ev, false));
  ov.on('plotly_relayout', ev => liveZoom(ev, true));
  ov.on('plotly_click', ev => {                                 // 点总览 → 以那里为中心看一段
    const x = ev.points && ev.points[0] ? +ev.points[0].x : NaN;
    if (Number.isFinite(x)) { const w = L.view.span || 30; liveSetView([x - w / 2, x + w / 2]); }
  });
}

function liveSeries(a, b) {
  const L = S.live, R = L.rows, info = L.info;
  const i0 = Math.max(0, lowerBound(R, a) - 1), i1 = Math.min(R.length, lowerBound(R, b) + 1);
  const rows = pickRows(R, i0, i1, LIVE_PTS);
  const f = k => rows.map(r => r[k]);
  return { t: f('T'), x: f('x'), x_tgt: f('x_tgt'), r: f('r'), r_tgt: f('r_tgt'), pos: f('pos'), ori: f('ori'),
    ik: f('ik'), arm: f('arm'), wrist: f('wrist'), q: f('q'), q_cmd: f('q_cmd'), tau: f('tau'), tau_cmd: f('tau_cmd'),
    tau_max: info.tau_max, q_lo: info.q_lo, q_hi: info.q_hi, base: info.p0 };
}
function liveVlines(a, b) {                                     // 切换 / 从头开始 = 粗虚线 + 文字；下一圈 = 细点线（太密就不画）
  const evs = (S.live.info.events || []).filter(e => e.T >= a && e.T <= b);
  const sw = evs.filter(e => e.kind !== 'loop'), lp = evs.filter(e => e.kind === 'loop');
  // 文字只写 controller 名字（参数、场景在下面的表里），场景变了才加上；高度错开三层，挨得近也不会叠在一起
  const all = S.live.info.events || [];
  const out = sw.map((e, i) => {
    const prev = all.filter(x => x.kind !== 'loop' && x.T < e.T).pop();
    const scen = !prev || prev.scenario !== e.scenario ? ` · ${e.scenario || '拖动模式'}` : '';
    const name = String(e.controller).replace('controllers/', '');
    return { x: e.T, strong: true, y: 0.98 - (i % 3) * 0.13,
      text: i >= sw.length - 9 ? (e.kind === 'reset' ? '从头开始' : `${EV_KIND[e.kind] || e.kind}：${name}${scen}`) : '' };
  });
  if (lp.length <= 40) out.push(...lp.map(e => ({ x: e.T, strong: false, text: lp.length <= 8 && sw.length === 0 ? e.text : '' })));
  return out;
}

function renderOverview(range) {
  const L = S.live, R = L.rows, t0 = R[0].T, now = R[R.length - 1].T;
  const rows = pickRows(R, 0, R.length, 900);
  const shapes = [{ type: 'rect', xref: 'x', yref: 'paper', x0: range[0], x1: range[1], y0: 0, y1: 1, fillcolor: css('--s1'), opacity: 0.16, line: { width: 0 }, layer: 'below' }];
  for (const e of L.info.events || []) {
    if (e.kind !== 'loop' && e.T >= t0) shapes.push({ type: 'line', xref: 'x', yref: 'paper', x0: e.T, x1: e.T, y0: 0, y1: 1, line: { color: css('--text2'), width: 1.2 } });
  }
  plot('lv-overview', [{ type: 'scatter', mode: 'lines', x: rows.map(r => r.T), y: rows.map(r => r.pos), line: { color: css('--s1'), width: 1.5 },
    hovertemplate: 'T = %{x:.1f} s　TCP 位置误差 %{y:.2f} mm<extra></extra>' }],
  layout({ height: 120, margin: { l: 50, r: 16, t: 4, b: 26 }, showlegend: false, dragmode: 'zoom', hovermode: 'x',
    xaxis: { range: [t0, Math.max(now, t0 + 10)] }, yaxis: { fixedrange: true, rangemode: 'tozero', title: { text: 'mm' } }, shapes }));
}

function renderSegs() {
  const L = S.live, segs = Object.values(L.segs).sort((a, b) => a.run - b.run).slice(-30);
  if (!segs.length) { $('#lv-segs').innerHTML = '<p class="muted">还没有数据。</p>'; return; }
  const cur = L.ok && L.info ? L.info.run : null;
  const flag = (txt, bad) => bad ? `<span class="bad">✗ ${txt}</span>` : txt;
  let h = '<table class="score segs"><thead><tr><th>段</th><th>controller（参数）</th><th>场景</th><th>时间 T (s)</th><th>圈数</th>' +
    '<th>TCP 位置误差<br>RMS / max (mm)</th><th>姿态误差<br>RMS / max (°)</th><th>最大力矩<br>/ 上限</th><th>最小<br>限位余量</th><th>计算时间<br>(Python)</th></tr></thead><tbody>';
  for (const g of segs) {
    const n = Math.max(g.n, 1);
    h += `<tr data-run="${g.run}" class="${g.run === cur ? 'cur' : ''}" title="点一下：在上面的图里放大到这一段">` +
      `<td>${g.run}${g.run === cur ? ' ▶ 正在跑' : ''}</td>` +
      `<td>${g.known ? esc(ctrlText(g)) : '<span class="muted">打开网页之前的一段</span>'}</td>` +
      `<td>${g.known ? esc(g.scenario ? (SCEN_NAME[g.scenario] || g.scenario) : '拖动模式') : ''}</td>` +
      `<td>${g.T0.toFixed(0)} – ${g.T1.toFixed(0)}</td><td>${g.scenario ? g.lap + 1 : '—'}</td>` +
      `<td>${fmt(Math.sqrt(g.p2 / n))} / ${fmt(g.pmax)}</td><td>${fmt(Math.sqrt(g.o2 / n))} / ${fmt(g.omax)}</td>` +
      `<td>${flag(fmt(g.tmax) + ' %', g.tmax >= 70)}</td><td>${flag(fmt(g.mmin) + ' %', g.mmin <= 10)}</td><td>${fmt(g.comp / n)} µs</td></tr>`;
  }
  $('#lv-segs').innerHTML = h + '</tbody></table>';
}

function renderLive(force = false) {
  const L = S.live, info = L.info;
  const running = viewerJobs().length > 0;
  $('#lv-status').textContent = L.ok ? '仿真在跑' : running ? '正在打开…' : '没有在跑';
  $('#lv-status').classList.toggle('on', L.ok);
  $('#lv-apply').textContent = L.ok ? '切换（不用关窗口）' : '打开 MuJoCo 窗口';
  $('#lv-reset').disabled = !L.ok;
  const last = L.rows[L.rows.length - 1];
  $('#lv-now').textContent = L.ok && info ? `正在跑：${ctrlText(info)} · ${SCEN_NAME[info.scenario] || '拖动模式'}` +
    (last ? ` · ${info.scenario ? `第 ${(last.lap || 0) + 1} 圈 · ` : ''}总时间 ${last.T.toFixed(1)} s` : '') : '';
  const err = L.ok && info && info.error;
  $('#lv-error').classList.toggle('hidden', !err);
  $('#lv-error').textContent = err ? `切换失败，仿真还在用原来的 controller：${info.error}` : '';
  $('#lv-note').textContent = LIVE_NOTE[L.sig] || SIG_NOTE[L.sig];
  $('#lv-legend').innerHTML = (L.sig === 'pos' || L.sig === 'ori' ? `<span class="li">${lineIcon(css('--text'), true)}期望（目标）</span>` : '') +
    `<span class="li">${lineIcon(css('--s1'))}实际</span>` +
    (L.sig === 'q' ? `<span class="li">${lineIcon(css('--s1'), true)}关节角命令</span>` : L.sig === 'tau' ? `<span class="li">${lineIcon(css('--s1'), true)}力矩命令（限幅前）</span>` : '') +
    `<span class="li muted">竖线 = 切换 controller / 从头开始（细点线 = 循环播放的下一圈）</span>`;
  $('#lv-follow').classList.toggle('hidden', L.view.follow);
  renderSimHint();

  if (L.rows.length < 2 || !info) {
    $('#lv-tiles').innerHTML = '';
    $('#lv-viewinfo').textContent = '';
    emptyPlot('lv-overview', '还没有数据', 120);
    emptyPlot('lv-chart', L.ok ? '等待数据…' : '上面选好 controller 和场景，点「打开 MuJoCo 窗口」', 300);
    renderSegs();
    return;
  }
  const range = liveRange();
  const spanName = (SPANS.find(s => s[0] === L.view.span) || [0, '全部'])[1];
  $('#lv-viewinfo').textContent = L.view.follow
    ? `${L.view.span ? `跟随最新的 ${spanName}` : '显示全部、跟随最新'}。在大图上横着拖一段 = 放大；双击 = 回到跟随`
    : `正在看 T = ${range[0].toFixed(1)} – ${range[1].toFixed(1)} s（已停止跟随）`;

  const tile = (name, v, unit, bad, sub = '') => `<div class="tile"><div class="name">${name}</div><div class="big">${bad ? '<span class="bad">✗</span> ' : ''}${v}<small> ${unit}</small></div>${sub ? `<div class="sub">${sub}</div>` : ''}</div>`;
  const tp = last.tau.map((v, j) => Math.abs(v) / info.tau_max[j] * 100), jt = tp.indexOf(Math.max(...tp));
  const mg = last.q.map((v, j) => Math.min(v - info.q_lo[j], info.q_hi[j] - v) / (info.q_hi[j] - info.q_lo[j]) * 100), jm = mg.indexOf(Math.min(...mg));
  const recent = L.rows.slice(-100), comp = recent.reduce((a, r) => a + (r.comp || 0), 0) / recent.length;
  const seg = L.segs[last.run];
  const now = L.ok ? '（现在）' : '（窗口关闭前最后一刻）';
  $('#lv-tiles').innerHTML = tile(`TCP 位置误差${now}`, fmt(last.pos), 'mm', last.pos > 5, seg ? `这一段最大 ${fmt(seg.pmax)} mm` : '') +
    tile(`TCP 姿态误差${now}`, fmt(last.ori), '°', false, seg ? `这一段最大 ${fmt(seg.omax)}°` : '') +
    tile(`最大力矩 / 上限（${JOINT_LABEL[jt].split(' ')[0]}）`, fmt(tp[jt]), '%', tp[jt] >= 70) +
    tile(`最小限位余量（${JOINT_LABEL[jm].split(' ')[0]}）`, fmt(mg[jm]), '%', mg[jm] <= 10) +
    tile('controller 计算时间', fmt(comp), 'µs/tick', false, '最近 1 s 平均（Python）');

  const { panels, cols } = buildPanels(L.sig, [LIVE], { [LIVE]: liveSeries(range[0], range[1]) }, info.scenario);
  drawGrid('lv-chart', panels, cols, { xrange: range, vlines: liveVlines(range[0], range[1]), xOnly: true, xtitle: 'T (s)：窗口打开以来的总时间' });
  if (force || performance.now() - L.ovAt > 1000) {             // 总览和表格 1 秒刷新一次就够
    L.ovAt = performance.now();
    renderOverview(range);
    renderSegs();
  }
  bindLiveCharts();
}

// ---------------------------------------------------------------- 主流程
const TABS = ['live', 'compare', 'score', 'run'];
async function reloadRuns(rerender = true) {
  S.runs = await api('/api/runs');
  S.meta.param_files = (await api('/api/meta')).param_files;
  for (const r of S.runs) if (S.data[r.tag] && S.data[r.tag].meta.mtime !== r.mtime) { delete S.data[r.tag]; Object.keys(S.series).forEach(k => { if (k.startsWith(r.tag + '::')) delete S.series[k]; }); }
  const tags = new Set(S.runs.map(r => r.tag));
  S.sel = S.sel.filter(k => tags.has(parseKey(k).tag));
  renderRuns();
  if (rerender) await refresh();
}
async function refresh() {
  await Promise.all([...new Set(S.sel.map(k => parseKey(k).tag))].map(ensureRun));
  renderRuns();
  renderTab();
}
function renderTab() {
  if (S.tab === 'score') renderScore();
  else if (S.tab === 'compare') renderCompare();
  else if (S.tab === 'live') renderLive();
  if (S.tab === 'live') startLive(); else stopLive();
}
function showTab(t) {
  S.tab = TABS.includes(t) ? t : 'live';
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === S.tab));
  document.querySelectorAll('.tab').forEach(s => s.classList.toggle('active', s.id === 'tab-' + S.tab));
  $('.layout').classList.toggle('noside', !['compare', 'score'].includes(S.tab));   // 左边的勾选栏只对比较 / 成绩单有用
  store.set('tab', S.tab);
  history.replaceState(null, '', '#' + S.tab);
  refresh().then(() => window.dispatchEvent(new Event('resize')));
}
function applyTheme(mode) {
  if (mode === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = mode;
  store.set('theme', mode);
}

async function init() {
  applyTheme(store.get('theme', 'auto'));
  $('#theme').onclick = () => {
    const order = ['auto', 'light', 'dark'];
    applyTheme(order[(order.indexOf(store.get('theme', 'auto')) + 1) % 3]);
    renderRuns(); renderTab();
  };
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { renderRuns(); renderTab(); });
  document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
  if (typeof Plotly === 'undefined') {
    document.querySelector('main').innerHTML = '<div class="explain warn">画图库 Plotly 没加载（需要联网访问 cdn.jsdelivr.net）。</div>';
    return;
  }
  S.meta = await api('/api/meta');
  S.runs = await api('/api/runs');
  const qs = new URLSearchParams(location.search);          // ?scen=S5_limits&sig=q 可以直接打开某一页
  const wantScen = qs.get('scen') || store.get('scen'), wantSig = qs.get('sig') || store.get('sig');
  if (S.meta.scenarios.includes(wantScen)) S.scen = wantScen;
  if (SIGNALS.some(s => s[0] === wantSig)) S.sig = wantSig;
  if (SIGNALS.some(s => s[0] === store.get('livesig'))) S.live.sig = store.get('livesig');
  if (SPANS.some(s => s[0] === store.get('livespan'))) S.live.view.span = store.get('livespan');
  const tags = new Set(S.runs.map(r => r.tag));
  let sel = store.get('sel', []).filter(k => tags.has(parseKey(k).tag));
  if (!sel.length && S.runs.length) {
    const r = S.runs.find(x => x.tag === 'tuned') || S.runs[0];
    sel = r.controllers.filter(c => c === 'qp' || c === 'osc').map(c => key(r.tag, c));
    if (!sel.length) sel = r.controllers.map(c => key(r.tag, c));
  }
  setSelection(sel);
  renderRunForms();
  bindRunButtons();
  renderLiveForm();
  bindLive();
  pollJobs();
  const fromHash = location.hash.slice(1);
  showTab(TABS.includes(fromHash) ? fromHash : store.get('tab', 'live'));
}
init().catch(e => { document.querySelector('main').innerHTML = `<div class="explain warn">加载失败：${esc(e.message)}</div>`; });
