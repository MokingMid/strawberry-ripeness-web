// 页面逻辑，对应桌面版的 app_b2.py（Streamlit 写的交互页面）：内容和说法相同，这里换成原生网页。
//
// 与桌面版一样的地方：
//  - 只提供三套已登记的模型配置（models/models.json 由 B2 推理系统的注册表生成），第一套打开时默认选中；
//  - 上传的照片按文件夹模式同一套规则处理（文件名里带机位或数据集原图名字的套用该机位的观察区，其余整张分析；
//    2023 年的冻结外测图不分析）；
//  - 采摘建议按“成熟果占比”和“成熟果平均成熟得分”两条标准判，两个下限可以在页面上调，拖动后立即重算，不重新推理；
//  - 分析结果只留在这次浏览会话的内存里：照片在浏览器里分析，不上传，也不写任何文件。

import { csvBytes, fixed, percent0 } from './engine/format.js';
import { Analyser, ImageError } from './engine/engine.js';
import * as A from './engine/advice.js';
import { describeUpload, isFrozenExternal } from './engine/inputs.js';
import { canvasToJpeg, DecodeError, decodeImage, renderView } from './engine/render.js';
import { createSession, fetchBytes, gpuAvailable, loadOrt, sha256Hex } from './engine/runtime.js';

const ERROR_CN = {
  image_read_failure: '无法读取这张图片：格式不支持或文件已损坏，请换 JPG 或 PNG。',
  empty_image: '这是一张空图片，没有可以分析的内容。',
  observation_area_out_of_bounds: '这张照片的尺寸与文件名对应的机位对不上，套用不了该机位的观察区。请改成普通文件名（例如 IMG_日期_时间.jpg）再上传。',
  empty_observation_area: '这个机位的观察区是空的，无法分析。',
  observation_area_unregistered: '这个机位没有登记观察区，无法分析。',
  non_finite_detector_output: '模型对这张照片没有给出有效的结果。',
};
const CONDITION_HINTS = {
  偏暗: '画面偏暗，可能漏检，建议在光线充足的时候拍',
  过曝: '画面过曝，可能影响判断',
  模糊: '画面模糊，请对准果实再拍',
};
const WHOLE_IMAGE_NOTE = '无观察区配置（整图推理）';
const VIEWS = ['建议采摘', '不建议采摘', '未检出果实'];
const VIEW_KIND = { 建议采摘: A.PICK, 不建议采摘: A.WAIT, 未检出果实: A.NONE };
const ALERT_CLASS = { pick: 'alert-success', wait: 'alert-info', none: 'alert-warning' };
const FROZEN_TEXT = '2023 年的照片属于冻结的外部测试集，只用于 B3 的一次性评价，不在这里分析。';
const TOO_LARGE_TEXT = '这张照片太大（超过 6000 万像素），浏览器处理不了。请缩小后再上传。';
const TABLE_COLUMNS = ['序号', '阶段', '成熟得分', '位置（x1, y1, x2, y2）'];
// “模型配置”的悬停提示，与桌面版相同
const MODEL_HELP =
  '网页打开时默认选中的是权重插值（输入 960，conf 0.80）：项目组基于应用取舍选的演示/研究候选，B3 要求演示时用它，B3 的正式评价结论仍是不采用（固定机位 all 口径召回不如 B_init）。系统的默认基线是原B（conf 0.40，输入 640，自动切片），没有改：相对原B，权重插值固定机位 28 张误报 121→76、2023 外测 2112→1239，旧域 val mAP 0.7004 对 0.7098。B_init（conf 0.55，1280 切片）是 B3 评价用的参考基线。权重、阈值、观察区都来自所选配置，页面上不能改；切换后之前分析的照片会清空。';

const state = {
  models: null,
  cameras: {},
  samples: null,
  modelKey: '',
  results: [], // 已分析的照片，按分析先后排列
  done: new Set(), // 这次会话里分析过的照片（内容指纹），同一张只分析一次
  ratioPct: Math.round(A.DEFAULT_RATIO_MIN * 100),
  ripenessMin: A.DEFAULT_RIPENESS_MIN,
  view: VIEWS[0],
  fullView: false,
  busy: false,
};
const pending = new Map(); // 等待分析的照片：指纹 → { bytes, name, cameraId, sourceTime }
const analysers = new Map(); // 模型配置 → 已载入的推理器（每套只载入一次）
const cards = new Map(); // 照片指纹 → { el, alert, title, ... } 页面元素

const $ = (id) => document.getElementById(id);

/** 建一个元素。attrs 里的 class/text/title/on* 分别是类名、文字、悬停提示、事件。 */
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k === 'title') el.title = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c !== null && c !== undefined) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

/** 等到下一帧再继续（最多等 150 毫秒）。 */
function nextFrame() {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, 150);
    requestAnimationFrame(() => {
      clearTimeout(timer);
      resolve();
    });
  });
}

function siteUrl(path) {
  return new URL(path, document.baseURI).href; // 相对地址：站点放在 GitHub Pages 的子目录下也能用
}

async function fetchJson(path) {
  const res = await fetch(siteUrl(path));
  if (!res.ok) throw new Error(`读取 ${path} 失败（HTTP ${res.status}）`);
  return res.json();
}

/** Python 的 Path(name).stem。 */
function stemOf(name) {
  const i = name.lastIndexOf('.');
  return i > 0 ? name.slice(0, i) : name;
}

let toastTimer = 0;
function toast(text) {
  const el = $('toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 3200);
}

// ---------------------------------------------------------------- 分析状态框
let statusLines = null;

function statusBegin() {
  const box = $('status');
  box.className = 'status';
  box.replaceChildren();
  box.append(h('div', { class: 'status-title' }, h('span', { class: 'spinner' }), '正在分析…'));
  statusLines = h('div', { class: 'status-lines' });
  box.append(statusLines);
  box.hidden = false;
}

/** 加一行状态文字，返回更新这行文字的函数。 */
function statusLine(text) {
  const row = h('div', { text });
  statusLines.append(row);
  let bar = null;
  return (next, done, total) => {
    row.textContent = next;
    if (done !== undefined && total > 1) {
      if (!bar) bar = h('div', { class: 'progress' }, h('div'));
      statusLines.append(bar);
      bar.firstChild.style.width = `${Math.round((done / total) * 100)}%`;
    }
  };
}

function statusDone() {
  const box = $('status');
  box.className = 'status done';
  box.replaceChildren(h('div', { class: 'status-title' }, '✓ ', '分析完成'));
  setTimeout(() => {
    if (box.classList.contains('done')) box.hidden = true;
  }, 2500);
}

function statusError(message) {
  const box = $('status');
  box.className = 'status';
  box.replaceChildren(h('div', { class: 'alert alert-error', role: 'alert' }, message));
  box.hidden = false;
}

// ---------------------------------------------------------------- 模型
function buildModelGroup() {
  const group = $('model-group');
  group.replaceChildren();
  state.models.models.forEach((m, i) => {
    const checked = m.key === state.models.first_selected || (!state.models.first_selected && i === 0);
    if (checked) state.modelKey = m.key;
    const input = h('input', { type: 'radio', name: 'model', value: m.key });
    input.checked = checked;
    input.addEventListener('change', () => {
      if (input.checked) switchModel(m.key);
    });
    group.append(h('label', { class: 'radio-item', title: MODEL_HELP }, input, h('span', { class: 'radio-dot' }), h('span', { text: m.label })));
  });
}

function switchModel(key) {
  if (key === state.modelKey) return;
  state.modelKey = key;
  clearResults();
  toast('已切换模型配置，之前分析的照片已清空');
}

/** 载入一套模型配置（下载模型、核对指纹、建立推理会话）。同一套只做一次。 */
function getAnalyser(key, line) {
  if (!analysers.has(key)) {
    analysers.set(
      key,
      (async () => {
        const spec = state.models.models.find((m) => m.key === key);
        const ort = await loadOrt();
        const say = line(`正在下载模型 ${spec.label} …`);
        const bytes = await fetchBytes(siteUrl(`models/${spec.file}`), (got, total) =>
          say(
            total
              ? `正在下载模型 ${spec.label} …（${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB）`
              : `正在下载模型 ${spec.label} …（${(got / 1e6).toFixed(1)} MB）`
          )
        );
        const digest = await sha256Hex(bytes); // 与桌面版一样先核对权重指纹，不符就不用
        if (digest && digest !== spec.sha256) throw new Error('模型文件下载不完整，或与登记的指纹不符。请刷新页面重试。');
        say('正在载入模型 …');
        const session = await createSession(ort, bytes);
        return new Analyser(spec, ort, session);
      })().catch((e) => {
        analysers.delete(key);
        throw e;
      })
    );
  }
  return analysers.get(key);
}

// ---------------------------------------------------------------- 分析一张照片（与 app_b2.analyse 相同）
async function analyse(bytes, name, cameraId, sourceTime, analyser, progress) {
  const rec = { name, cameraId, sourceTime, ok: false, error: '', notes: [], table: [], jpg: null, jpgFull: null };
  if (isFrozenExternal(cameraId, sourceTime)) {
    rec.error = FROZEN_TEXT;
    return rec;
  }
  let decoded = null;
  try {
    try {
      decoded = await decodeImage(new Blob([bytes]));
    } catch (e) {
      rec.error = e instanceof DecodeError && e.message === 'too_large' ? TOO_LARGE_TEXT : ERROR_CN.image_read_failure;
      return rec;
    }
    const slow = !gpuAvailable();
    const r = await analyser.analyse(decoded, cameraId, async (done, total) => {
      if (total > 1) {
        progress(`分析 ${name} …（第 ${done}/${total} 片${slow ? '，这台设备用 CPU 推理，比较慢' : ''}）`);
        await nextFrame(); // 让页面先把进度画出来（标签页在后台时 requestAnimationFrame 不触发，所以加超时兜底）
      }
    });
    const stage = {};
    for (const f of r.fruits) stage[f.stage] = (stage[f.stage] ?? 0) + 1;
    const mature = r.fruits.reduce((n, f) => n + (f.state === 'ripe' ? 1 : 0), 0);
    // 带框图左上角只写不随标准变化的数量；采摘建议由页面按当前标准现算，不画进图里
    const header = [
      `成熟 ${mature} 颗 · 转色 ${stage.turning ?? 0} 颗 · 未熟 ${stage.unripe ?? 0} 颗（共 ${r.fruits.length} 颗）`,
      `拍摄 ${sourceTime || '时间未知'} · 机位 ${cameraId}`,
    ];
    rec.jpg = await canvasToJpeg(renderView(decoded.bitmap, r.fruits, r.area, header, 'roi'));
    if (r.area) rec.jpgFull = await canvasToJpeg(renderView(decoded.bitmap, r.fruits, r.area, header, 'full'));
    Object.assign(rec, {
      ok: true,
      total: r.fruits.length,
      mature,
      ripeScores: r.fruits.filter((f) => f.state === 'ripe').map((f) => Number(f.score.toFixed(4))),
      stage,
      notes: r.notes,
      table: r.fruits.map((f) => ({
        序号: f.index + 1,
        阶段: A.STAGE_CN[f.stage] ?? f.stage,
        成熟得分: f.score.toFixed(1),
        '位置（x1, y1, x2, y2）': f.boxGlobal.map((v) => fixed(v, 0)).join(', '),
      })),
    });
  } catch (e) {
    rec.error =
      e instanceof ImageError ? (ERROR_CN[e.code] ?? `这张照片没有给出结果（${e.code}）。`) : `这张照片处理失败（${e?.name ?? 'Error'}）。`;
  } finally {
    decoded?.bitmap.close();
  }
  return rec;
}

function advice(rec) {
  return A.pickAdvice({
    total: rec.total,
    mature: rec.mature,
    ripeScores: rec.ripeScores,
    ratioMin: state.ratioPct / 100,
    ripenessMin: state.ripenessMin,
  });
}

// ---------------------------------------------------------------- 提交与分析队列
async function submit(bytes, name, cameraId, sourceTime) {
  const digest = await sha256Hex(bytes);
  const key = digest ? digest.slice(0, 16) : `${name}:${bytes.length}`; // 同一张照片这次会话里只分析一次
  if (!state.done.has(key)) pending.set(key, { bytes, name, cameraId, sourceTime });
  processQueue();
}

async function processQueue() {
  if (state.busy) return;
  if (!pending.size) return;
  state.busy = true;
  statusBegin();
  try {
    const modelLine = statusLine('');
    const analyser = await getAnalyser(state.modelKey, (t) => statusLine(t));
    modelLine(`模型已载入：${state.models.models.find((m) => m.key === state.modelKey)?.label ?? state.modelKey}`);
    while (pending.size) {
      const [key, item] = pending.entries().next().value;
      pending.delete(key);
      const progress = statusLine(`分析 ${item.name} …`);
      const rec = await analyse(item.bytes, item.name, item.cameraId, item.sourceTime, analyser, progress);
      rec.key = key;
      rec.jpgUrl = rec.jpg ? URL.createObjectURL(rec.jpg) : null;
      rec.jpgFullUrl = rec.jpgFull ? URL.createObjectURL(rec.jpgFull) : null;
      state.results.push(rec);
      state.done.add(key);
      renderAll();
    }
    statusDone();
  } catch (e) {
    statusError(`没能开始分析：${e?.message ?? e}`);
  } finally {
    state.busy = false;
  }
}

function clearResults() {
  for (const rec of state.results) {
    for (const url of [rec.jpgUrl, rec.jpgFullUrl, rec.csvUrl]) if (url) URL.revokeObjectURL(url);
  }
  state.results = [];
  state.done.clear();
  cards.clear();
  renderAll();
}

// ---------------------------------------------------------------- 页面显示
function buildViewGroup() {
  const group = $('view-group');
  group.replaceChildren();
  for (const view of VIEWS) {
    const input = h('input', { type: 'radio', name: 'view', value: view });
    input.checked = view === state.view;
    input.addEventListener('change', () => {
      if (input.checked) {
        state.view = view;
        refreshAdvice();
      }
    });
    group.append(h('label', { class: 'radio-item' }, input, h('span', { class: 'radio-dot' }), h('span', { text: view })));
  }
}

/** 新的结果到了、换了模型、清空之后：重建整页的结果部分。 */
function renderAll() {
  const has = state.results.length > 0;
  $('empty-hint').hidden = has;
  $('results').hidden = !has;
  const host = $('cards');
  host.replaceChildren(); // 卡片、分隔线、筛选提示一起清掉再重建
  cards.clear();
  if (!has) return;
  $('ratio-slider').value = state.ratioPct;
  $('ripeness-slider').value = state.ripenessMin;
  buildViewGroup();
  // 分析成功的照片按分析先后排列；没分析成功的照片不看筛选，总是列在最后，免得悄悄漏掉
  const failed = state.results.filter((r) => !r.ok);
  for (const rec of state.results) {
    if (!rec.ok) continue;
    const c = resultCard(rec);
    cards.set(rec.key, c);
    host.append(c.el, h('hr', { class: 'divider' }));
  }
  if (failed.length) {
    host.append(h('div', { class: 'failed-title', text: `没分析成功的照片（${failed.length} 张）` }));
    for (const rec of failed) host.append(failedCard(rec).el, h('hr', { class: 'divider' }));
  }
  refreshAdvice();
}

/** 生成一张分析成功照片的卡片；随标准和筛选变化的部分记在返回的对象里，由 refreshAdvice 更新。 */
function resultCard(rec) {
  const stem = stemOf(rec.name);
  const alert = h('div', { class: `alert ${ALERT_CLASS.pick}` });
  const img = h('img', { alt: rec.name });
  const metrics = [h('div'), h('div'), h('div')];
  const counts = h('div', { class: 'caption' });
  const detail = h('div', { class: 'detail' });
  const hints = h('div', { class: 'caption' });
  const other = h('div', { class: 'caption' });
  const tableHost = h('div');
  const download = h('a', { class: 'btn', text: '下载带框图' });
  const el = h('div', { class: 'card' }, alert, h('div', { class: 'card-row' },
    h('div', { class: 'card-image' }, img, h('div', { class: 'caption', text: '黄色描边的是疑似成熟的果；标签写着序号、阶段和得分。' }), download),
    h('div', { class: 'card-info' },
      h('div', { class: 'card-metrics' },
        h('div', { class: 'metric', title: '阶段为成熟或全熟的果，也就是系统判定的疑似成熟果' }, h('div', { class: 'metric-label', text: '成熟果实' }), metrics[0]),
        h('div', { class: 'metric', title: '成熟果数 ÷ 检出的果总数' }, h('div', { class: 'metric-label', text: '成熟果占比' }), metrics[1]),
        h('div', { class: 'metric', title: '成熟果的成熟得分（0–100）的平均值' }, h('div', { class: 'metric-label', text: '成熟果平均得分' }), metrics[2])),
      counts, detail, hints, other, tableHost)));
  return { el, alert, img, metrics, counts, detail, hints, other, tableHost, download, stem, csvUrl: null };
}

function failedCard(rec) {
  return {
    el: h('div', { class: 'card' }, h('div', { class: 'alert alert-error', role: 'alert' },
      h('strong', { text: '没能分析这张照片' }), h('span', { class: 'file', text: rec.name }), ` — ${rec.error}`)),
  };
}

/** 标准的滑块、筛选、“显示整张图”变了：只更新文字和显示与否，不重新推理，也不重新解码图片。 */
function refreshAdvice() {
  const ratioMin = state.ratioPct / 100;
  $('ratio-value').textContent = `${state.ratioPct}%`;
  $('ripeness-value').textContent = String(state.ripenessMin);
  $('rule-text').textContent = `${A.describeRule(ratioMin, state.ripenessMin)}调整后，下面的汇总和建议会立即按新标准重算，不用重新分析照片。`;

  const ok = state.results.filter((r) => r.ok);
  const kinds = ok.map((r) => advice(r).kind);
  $('m-photos').textContent = `${state.results.length} 张`;
  $('m-mature').textContent = `${ok.reduce((n, r) => n + r.mature, 0)} 颗`;
  $('m-pick').textContent = `${kinds.filter((k) => k === A.PICK).length} 张`;
  $('m-none').textContent = `${kinds.filter((k) => k === A.NONE).length} 张`;

  let shown = 0;
  for (const rec of state.results) {
    const c = cards.get(rec.key);
    if (!rec.ok) continue;
    const { kind, title, detail } = advice(rec);
    const visible = kind === VIEW_KIND[state.view];
    c.el.hidden = !visible;
    const divider = c.el.nextElementSibling; // 卡片后面的分隔线
    if (divider?.tagName === 'HR') divider.hidden = !visible;
    if (!visible) continue;
    shown++;
    c.alert.className = `alert ${ALERT_CLASS[kind]}`;
    c.alert.replaceChildren(h('strong', { text: title }), h('span', { class: 'file', text: rec.name }));

    const url = state.fullView && rec.jpgFullUrl ? rec.jpgFullUrl : rec.jpgUrl;
    if (c.img.getAttribute('src') !== url) c.img.setAttribute('src', url);
    c.download.setAttribute('href', url);
    c.download.setAttribute('download', `${c.stem}_带框图.jpg`);

    const mean = A.ripeMean(rec.ripeScores);
    c.metrics[0].replaceChildren(h('div', { class: 'metric-value', text: `${rec.mature} 颗` }));
    c.metrics[1].replaceChildren(h('div', { class: 'metric-value', text: percent0(A.ripeRatio(rec.total, rec.mature)) }));
    c.metrics[2].replaceChildren(h('div', { class: 'metric-value', text: mean === null ? '—' : mean.toFixed(1) }));
    c.counts.textContent = `共检出 ${rec.total} 颗果：转色 ${rec.stage.turning ?? 0} 颗 · 未熟 ${rec.stage.unripe ?? 0} 颗 · 全熟 ${rec.stage.full ?? 0} 颗`;
    c.detail.textContent = detail;
    const hintList = rec.notes.filter((n) => n in CONDITION_HINTS).map((n) => CONDITION_HINTS[n]);
    const otherList = rec.notes.filter((n) => !(n in CONDITION_HINTS) && n !== WHOLE_IMAGE_NOTE);
    c.hints.textContent = hintList.length ? `拍摄提示：${hintList.join('；')}。` : '';
    c.hints.hidden = !hintList.length;
    c.other.textContent = otherList.join('；');
    c.other.hidden = !otherList.length;

    if (!c.tableHost.childElementCount) {
      if (rec.table.length) {
        c.csvUrl = URL.createObjectURL(new Blob([csvBytes(rec.table, TABLE_COLUMNS)], { type: 'text/csv;charset=utf-8' }));
        c.tableHost.append(
          h('table', { class: 'fruits' },
            h('thead', null, h('tr', null, TABLE_COLUMNS.map((k) => h('th', { text: k })))),
            h('tbody', null, rec.table.map((row) => h('tr', null, TABLE_COLUMNS.map((k) => h('td', { text: row[k] })))))),
          h('a', { class: 'btn', text: '下载逐果表格', href: c.csvUrl, download: `${c.stem}_逐果.csv` })
        );
      } else {
        c.tableHost.append(h('div', { class: 'caption', text: '没有检出果实，没有逐果记录。' }));
      }
    }
  }

  // 当前筛选下一张都没有时的提示，放在最前面
  let empty = $('cards').querySelector('.empty-view');
  if (shown) empty?.remove();
  else if (!empty) $('cards').prepend(h('p', { class: 'caption empty-view', text: `这次没有“${state.view}”的照片。` }));
}

// ---------------------------------------------------------------- 启动
async function main() {
  document.title = '大棚监控 · 草莓成熟度照片分析';
  try {
    [state.models, state.cameras, state.samples] = await Promise.all([
      fetchJson('models/models.json'),
      fetchJson('assets/cameras.json').then((d) => d.cameras ?? {}),
      fetchJson('samples/samples.json').catch(() => null),
    ]);
  } catch (e) {
    statusError(`页面没能启动：${e?.message ?? e}`);
    return;
  }
  buildModelGroup();

  if (state.samples?.samples?.length) {
    const grid = $('samples');
    state.samples.samples.forEach((s, i) => {
      grid.append(h('button', { class: 'btn', type: 'button', title: `机位 ${s.camera_id} · ${s.source_time}`, onclick: () => loadSample(s) }, `示例 ${i + 1}`));
    });
    $('sample-section').hidden = false;
    showAttribution();
  } else {
    $('empty-hint').textContent = '上传照片，结果会显示在这里。'; // 没有放示例照片时，不提左侧的示例
  }

  const input = $('file-input');
  input.addEventListener('change', () => upload(input.files));
  const zone = $('dropzone');
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('drag');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('drag');
    upload(e.dataTransfer.files);
  });

  $('ratio-slider').addEventListener('input', (e) => {
    state.ratioPct = Number(e.target.value);
    refreshAdvice();
  });
  $('ripeness-slider').addEventListener('input', (e) => {
    state.ripenessMin = Number(e.target.value);
    refreshAdvice();
  });
  $('full-view').addEventListener('change', (e) => {
    state.fullView = e.target.checked;
    refreshAdvice();
  });
  $('clear').addEventListener('click', () => clearResults());
  window.addEventListener('pagehide', () => {
    for (const rec of state.results) for (const url of [rec.jpgUrl, rec.jpgFullUrl]) if (url) URL.revokeObjectURL(url);
  });
}

async function upload(files) {
  for (const file of files ?? []) {
    const { cameraId, sourceTime } = describeUpload(file.name, state.cameras);
    await submit(new Uint8Array(await file.arrayBuffer()), file.name, cameraId, sourceTime);
  }
  $('file-input').value = '';
}

async function loadSample(s) {
  const res = await fetch(siteUrl(`samples/${encodeURIComponent(s.name)}`));
  if (!res.ok) {
    toast(`示例照片 ${s.name} 读取失败`);
    return;
  }
  await submit(new Uint8Array(await res.arrayBuffer()), s.name, s.camera_id, s.source_time);
}

/** 示例照片的出处和许可（照片来自公开数据集，要求署名）。说明里的 DOI 链接到数据集页面。 */
function showAttribution() {
  const text = state.samples?.attribution;
  if (!text) return;
  const note = $('sample-note');
  const doi = state.samples.source?.doi;
  const at = doi ? text.indexOf(doi) : -1;
  if (at < 0) {
    note.textContent = text;
  } else {
    note.replaceChildren(
      text.slice(0, at),
      h('a', { href: state.samples.attribution_url ?? `https://doi.org/${doi}`, target: '_blank', rel: 'noopener noreferrer', text: doi }),
      text.slice(at + doi.length),
    );
  }
  note.hidden = false;
}

main();
