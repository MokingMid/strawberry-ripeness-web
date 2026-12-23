// 在 Node 里核对网页引擎（assets/engine/）：
//   1. OpenCV 函数的 JS 实现与 OpenCV 的输出逐字节比较（样本由 tools/make_cv_cases.py 生成）；
//   2. 用原始像素跑完整的分析流程，与桌面版的参考答案（tools/make_reference.py 生成）逐果比较；
//   3. 采摘建议与桌面版的 b2/advice.py 逐字比较（样本由 tools/make_advice_cases.py 生成）。
//
// 在 github_web/ 下运行：
//     node tools/validate_node.mjs cv        只做第 1 项，几秒
//     node tools/validate_node.mjs nms       只核对预处理、NMS 和坐标换算，几秒
//     node tools/validate_node.mjs advice    只做第 3 项，几秒
//     node tools/validate_node.mjs engine    只做第 2 项，纯 wasm 单线程，本机约 5 分钟
//     node tools/validate_node.mjs           全部都做
// 比较规则（逐果）与 B2 的集成测试相同：按框位置配对（IoU 最大且 ≥ 0.9），再比状态、阶段、检测类别和数值。

import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { compare } from './compare.mjs';

const WEB = join(dirname(fileURLToPath(import.meta.url)), '..');
const WORK = join(WEB, 'tools', '_work');
const mode = process.argv[2] ?? 'all';

const cv = await import(pathToFileURL(join(WEB, 'assets', 'engine', 'cv.js')).href);
const { fixed, percent0, pyRound } = await import(pathToFileURL(join(WEB, 'assets', 'engine', 'format.js')).href);
const A = await import(pathToFileURL(join(WEB, 'assets', 'engine', 'advice.js')).href);

function checkCv() {
  const cases = JSON.parse(readFileSync(join(WORK, 'cv', 'cases.json'), 'utf8'));
  let bad = 0;
  for (const c of cases) {
    const input = readFileSync(join(WORK, 'cv', `${c.name}.in`));
    const want = readFileSync(join(WORK, 'cv', `${c.name}.out`));
    let got;
    let extra = '';
    if (c.kind === 'resize') got = cv.resize(input, c.sw, c.sh, c.dw, c.dh);
    else if (c.kind === 'hsv') {
      got = new Uint8Array(input.length);
      for (let i = 0; i < input.length; i += 3) got.set(cv.hsv(input[i], input[i + 1], input[i + 2]), i);
    } else {
      got = new Uint8Array(input.length / 3);
      for (let i = 0, p = 0; i < got.length; i++, p += 3) got[i] = cv.gray(input[p], input[p + 1], input[p + 2]);
      const mean = cv.mean8(got);
      const lap = cv.laplacianVar(got, c.w, c.h);
      extra = ` mean ${mean}（OpenCV ${c.mean}） 拉普拉斯方差 ${lap}（OpenCV ${c.lap_var}）`;
      if (mean !== c.mean || Math.abs(lap - c.lap_var) > 1e-9 * Math.max(1, c.lap_var)) bad++;
    }
    let diff = 0;
    if (got.length !== want.length) diff = -1;
    else for (let i = 0; i < got.length; i++) if (got[i] !== want[i]) diff++;
    if (diff !== 0) bad++;
    console.log(`${diff === 0 ? '一致' : '不同'}  ${c.name}${diff > 0 ? `：${diff} 个值不同` : ''}${extra}`);
  }
  // Python 的 round 和格式化
  const expect = [
    [pyRound(2.5), 2], [pyRound(3.5), 4], [pyRound(-2.5), -2], [pyRound(-3.5), -4], [pyRound(0.5), 0], [pyRound(1.5), 2], [pyRound(2.4), 2],
    [percent0(1 / 8), '12%'], [percent0(5 / 8), '62%'], [percent0(1 / 3), '33%'], [percent0(0), '0%'], [percent0(0.29), '29%'],
    [fixed(86.65, 1), '86.7'], [fixed(2.5, 0), '2'], [fixed(3.5, 0), '4'], [fixed(86.75, 0), '87'],
  ];
  for (const [got, want] of expect) {
    if (got !== want) {
      bad++;
      console.log('格式化不同：', got, '应为', want);
    }
  }
  console.log(bad === 0 ? `OpenCV 函数：${cases.length} 个样本全部逐字节一致` : `OpenCV 函数：${bad} 个样本不一致`);
  return bad === 0;
}

async function checkEngine() {
  const ortMod = await import(pathToFileURL(join(WEB, 'vendor', 'ort.wasm.bundle.min.mjs')).href);
  const ort = ortMod.InferenceSession ? ortMod : ortMod.default;
  ort.env.wasm.wasmBinary = readFileSync(join(WEB, 'vendor', 'ort-wasm-simd-threaded.wasm'));
  ort.env.wasm.numThreads = 1;
  const { Analyser } = await import(pathToFileURL(join(WEB, 'assets', 'engine', 'engine.js')).href);
  const models = JSON.parse(readFileSync(join(WEB, 'models', 'models.json'), 'utf8'));
  const ref = JSON.parse(readFileSync(join(WORK, 'reference.json'), 'utf8'));
  let failures = 0;
  for (const spec of models.models) {
    const session = await ort.InferenceSession.create(readFileSync(join(WEB, 'models', spec.file)), { executionProviders: ['wasm'] });
    const analyser = new Analyser(spec, ort, session);
    for (const [id, info] of Object.entries(ref.images)) {
      if (!info.raw) continue;
      const pixels = readFileSync(join(WORK, info.raw));
      const w = info.width;
      const h = info.height;
      const t0 = Date.now();
      const r = await analyser.analyse({ data: new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.length), width: w, height: h }, info.camera_id);
      const ms = Date.now() - t0;
      const report = compare(r, ref.results[spec.key][id]);
      failures += report.ok ? 0 : 1;
      console.log(`[${spec.key}] ${id}（${w}×${h}，${r.tileCount} 片，${(ms / 1000).toFixed(0)} 秒）：${report.text}`);
    }
  }
  console.log(failures === 0 ? '引擎：全部与桌面版一致' : `引擎：${failures} 项不一致`);
  return failures === 0;
}

/** 单独核对预处理、NMS 和坐标换算：同一份像素、同一份模型原始输出，分别用 ultralytics 和 JS 处理，逐个比较。 */
async function checkNms() {
  const { makeInput, nonMaxSuppression, scaleBoxes } = await import(pathToFileURL(join(WEB, 'assets', 'engine', 'yolo.js')).href);
  const models = JSON.parse(readFileSync(join(WEB, 'models', 'models.json'), 'utf8'));
  const cases = JSON.parse(readFileSync(join(WORK, 'nms', 'cases.json'), 'utf8'));
  const floats = (buf) => new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  let bad = 0;
  for (const c of cases) {
    const spec = models.models.find((m) => m.key === c.key);
    const dir = join(WORK, 'nms');
    const rgb = readFileSync(join(dir, `${c.name}.rgb`));
    const input = makeInput(new Uint8Array(rgb.buffer, rgb.byteOffset, rgb.length), c.width, c.height, spec.imgsz, true, 32);
    const wantInput = floats(readFileSync(join(dir, `${c.name}.input`)));
    const problems = [];
    let inputDiff = 0;
    if (input.data.length !== wantInput.length) inputDiff = -1;
    else for (let i = 0; i < input.data.length; i++) if (input.data[i] !== wantInput[i]) inputDiff++;
    if (inputDiff) problems.push(`预处理有 ${inputDiff} 个值不同`);
    if (input.height !== c.input_hw[0] || input.width !== c.input_hw[1]) {
      problems.push(`输入尺寸不同：网页 ${input.height}×${input.width}，ultralytics ${c.input_hw.join('×')}`);
    }
    const raw = floats(readFileSync(join(dir, `${c.name}.raw`)));
    const dets = nonMaxSuppression(raw, raw.length / 6, 2, c.conf, c.iou, c.max_det, c.batch > 1);
    const scaled = dets.map((d) => scaleBoxes(d.box, input.height, input.width, c.height, c.width));
    if (scaled.length !== c.boxes.length) problems.push(`检出数不同：网页 ${scaled.length}，ultralytics ${c.boxes.length}`);
    let maxBox = 0;
    let maxConf = 0;
    let maxProb = 0;
    for (let i = 0; i < Math.min(scaled.length, c.boxes.length); i++) {
      for (let k = 0; k < 4; k++) maxBox = Math.max(maxBox, Math.abs(scaled[i][k] - c.boxes[i][k]));
      maxConf = Math.max(maxConf, Math.abs(dets[i].conf - c.conf_out[i]));
      maxProb = Math.max(maxProb, Math.abs(dets[i].probs[0] - c.probs[i][0]));
      if (dets[i].cls !== c.cls[i]) problems.push(`第 ${i + 1} 个检出的类别不同`);
    }
    if (maxBox > 1e-5) problems.push(`框坐标最大差 ${maxBox}`);
    if (maxConf > 0 || maxProb > 0) problems.push(`得分最大差 ${Math.max(maxConf, maxProb)}`);
    if (problems.length) bad++;
    console.log(`${problems.length ? '不同：' + problems.join('；') : '一致'}  ${c.name}（输入 ${input.height}×${input.width}，${scaled.length} 个检出，框坐标最大差 ${maxBox.toExponential(1)}）`);
  }
  console.log(bad === 0 ? `NMS 与预处理：${cases.length} 个样本全部与 ultralytics 一致` : `NMS 与预处理：${bad} 个样本不一致`);
  return bad === 0;
}

/** 采摘建议：与桌面版的 b2/advice.py 逐字比较（样本由 tools/make_advice_cases.py 生成）。 */
function checkAdvice() {
  const data = JSON.parse(readFileSync(join(WORK, 'advice', 'cases.json'), 'utf8'));
  let bad = 0;
  for (const c of data.cases) {
    const got = A.pickAdvice({ total: c.total, mature: c.mature, ripeScores: c.ripe_scores, ratioMin: c.ratio_min, ripenessMin: c.ripeness_min });
    const want = { kind: c.want[0], title: c.want[1], detail: c.want[2] };
    if (got.kind !== want.kind || got.title !== want.title || got.detail !== want.detail) {
      bad++;
      if (bad <= 5) console.log('不同：', JSON.stringify({ ...c, got }));
    }
  }
  let ruleBad = 0;
  for (const r of data.rules) {
    const got = A.describeRule(r.ratio_min, r.ripeness_min);
    if (got !== r.text) {
      ruleBad++;
      if (ruleBad <= 3) console.log('标准说明不同：', got, '应为', r.text);
    }
  }
  console.log(
    bad === 0 && ruleBad === 0
      ? `采摘建议：${data.cases.length} 个样本、${data.rules.length} 条标准说明全部与桌面版逐字相同`
      : `采摘建议：${bad} 个样本不同，标准说明 ${ruleBad} 条不同`,
  );
  return bad === 0 && ruleBad === 0;
}

let ok = true;
if (mode === 'all' || mode === 'cv') ok = checkCv() && ok;
if (mode === 'all' || mode === 'nms') ok = (await checkNms()) && ok;
if (mode === 'all' || mode === 'advice') ok = checkAdvice() && ok;
if (mode === 'all' || mode === 'engine') ok = (await checkEngine()) && ok;
process.exit(ok ? 0 : 1);
