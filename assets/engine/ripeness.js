// 成熟度评估（交付工程 strawberry/ripeness.py、analyzer.py 里的 assess_fruit）的等价实现。
// 成熟度得分 = 模型概率 × 100 × 权重 + 颜色得分 × (1 − 权重)；颜色得分由“成片红占比”按锚点分段线性得到。

import { gray, hsv, laplacianVar, mean8, resize } from './cv.js';
import { pyRound } from './format.js';

export const PICKABLE_STAGES = ['ripe', 'full'];

/** scene_brightness：整图明度（HSV 的 V）的中位数，作为“深红”的相对基准。长边缩到不超过 320。 */
export function sceneBrightness(rgb, width, height) {
  const scale = Math.min(320 / Math.max(height, width), 1.0);
  let small = rgb;
  let w = width;
  let h = height;
  if (scale !== 1.0) {
    w = Math.max(Math.trunc(width * scale), 1);
    h = Math.max(Math.trunc(height * scale), 1);
    small = resize(rgb, width, height, w, h);
  }
  const n = w * h;
  const values = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 3) values[i] = Math.max(small[p], small[p + 1], small[p + 2]);
  values.sort();
  const mid = n >> 1;
  return n % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}

/** color_features：检测框内接椭圆里的颜色占比。框的四角基本是背景，所以只统计椭圆里的像素。 */
export function colorFeatures(rgb, imgWidth, x1, y1, x2, y2, color, sceneV) {
  const w = x2 - x1;
  const h = y2 - y1;
  if (h < 3 || w < 3) return { red_ratio: 0, deep_red_ratio: 0, green_ratio: 0, pale_ratio: 0 };
  const cx = (w - 1) / 2;
  const cy = (h - 1) / 2;
  const halfW = Math.max(w / 2, 1e-6);
  const halfH = Math.max(h / 2, 1e-6);
  const vCap = Math.min(color.deep_red_v_max, color.deep_red_scene_ratio * sceneV);
  let n = 0;
  let red = 0;
  let deep = 0;
  let green = 0;
  let pale = 0;
  for (let y = 0; y < h; y++) {
    const ny = (y - cy) / halfH;
    const ny2 = ny * ny;
    const row = (y1 + y) * imgWidth + x1;
    for (let x = 0; x < w; x++) {
      const nx = (x - cx) / halfW;
      if (nx * nx + ny2 > 1) continue;
      const p = (row + x) * 3;
      const [hue, sat, val] = hsv(rgb[p], rgb[p + 1], rgb[p + 2]);
      if (sat <= color.pale_s_max && val >= color.pale_v_min) pale++;
      if (hue >= color.green_h_min && hue <= color.green_h_max && sat >= color.green_s_min && val >= color.green_v_min) green++;
      const isRed = (hue <= color.red_h_max || hue >= color.red_h_min) && sat >= color.red_s_min && val >= color.red_v_min;
      if (isRed) {
        red++;
        if (sat >= color.deep_red_s_min && val <= vCap) deep++;
      }
      n++;
    }
  }
  const d = n || 1;
  return { red_ratio: red / d, deep_red_ratio: deep / d, green_ratio: green / d, pale_ratio: pale / d };
}

/** np.interp：成片红占比 → 颜色得分，分段线性（两端以外取端点的值）。 */
function interp(x, xs, ys) {
  const n = xs.length;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) {
    if (x > xs[n - 1]) return ys[n - 1];
    const j = n - 2;
    return ((ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])) * (x - xs[j]) + ys[j];
  }
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const j = lo;
  return ((ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])) * (x - xs[j]) + ys[j];
}

/** 融合模型概率与颜色，返回 [成熟度得分, 颜色得分]，都在 0–100。 */
export function ripenessScore(pRipe, redRatio, scoreCfg) {
  const anchors = scoreCfg.anchors_red;
  const xs = anchors.map((a) => a[0]);
  const ys = anchors.map((a) => a[1]);
  const cs = interp(redRatio, xs, ys);
  const s = scoreCfg.model_weight * 100.0 * pRipe + (1.0 - scoreCfg.model_weight) * cs;
  return [Math.min(Math.max(s, 0.0), 100.0), Math.min(Math.max(cs, 0.0), 100.0)];
}

/** 成熟度得分 → 阶段：unripe / turning / ripe / full。 */
export function stageOf(score, decision) {
  if (score >= decision.stage_full) return 'full';
  if (score >= decision.stage_ripe) return 'ripe';
  if (score >= decision.stage_turning) return 'turning';
  return 'unripe';
}

/** 可采果的深红占比达到阈值 → 疑似过熟。 */
export function overripeFlag(stage, deepRedRatio, decision) {
  return PICKABLE_STAGES.includes(stage) && deepRedRatio >= decision.deep_red_flag;
}

/** assess_fruit：对单个检测框做成熟度评估。``det.box`` 是观察区裁片上的坐标。 */
export function assessFruit(index, det, crop, cfg, sceneV) {
  const w = crop.width;
  const h = crop.height;
  const x1 = Math.max(Math.trunc(pyRound(det.box[0])), 0);
  const y1 = Math.max(Math.trunc(pyRound(det.box[1])), 0);
  const x2 = Math.min(Math.trunc(pyRound(det.box[2])), w);
  const y2 = Math.min(Math.trunc(pyRound(det.box[3])), h);
  const feats = colorFeatures(crop.data, w, x1, y1, x2, y2, cfg.color, sceneV);
  const [score, colorScore] = ripenessScore(det.pRipe, feats.red_ratio, cfg.score);
  const stage = stageOf(score, cfg.decision);
  const flag = overripeFlag(stage, feats.deep_red_ratio, cfg.decision);
  return {
    index,
    box: [x1, y1, x2, y2],
    detClass: det.cls,
    detConf: det.conf,
    pRipe: det.pRipe,
    redRatio: feats.red_ratio,
    deepRedRatio: feats.deep_red_ratio,
    greenRatio: feats.green_ratio,
    paleRatio: feats.pale_ratio,
    colorScore,
    score,
    stage,
    overripeFlag: flag,
    pick: PICKABLE_STAGES.includes(stage),
  };
}

function toGray(rgb) {
  const n = rgb.length / 3;
  const out = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 3) out[i] = gray(rgb[p], rgb[p + 1], rgb[p + 2]);
  return out;
}

/** image_conditions：偏暗 / 过曝 / 模糊 的提示（阈值是经验值），只提示，不改变结果。 */
export function imageConditions(crop) {
  const h = crop.height;
  const w = crop.width;
  let g;
  let gw;
  let gh;
  if (w > 640) {
    gw = 320;
    gh = Math.max(Math.trunc((320 * h) / w), 1);
    g = toGray(resize(crop.data, w, h, gw, gh));
  } else {
    gw = w;
    gh = h;
    g = toGray(crop.data);
  }
  const mean = mean8(g);
  const blur = laplacianVar(g, gw, gh);
  const flags = [];
  if (mean < 45) flags.push('偏暗');
  else if (mean > 215) flags.push('过曝');
  if (blur < 60) flags.push('模糊');
  return flags;
}
