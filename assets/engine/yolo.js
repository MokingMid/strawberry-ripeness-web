// YOLO 检测模型在网页里的前后处理，对应 ultralytics 的 predict 流程（v8.4 的实现）：
//   LetterBox 预处理 → 模型（ONNX，在 engine.js 里跑）→ non_max_suppression → scale_boxes。
//
// 模型的原始输出是 [1, 4 + 类别数, 候选框数]：前 4 行是框的中心点和宽高（输入图上的像素），
// 后面每行是一个类别的得分（已经过 sigmoid）。NMS、坐标换算这里按 ultralytics 的做法一步步写，
// 连 float32 的运算顺序也照着来，结果才和桌面版对得上。

import { pyRound } from './format.js';
import { resize } from './cv.js';

const f32 = Math.fround;
const MAX_WH = 7680; // NMS 里按类别给框坐标加的偏移量（ultralytics 的 max_wh）

/** ultralytics LetterBox.get_params：等比缩放到不超过 imgsz，四周补边。 */
export function letterbox(height, width, imgsz, auto, stride) {
  const r = Math.min(imgsz / height, imgsz / width);
  const newW = Math.max(pyRound(width * r), 1);
  const newH = Math.max(pyRound(height * r), 1);
  let dw = imgsz - newW;
  let dh = imgsz - newH;
  if (auto) {
    // 最小矩形：只补到 stride 的整数倍
    dw %= stride;
    dh %= stride;
  }
  dw /= 2;
  dh /= 2;
  const top = pyRound(dh - 0.1);
  const bottom = pyRound(dh + 0.1);
  const left = pyRound(dw - 0.1);
  const right = pyRound(dw + 0.1);
  return { newW, newH, top, bottom, left, right, width: newW + left + right, height: newH + top + bottom };
}

/** 把一个切片（RGB）变成模型的输入：缩放补边后转成 0–1 的 CHW。返回 Float32Array 和实际尺寸。 */
export function makeInput(rgb, width, height, imgsz, auto, stride) {
  const p = letterbox(height, width, imgsz, auto, stride);
  const resized = p.newW === width && p.newH === height ? rgb : resize(rgb, width, height, p.newW, p.newH);
  const plane = p.width * p.height;
  const out = new Float32Array(plane * 3);
  out.fill(f32(114 / 255)); // 补边是灰色 114
  for (let y = 0; y < p.newH; y++) {
    const from = y * p.newW * 3;
    const to = (y + p.top) * p.width + p.left;
    for (let x = 0; x < p.newW; x++) {
      const s = from + x * 3;
      out[to + x] = f32(resized[s] / 255);
      out[plane + to + x] = f32(resized[s + 1] / 255);
      out[plane * 2 + to + x] = f32(resized[s + 2] / 255);
    }
  }
  return { data: out, width: p.width, height: p.height, letterbox: p };
}

/** ultralytics non_max_suppression（单张图，只用最高得分的类别，按类别做 NMS）。
 *  `out` 是模型输出 [1, 4 + nc, anchors]；返回按得分从高到低排的检测。 */
export function nonMaxSuppression(out, anchors, nc, confThres, iouThres, maxDet, float64Nms) {
  const x1 = [];
  const y1 = [];
  const x2 = [];
  const y2 = [];
  const scores = [];
  const classes = [];
  const probs = [];
  const confF32 = f32(confThres); // torch 把阈值转成 float32 再比较
  for (let a = 0; a < anchors; a++) {
    let best = -1;
    let cls = 0;
    for (let c = 0; c < nc; c++) {
      const s = out[(4 + c) * anchors + a];
      if (s > best) {
        best = s;
        cls = c;
      }
    }
    if (!(best > confF32)) continue; // 与 ultralytics 相同：严格大于阈值才算候选
    const cx = out[a];
    const cy = out[anchors + a];
    const halfW = out[2 * anchors + a] / 2;
    const halfH = out[3 * anchors + a] / 2;
    x1.push(f32(cx - halfW));
    y1.push(f32(cy - halfH));
    x2.push(f32(cx + halfW));
    y2.push(f32(cy + halfH));
    scores.push(best);
    classes.push(cls);
    const p = new Array(nc);
    for (let c = 0; c < nc; c++) p[c] = out[(4 + c) * anchors + a];
    probs.push(p);
  }
  const n = scores.length;
  if (n === 0) return [];

  // 得分降序；得分相同时保持原次序（numpy 的稳定排序）
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((i, j) => scores[j] - scores[i] || i - j);

  // torch 版在批量大于 1 时用 float64 做 NMS，否则用 float32（按类别加偏移量后算 IoU）
  const bx1 = new Float64Array(n);
  const by1 = new Float64Array(n);
  const bx2 = new Float64Array(n);
  const by2 = new Float64Array(n);
  const area = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (float64Nms) {
      bx1[i] = x1[i] + classes[i] * MAX_WH;
      by1[i] = y1[i];
      bx2[i] = x2[i] + classes[i] * MAX_WH;
      by2[i] = y2[i];
      area[i] = (bx2[i] - bx1[i]) * (by2[i] - by1[i]);
    } else {
      bx1[i] = f32(x1[i] + f32(classes[i] * MAX_WH));
      by1[i] = y1[i];
      bx2[i] = f32(x2[i] + f32(classes[i] * MAX_WH));
      by2[i] = y2[i];
      area[i] = f32(f32(bx2[i] - bx1[i]) * f32(by2[i] - by1[i]));
    }
  }
  const thr = float64Nms ? iouThres : f32(iouThres);
  const keep = [];
  const dropped = new Uint8Array(n);
  for (let oi = 0; oi < n; oi++) {
    const i = order[oi];
    if (dropped[i]) continue;
    keep.push(i);
    if (keep.length >= maxDet) break;
    for (let oj = oi + 1; oj < n; oj++) {
      const j = order[oj];
      if (dropped[j]) continue;
      let w = Math.min(bx2[i], bx2[j]) - Math.max(bx1[i], bx1[j]);
      let h = Math.min(by2[i], by2[j]) - Math.max(by1[i], by1[j]);
      if (float64Nms) {
        w = Math.max(w, 0);
        h = Math.max(h, 0);
        const inter = w * h;
        if (inter / (area[i] + area[j] - inter) > thr) dropped[j] = 1;
      } else {
        w = Math.max(f32(w), 0);
        h = Math.max(f32(h), 0);
        const inter = f32(w * h);
        const over = f32(inter / f32(f32(area[i] + area[j]) - inter));
        if (over > thr) dropped[j] = 1;
      }
    }
  }
  return keep.map((i) => ({ box: [x1[i], y1[i], x2[i], y2[i]], conf: scores[i], cls: classes[i], probs: probs[i] }));
}

/** ultralytics ops.scale_boxes：把输入图上的框换算回切片坐标，并裁到图内。 */
export function scaleBoxes(box, inputHeight, inputWidth, srcHeight, srcWidth) {
  const gain = Math.min(inputHeight / srcHeight, inputWidth / srcWidth);
  const newH = Math.max(pyRound(srcHeight * gain), 1);
  const newW = Math.max(pyRound(srcWidth * gain), 1);
  const gainY = newH / srcHeight;
  const gainX = newW / srcWidth;
  const padX = pyRound((inputWidth - newW) / 2 - 0.1);
  const padY = pyRound((inputHeight - newH) / 2 - 0.1);
  const out = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const pad = k % 2 ? padY : padX;
    const g = k % 2 ? gainY : gainX;
    let v = box[k]; // torch 在显卡上的 float32 运算：先减去补边，再乘以缩放的倒数（倒数先按双精度算出，再转成 float32 相乘）
    if (pad) v = f32(v - pad);
    if (g !== 1) v = f32(v * f32(1 / g));
    out[k] = Math.min(Math.max(v, 0), k % 2 ? srcHeight : srcWidth);
  }
  return out;
}
