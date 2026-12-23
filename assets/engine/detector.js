// 原 B 的检测封装（交付工程 strawberry/detector.py）的等价实现：
// 切片坐标、切片合并（merge_tile_detections）。逐行照搬，阈值和顺序都不改。

import { pyRound } from './format.js';

/** tile_coords(h, w, size, overlap)：切片坐标 (x0, y0, x1, y1)，相邻切片按 overlap 比例重叠。 */
export function tileCoords(h, w, size, overlap) {
  function starts(length) {
    if (length <= size) return [0];
    const step = Math.max(Math.trunc(pyRound(size * (1.0 - overlap))), 1);
    const xs = [];
    for (let x = 0; x <= length - size; x += step) xs.push(x);
    if (xs[xs.length - 1] !== length - size) xs.push(length - size);
    return xs;
  }
  const ys = starts(h);
  const xs = starts(w);
  const coords = [];
  for (const y of ys) for (const x of xs) coords.push([x, y, Math.min(x + size, w), Math.min(y + size, h)]);
  return coords;
}

/** StrawberryDetector.use_tiles：tile_size 为 0 时自动（长边超过 1.5 倍输入尺寸就切片）。 */
export function useTiles(imgsz, tileSize, h, w) {
  if (tileSize < 0) return false;
  if (tileSize === 0) return Math.max(h, w) > 1.5 * imgsz;
  return Math.max(h, w) > tileSize * 1.2;
}

/** 两个区间的重叠长度占较短者的比例。 */
function overlapRatio(a0, a1, b0, b1) {
  return (Math.min(a1, b1) - Math.max(a0, b0)) / Math.max(Math.min(a1 - a0, b1 - b0), 1e-6);
}

/** 两个框是否是被同一条切片边界截断的同一颗果实的两半。 */
function isSplitPair(a, ta, ca, b, tb, cb, size, overlap) {
  const [ax0, ay0, ax1, ay1] = ta;
  const [bx0, by0, bx1, by1] = tb;
  const minOverlap = size * overlap - 1;
  // 上下相邻：A 在上，B 在下 → 比较两个框的横向重叠
  if (ca[3] && cb[2] && ay0 < by0 && by0 < ay1 && ay1 - by0 >= minOverlap) {
    return overlapRatio(a.box[0], a.box[2], b.box[0], b.box[2]) >= 0.6;
  }
  if (ca[2] && cb[3] && by0 < ay0 && ay0 < by1 && by1 - ay0 >= minOverlap) {
    return overlapRatio(a.box[0], a.box[2], b.box[0], b.box[2]) >= 0.6;
  }
  // 左右相邻：A 在左，B 在右 → 比较两个框的纵向重叠
  if (ca[1] && cb[0] && ax0 < bx0 && bx0 < ax1 && ax1 - bx0 >= minOverlap) {
    return overlapRatio(a.box[1], a.box[3], b.box[1], b.box[3]) >= 0.6;
  }
  if (ca[0] && cb[1] && bx0 < ax0 && ax0 < bx1 && bx1 - ax0 >= minOverlap) {
    return overlapRatio(a.box[1], a.box[3], b.box[1], b.box[3]) >= 0.6;
  }
  return false;
}

/** 与 torchvision.ops.nms 相同的贪心 NMS（float32，类别无关），返回保留下标，按得分从高到低。 */
export function classAgnosticNms(boxes, scores, iouThreshold) {
  const n = scores.length;
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((i, j) => scores[j] - scores[i] || i - j);
  const x1 = new Float64Array(n);
  const y1 = new Float64Array(n);
  const x2 = new Float64Array(n);
  const y2 = new Float64Array(n);
  const area = new Float64Array(n);
  const f = Math.fround;
  for (let i = 0; i < n; i++) {
    x1[i] = boxes[i][0];
    y1[i] = boxes[i][1];
    x2[i] = boxes[i][2];
    y2[i] = boxes[i][3];
    area[i] = f(f(x2[i] - x1[i]) * f(y2[i] - y1[i]));
  }
  const thr = f(iouThreshold);
  const keep = [];
  const dropped = new Uint8Array(n);
  for (let oi = 0; oi < n; oi++) {
    const i = order[oi];
    if (dropped[i]) continue;
    keep.push(i);
    for (let oj = oi + 1; oj < n; oj++) {
      const j = order[oj];
      if (dropped[j]) continue;
      const w = Math.max(f(Math.min(x2[i], x2[j]) - Math.max(x1[i], x1[j])), 0);
      const h = Math.max(f(Math.min(y2[i], y2[j]) - Math.max(y1[i], y1[j])), 0);
      const inter = f(w * h);
      if (f(inter / f(f(area[i] + area[j]) - inter)) > thr) dropped[j] = 1;
    }
  }
  return keep;
}

/** merge_tile_detections：把各切片的检测结果（切片内坐标）合并成整图坐标。
 *  1. 中心落在切片内侧重叠带里的框交给相邻切片负责（图像边界处除外）；
 *  2. 被切片边界截成两半的同一颗果实拼回一个框；
 *  3. 剩余的重复框用类别无关的 NMS 合并。 */
export function mergeTileDetections(perTile, coords, w, h, size, overlap, iou) {
  const margin = Math.trunc((size * overlap) / 2);
  const tol = Math.max(4.0, 0.02 * size); // 框边距切片边缘多少像素以内算“被截断”
  const kept = [];
  coords.forEach((tile, t) => {
    const [x0, y0, x1, y1] = tile;
    const tw = x1 - x0;
    const th = y1 - y0;
    for (const d of perTile[t]) {
      const cx = (d.box[0] + d.box[2]) / 2;
      const cy = (d.box[1] + d.box[3]) / 2;
      if (
        margin > 0 &&
        ((x0 > 0 && cx < margin) || (x1 < w && cx > tw - margin) || (y0 > 0 && cy < margin) || (y1 < h && cy > th - margin))
      ) {
        continue;
      }
      const box = [d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0];
      const cut = [
        x0 > 0 && box[0] - x0 <= tol,
        x1 < w && x1 - box[2] <= tol,
        y0 > 0 && box[1] - y0 <= tol,
        y1 < h && y1 - box[3] <= tol,
      ];
      kept.push({ det: { box, cls: d.cls, conf: d.conf, pRipe: d.probs[0] }, tile, cut });
    }
  });

  const merged = [];
  const used = new Uint8Array(kept.length);
  for (let i = 0; i < kept.length; i++) {
    if (used[i]) continue;
    const a = kept[i].det;
    const box = [...a.box];
    let cls = a.cls;
    let conf = a.conf;
    let pRipe = a.pRipe;
    for (let j = i + 1; j < kept.length; j++) {
      if (used[j]) continue;
      const b = kept[j].det;
      if (isSplitPair(a, kept[i].tile, kept[i].cut, b, kept[j].tile, kept[j].cut, size, overlap)) {
        box[0] = Math.min(box[0], b.box[0]);
        box[1] = Math.min(box[1], b.box[1]);
        box[2] = Math.max(box[2], b.box[2]);
        box[3] = Math.max(box[3], b.box[3]);
        if (b.conf > conf) {
          // 类别与概率取置信度更高的那一半
          cls = b.cls;
          conf = b.conf;
          pRipe = b.pRipe;
        }
        used[j] = 1;
      }
    }
    merged.push({ box, cls, conf, pRipe });
  }
  if (merged.length === 0) return [];
  const keep = classAgnosticNms(
    merged.map((d) => d.box),
    merged.map((d) => d.conf),
    iou
  );
  return keep.map((i) => merged[i]);
}
