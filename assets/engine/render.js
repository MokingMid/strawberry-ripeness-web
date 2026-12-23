// 浏览器里的图片解码和带框图绘制，对应桌面版的 cv2.imdecode 和 b2/render.py。
// 这两个文件用到浏览器的画布，只在页面里用；推理本身（engine.js）不依赖它们。

import { fixed, pyRound } from './format.js';

const MAX_PIXELS = 60_000_000; // 6000 万像素：再大的照片手机浏览器多半解码失败

/** 照片无法解码。 */
export class DecodeError extends Error {}

/** 把上传的文件解码成 RGB 像素。按 EXIF 方向摆正（与 cv2.imdecode 相同），不带 ICC 色彩转换（OpenCV 也不转）。 */
export async function decodeImage(blob) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  } catch {
    throw new DecodeError('unsupported');
  }
  const { width, height } = bitmap;
  if (width * height > MAX_PIXELS) {
    bitmap.close();
    throw new DecodeError('too_large');
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, p = 0; i < rgb.length; i += 3, p += 4) {
    rgb[i] = rgba[p];
    rgb[i + 1] = rgba[p + 1];
    rgb[i + 2] = rgba[p + 2];
  }
  canvas.width = 0;
  canvas.height = 0;
  return { data: rgb, width, height, bitmap };
}

// 阶段配色（RGB），与交付代码 strawberry/visualize.py 相同
const STAGE_COLORS = { unripe: [67, 160, 71], turning: [255, 179, 0], ripe: [229, 57, 53], full: [142, 36, 170] };
const FLAG_COLOR = [255, 0, 110]; // 疑似过熟描边
const TRIGGER_COLOR = [255, 255, 0]; // 触发框的外圈：黄
const AREA_COLOR = [0, 200, 255]; // 观察区边线：青
export const STAGE_CN = { unripe: '未熟', turning: '转色', ripe: '成熟', full: '全熟' };
const FONT = '"Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Source Han Sans SC", sans-serif';
const MAX_SIDE = 1600; // 先缩小再画框，保证标签可读

const rgbCss = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

/** 画一张带框图，返回画布。``fruits[i].boxGlobal`` 是原图坐标，``area`` 是观察区（原图坐标）或 null。
 *  view='roi' 只看观察区，'full' 看整张图。只影响显示，不参与任何判定。 */
export function renderView(bitmap, fruits, area, headerLines, view) {
  const useArea = view === 'roi' && area;
  const [ax1, ay1, ax2, ay2] = useArea ? area : [0, 0, bitmap.width, bitmap.height];
  const bw = ax2 - ax1;
  const bh = ay2 - ay1;
  const scale = Math.min(MAX_SIDE / Math.max(bh, bw), 1.0);
  const w = Math.max(Math.trunc(bw * scale), 1);
  const h = Math.max(Math.trunc(bh * scale), 1);
  const ox = ax1;
  const oy = ay1;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, ax1, ay1, bw, bh, 0, 0, w, h);

  const inside = fruits.filter((f) => ox <= f.boxGlobal[0] && oy <= f.boxGlobal[1] && f.boxGlobal[2] <= ox + bw && f.boxGlobal[3] <= oy + bh);
  const scaled = inside.map((f) => f.boxGlobal.map((v, k) => (v - (k % 2 ? oy : ox)) * scale));

  if (inside.length) {
    // 原 B 的画法：按阶段配色，标签是“#序号 阶段 得分”
    const s2 = Math.min(h, w) / 640.0;
    const lineW = Math.max(2, Math.trunc(pyRound(2.5 * s2)));
    const fontSize = Math.max(13, Math.trunc(pyRound(15 * s2)));
    const pad = Math.max(2, Math.trunc(pyRound(3 * s2)));
    ctx.font = `${fontSize}px ${FONT}`;
    ctx.textBaseline = 'alphabetic';
    inside.forEach((f, i) => {
      const [x1, y1, x2, y2] = scaled[i];
      const color = STAGE_COLORS[f.stage] ?? [200, 200, 200];
      if (f.overripeFlag) {
        ctx.strokeStyle = rgbCss(FLAG_COLOR); // 疑似过熟：外圈加描边
        ctx.lineWidth = lineW + 1;
        ctx.strokeRect(x1 - lineW, y1 - lineW, x2 - x1 + 2 * lineW, y2 - y1 + 2 * lineW);
      }
      ctx.strokeStyle = rgbCss(color);
      ctx.lineWidth = lineW;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const text = `#${f.index + 1} ${STAGE_CN[f.stage] ?? f.stage} ${fixed(f.score, 0)}${f.overripeFlag ? ' 过熟?' : ''}`;
      const m = ctx.measureText(text);
      const tw = m.width;
      const th = (m.actualBoundingBoxAscent || fontSize * 0.8) + (m.actualBoundingBoxDescent || 0);
      let ty = y1 - th - 2 * pad - lineW;
      if (ty < 0) ty = y1 + lineW; // 框顶到画面边缘时，标签放到框内
      const tx = Math.min(Math.max(x1, 0), Math.max(w - tw - 2 * pad, 0));
      ctx.fillStyle = rgbCss(color);
      ctx.fillRect(tx, ty, tw + 2 * pad, th + 2 * pad);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, tx + pad, ty + pad + (m.actualBoundingBoxAscent || fontSize * 0.8));
    });
    // 判定为疑似成熟的果，外圈再加一圈黄边
    const outer = Math.max(3, pyRound(4 * scale));
    ctx.strokeStyle = rgbCss(TRIGGER_COLOR);
    ctx.lineWidth = Math.max(2, Math.trunc(outer / 2));
    inside.forEach((f, i) => {
      if (f.state !== 'ripe') return;
      const [x1, y1, x2, y2] = scaled[i].map((v) => Math.trunc(pyRound(v)));
      ctx.strokeRect(x1 - outer, y1 - outer, x2 - x1 + 2 * outer, y2 - y1 + 2 * outer);
    });
  }
  if (view === 'full' && area) {
    ctx.strokeStyle = rgbCss(AREA_COLOR); // 整图上标出观察区
    ctx.lineWidth = Math.max(2, pyRound(2 * scale));
    ctx.strokeRect(...area.map((v) => pyRound(v * scale)), area[2] * scale - area[0] * scale, area[3] * scale - area[1] * scale);
  }

  // 左上角写说明文字
  if (headerLines.length) {
    const fontSize = Math.max(14, pyRound(w / 100));
    const pad = Math.max(4, pyRound(w / 400));
    ctx.font = `${fontSize}px ${FONT}`;
    const boxes = headerLines.map((t) => ctx.measureText(t));
    const heights = boxes.map((b) => (b.actualBoundingBoxAscent || fontSize * 0.8) + (b.actualBoundingBoxDescent || 0) + pad);
    const bandW = Math.min(Math.max(...boxes.map((b) => b.width), 0) + 2 * pad, w);
    ctx.fillStyle = 'rgba(30,30,30,0.78)';
    ctx.fillRect(0, 0, bandW, heights.reduce((a, b) => a + b, 0) + pad);
    ctx.fillStyle = '#ffffff';
    let y = pad;
    headerLines.forEach((text, i) => {
      y += boxes[i].actualBoundingBoxAscent || fontSize * 0.8;
      ctx.fillText(text, pad, y);
      y += (boxes[i].actualBoundingBoxDescent || 0) + pad;
    });
  }
  return canvas;
}

/** 把画布编码成 JPEG（质量 88，与桌面版 encode_jpg 相同）。 */
export function canvasToJpeg(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('图片编码失败'))), 'image/jpeg', 0.88);
  });
}
