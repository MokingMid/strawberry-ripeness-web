// OpenCV 几个函数在 8 位图上的等价实现：resize（INTER_LINEAR）、BGR→HSV、BGR→GRAY、Laplacian。
//
// 桌面版用 OpenCV 做这几步，OpenCV 内部是定点整数运算，和教科书上的浮点公式有细微差别
// （例如 HSV 的色相是查表算的，缩放系数是 11 位定点数）。这里按 OpenCV 5.x 源码里的整数算法写，
// 逐像素结果与 OpenCV 相同（tools/ 下的测试用 OpenCV 的输出逐字节比对过）。
//
// 这里的图像一律是 RGB、每像素 3 字节、按行存放的 Uint8Array（浏览器解码出来的就是这个顺序）。

const f32 = Math.fround;

/** cvRound：四舍六入五成双。 */
function rintEven(v) {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 ? r - (r % 2) : r;
}

/** 等价于 cv2.resize(src, (dw, dh))，8 位 3 通道，默认的 INTER_LINEAR。返回新的 Uint8Array。 */
export function resize(src, sw, sh, dw, dh) {
  // 缩小正好 2 倍时 OpenCV 改走整数倍的面积平均
  const scaleX = sw / dw;
  const scaleY = sh / dh;
  const eps = 2.220446049250313e-16;
  if (Math.abs(scaleX - 2) < eps && Math.abs(scaleY - 2) < eps) return area2x2(src, sw, sh, dw, dh);
  return linear(src, sw, sh, dw, dh);
}

function linear(src, sw, sh, dw, dh) {
  // 一个方向上的系数（OpenCV resize.cpp：float32 运算，系数取整成 11 位定点数）。
  // 横向在左右边缘把系数钉成 1；纵向不做这一步，越界的行用边缘行代替（两者结果只差一点舍入，都照搬）。
  function coeffs(size, dsize, clampEdges) {
    const ofs = new Int32Array(dsize);
    const c0 = new Int32Array(dsize);
    const c1 = new Int32Array(dsize);
    const scale = 1 / (dsize / size);
    for (let d = 0; d < dsize; d++) {
      let f = f32((d + 0.5) * scale - 0.5);
      let s = Math.floor(f);
      f = f32(f - s);
      if (clampEdges) {
        if (s < 0) {
          f = 0;
          s = 0;
        }
        if (s >= size - 1) {
          f = 0;
          s = size - 1;
        }
      }
      ofs[d] = s;
      c0[d] = rintEven(f32(f32(1 - f) * 2048));
      c1[d] = rintEven(f32(f * 2048));
    }
    return { ofs, c0, c1 };
  }
  const x = coeffs(sw, dw, true);
  const y = coeffs(sh, dh, false);

  // 水平方向：每行 D[d] = S[s]·a0 + S[s+1]·a1
  function hrow(row, buf) {
    const base = row * sw * 3;
    for (let d = 0; d < dw; d++) {
      const s = base + x.ofs[d] * 3;
      const s2 = base + Math.min(x.ofs[d] + 1, sw - 1) * 3;
      const a0 = x.c0[d];
      const a1 = x.c1[d];
      const i = d * 3;
      buf[i] = src[s] * a0 + src[s2] * a1;
      buf[i + 1] = src[s + 1] * a0 + src[s2 + 1] * a1;
      buf[i + 2] = src[s + 2] * a0 + src[s2 + 2] * a1;
    }
  }

  const out = new Uint8Array(dw * dh * 3);
  const row0 = new Int32Array(dw * 3);
  const row1 = new Int32Array(dw * 3);
  const n = dw * 3;
  for (let d = 0; d < dh; d++) {
    // 竖直方向：取第 sy、sy+1 行，超出图像的用边缘行代替
    const sy = y.ofs[d];
    hrow(Math.min(Math.max(sy, 0), sh - 1), row0);
    hrow(Math.min(Math.max(sy + 1, 0), sh - 1), row1);
    const b0 = y.c0[d];
    const b1 = y.c1[d];
    let o = d * n;
    for (let i = 0; i < n; i++) {
      out[o++] = (((b0 * (row0[i] >> 4)) >> 16) + ((b1 * (row1[i] >> 4)) >> 16) + 2) >> 2;
    }
  }
  return out;
}

function area2x2(src, sw, sh, dw, dh) {
  const out = new Uint8Array(dw * dh * 3);
  const stride = sw * 3;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const i = (y * 2 * sw + x * 2) * 3;
      const j = i + stride;
      const o = (y * dw + x) * 3;
      out[o] = (src[i] + src[i + 3] + src[j] + src[j + 3] + 2) >> 2;
      out[o + 1] = (src[i + 1] + src[i + 4] + src[j + 1] + src[j + 4] + 2) >> 2;
      out[o + 2] = (src[i + 2] + src[i + 5] + src[j + 2] + src[j + 5] + 2) >> 2;
    }
  }
  return out;
}

// ---- HSV（color_hsv.simd.hpp 里的 RGB2HSV_b）----
const HSV_SHIFT = 12;
const SDIV = new Int32Array(256);
const HDIV = new Int32Array(256);
for (let i = 1; i < 256; i++) {
  SDIV[i] = rintEven((255 << HSV_SHIFT) / i);
  HDIV[i] = rintEven((180 << HSV_SHIFT) / (6 * i));
}

/** 一个像素的 OpenCV HSV 值：H 0–180、S 0–255、V 0–255。 */
export function hsv(r, g, b) {
  const v = Math.max(r, g, b);
  const diff = v - Math.min(r, g, b);
  const s = (diff * SDIV[v] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT;
  let h = v === r ? g - b : v === g ? b - r + 2 * diff : r - g + 4 * diff;
  h = (h * HDIV[diff] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT; // 负数右移向下取整，与 C++ 相同
  if (h < 0) h += 180;
  return [h, s, v];
}

/** 一个像素的灰度（BGR2GRAY 的定点系数，shift 15）。 */
export function gray(r, g, b) {
  return (b * 3735 + g * 19235 + r * 9798 + (1 << 14)) >> 15;
}

/** 单通道 8 位图的灰度均值（整数求和是精确的）。 */
export function mean8(img) {
  let sum = 0;
  for (let i = 0; i < img.length; i++) sum += img[i];
  return sum / img.length;
}

/** cv2.Laplacian(gray, CV_64F) 的方差（3×3 的 [0,1,0; 1,-4,1; 0,1,0]，边缘 BORDER_REFLECT_101）。 */
export function laplacianVar(g, w, h) {
  // 边界反射（BORDER_REFLECT_101）：坐标为 -1 时取 1，为 size 时取 size-2；宽或高为 1 时 OpenCV 直接取 0
  const rx = (x) => (w === 1 ? 0 : x < 0 ? -x : x >= w ? 2 * (w - 1) - x : x);
  const ry = (y) => (h === 1 ? 0 : y < 0 ? -y : y >= h ? 2 * (h - 1) - y : y);
  const lap = new Float64Array(w * h);
  let sum = 0;
  for (let y = 0; y < h; y++) {
    const up = ry(y - 1) * w;
    const mid = y * w;
    const down = ry(y + 1) * w;
    for (let x = 0; x < w; x++) {
      const v = g[up + rx(x)] + g[down + rx(x)] + g[mid + rx(x - 1)] + g[mid + rx(x + 1)] - 4 * g[mid + x];
      lap[mid + x] = v;
      sum += v;
    }
  }
  const mean = sum / (w * h);
  let acc = 0;
  for (let i = 0; i < lap.length; i++) acc += (lap[i] - mean) * (lap[i] - mean);
  return acc / lap.length;
}
