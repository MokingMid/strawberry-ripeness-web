// 一张照片的完整分析流程，对应 B2 推理系统的 b2/inference.py（ImageAnalyser）：
//   观察区裁剪 → 切片检测 → B 原生合并（merge_tile_detections）→ 全局截断 → 过滤最小框 → 颜色融合。
// 权重、阈值、观察区全部来自 models.json 里的那一项（由 B2 系统的注册表生成），这里没有可以改参数的地方。
//
// 这个文件不碰浏览器接口：输入是 RGB 像素，输出是逐果结果。推理会话（onnxruntime）从外面传进来，
// 所以同一份代码也能在 Node 里跑测试。

import { makeInput, nonMaxSuppression, scaleBoxes } from './yolo.js';
import { mergeTileDetections, tileCoords, useTiles } from './detector.js';
import { assessFruit, imageConditions, sceneBrightness } from './ripeness.js';

export const NATIVE_V1 = 'native_V1';
export const STRIDE = 32; // YOLO11 检测头的最大步长，补边要补到它的整数倍
export const WHOLE_IMAGE_NOTE = '无观察区配置（整图推理）';

/** 这张图无法给出结果。``code`` 与桌面版写进 error_flag 的代码相同。 */
export class ImageError extends Error {
  constructor(code) {
    super(code);
    this.code = code;
  }
}

/** 从按行存放的 RGB 图里复制出一块。 */
function cropCopy(data, srcWidth, x1, y1, x2, y2) {
  const w = x2 - x1;
  const out = new Uint8Array(w * (y2 - y1) * 3);
  let o = 0;
  for (let y = y1; y < y2; y++) {
    const from = (y * srcWidth + x1) * 3;
    out.set(data.subarray(from, from + w * 3), o);
    o += w * 3;
  }
  return out;
}

export class Analyser {
  /** ``spec`` 是 models.json 里的一项；``session`` 是用它的 ONNX 文件建立的推理会话。 */
  constructor(spec, ort, session) {
    this.spec = spec;
    this.ort = ort;
    this.session = session;
    this.numClasses = spec.classes.length;
    this.inputName = session.inputNames?.[0] ?? 'images';
    this.outputName = session.outputNames?.[0] ?? Object.keys(session.outputMetadata ?? {})[0] ?? 'output0';
  }

  /** 一批切片各推理一次，返回每片的检测（片内坐标，按得分从高到低）。
   *  桌面版对 B 内部自动切片是 8 片一批送进 ultralytics，补边方式和 NMS 的精度按整批决定，这里照做。 */
  async predict(tiles) {
    const m = this.spec;
    const sameShapes = tiles.every((t) => t.width === tiles[0].width && t.height === tiles[0].height);
    const auto = sameShapes; // ultralytics 预测时 rect=True：同一批形状一致就只补到最小矩形
    const float64Nms = tiles.length > 1;
    const out = [];
    for (const tile of tiles) {
      const input = makeInput(tile.data, tile.width, tile.height, m.imgsz, auto, STRIDE);
      const feeds = {};
      feeds[this.inputName] = new this.ort.Tensor('float32', input.data, [1, 3, input.height, input.width]);
      const results = await this.session.run(feeds);
      const raw = results[this.outputName];
      const dets = nonMaxSuppression(raw.data, raw.dims[2], this.numClasses, m.conf, m.nms_iou, m.per_tile_cap, float64Nms);
      // pRipe 是模型给出的 P(ripe)，成熟度得分要用（与原 B 的 Detection.p_ripe 相同）
      out.push(
        dets.map((d) => ({
          box: scaleBoxes(d.box, input.height, input.width, tile.height, tile.width),
          conf: d.conf,
          cls: d.cls,
          probs: d.probs,
          pRipe: d.probs[0],
        }))
      );
    }
    return out;
  }

  /** 分析一张照片（RGB 像素）。``cameraId`` 没有登记观察区时整张分析。返回逐果结果和运行信息。
   *  ``onProgress(已完成的切片数, 切片总数)`` 可以返回 Promise，推理每跑完一片都会先等它（页面用它刷新进度）。 */
  async analyse(image, cameraId, onProgress = () => {}) {
    const m = this.spec;
    const w = image.width;
    const h = image.height;
    const notes = [];
    let area = m.observation_area[cameraId];
    let crop = image;
    let off = [0, 0];
    if (!area) {
      notes.push(WHOLE_IMAGE_NOTE);
    } else {
      const [x1, y1, x2, y2] = area;
      if (x1 < 0 || y1 < 0 || x2 > w || y2 > h) throw new ImageError('observation_area_out_of_bounds');
      if (x2 <= x1 || y2 <= y1) throw new ImageError('empty_observation_area');
      crop = { data: cropCopy(image.data, w, x1, y1, x2, y2), width: x2 - x1, height: y2 - y1 };
      off = [x1, y1];
    }
    if (Math.min(crop.width, crop.height) < 3) throw new ImageError('empty_image');

    // ---- 切片、逐片推理、合并 ----
    const ch = crop.height;
    const cw = crop.width;
    let size;
    let tiled;
    if (m.merge === NATIVE_V1) {
      size = m.tiling_size; // 显式切片：图再小也走一遍合并流程（只有一片时等于不裁）
      tiled = true;
    } else {
      size = m.imgsz;
      tiled = useTiles(m.imgsz, m.tile_size, ch, cw);
    }
    let merged;
    let tileCount;
    let tileCapHit;
    if (!tiled) {
      merged = (await this.predict([crop]))[0];
      tileCount = 1;
      tileCapHit = merged.length >= m.per_tile_cap;
      await onProgress(1, 1);
    } else {
      const coords = tileCoords(ch, cw, size, m.tile_overlap);
      const tiles = coords.map((c) => ({ data: cropCopy(crop.data, cw, c[0], c[1], c[2], c[3]), width: c[2] - c[0], height: c[3] - c[1] }));
      const perTile = [];
      for (let i = 0; i < tiles.length; i += m.tile_batch) {
        perTile.push(...(await this.predict(tiles.slice(i, i + m.tile_batch))));
        await onProgress(Math.min(i + m.tile_batch, tiles.length), tiles.length);
      }
      merged = mergeTileDetections(perTile, coords, cw, ch, size, m.tile_overlap, m.merge_iou);
      tileCount = coords.length;
      tileCapHit = perTile.some((t) => t.length >= m.per_tile_cap);
    }
    if (merged.some((d) => d.box.some((v) => !Number.isFinite(v)))) throw new ImageError('non_finite_detector_output');

    // ---- 全局截断（合并输出按得分从高到低）、过滤最小框、颜色融合 ----
    const globalCapHit = merged.length > m.global_cap;
    const predictions = merged.slice(0, m.global_cap);
    const kept = predictions.filter((p) => Math.min(p.box[2] - p.box[0], p.box[3] - p.box[1]) >= m.min_box);
    const scene = sceneBrightness(crop.data, cw, ch);
    const cfg = { color: m.color, score: m.score, decision: m.decision };
    const fruits = kept.map((p, i) => {
      const a = assessFruit(i, p, crop, cfg, scene);
      return {
        index: i,
        box: a.box,
        boxGlobal: a.box.map((v, k) => p.box[k] + off[k % 2]),
        detScore: p.conf,
        detClass: p.cls,
        pRipe: p.pRipe,
        state: a.pick ? 'ripe' : 'unripe',
        stage: a.stage,
        score: a.score,
        colorScore: a.colorScore,
        overripeFlag: a.overripeFlag,
        redRatio: a.redRatio,
        deepRedRatio: a.deepRedRatio,
      };
    });

    if (tileCapHit) notes.push('触达单片框数上限');
    if (globalCapHit) notes.push('触达全图框数上限');
    notes.push(...imageConditions(crop));
    return {
      fruits,
      area: area ?? null,
      detectionBoxes: predictions.length,
      tileCount,
      tileCapHit,
      globalCapHit,
      notes,
      sceneBrightness: scene,
    };
  }
}

/** 成熟果数（阶段为成熟或全熟的果）。 */
export function matureCount(result) {
  return result.fruits.reduce((n, f) => n + (f.state === 'ripe' ? 1 : 0), 0);
}
