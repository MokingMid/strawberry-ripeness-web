// 采摘建议：把一张照片的逐果结果换成给种植者看的一句话。
// 与桌面版的 b2/advice.py 相同（交互页面和结果网页共用那一段）：
//  1. 成熟果占总果的比例不低于 ratioMin（默认 0%，即有一颗成熟果就建议采摘，与系统的提示规则相同）；
//  2. 成熟果的平均成熟得分不低于 ripenessMin（默认 60，是“成熟”阶段的起点，所以默认不额外收紧）。
// 一颗果都没检出的照片不给建议，因为零检出不等于没有成熟果。
// 这里只决定页面上的说法：不改逐果的阶段和状态，也不改任何阈值。

import { fixed, general, percent0 } from './format.js';

export const DEFAULT_RATIO_MIN = 0.0;
export const DEFAULT_RIPENESS_MIN = 60.0;
export const REVIEW = '请人工复查后再采摘。';
export const PICK = 'pick';
export const WAIT = 'wait';
export const NONE = 'none';
export const STAGE_CN = { unripe: '未熟', turning: '转色', ripe: '成熟', full: '全熟' }; // 与交付代码的 STAGE_CN 相同

/** 成熟果占总果的比例；没有检出果时为 0。 */
export function ripeRatio(total, mature) {
  return total > 0 ? mature / total : 0.0;
}

/** 成熟果的平均成熟得分；没有成熟果时为 null。 */
export function ripeMean(ripeScores) {
  return ripeScores.length ? ripeScores.reduce((a, b) => a + b, 0) / ripeScores.length : null;
}

/** 返回 { kind, title, detail }。kind：pick 建议采摘 / wait 暂不建议采摘 / none 未检出果实。 */
export function pickAdvice({ total, mature, ripeScores = [], ratioMin = DEFAULT_RATIO_MIN, ripenessMin = DEFAULT_RIPENESS_MIN }) {
  if (total <= 0) {
    return { kind: NONE, title: '未检出果实', detail: '这张照片没有检出果实，不能据此判断没有成熟果。离植株近一些、对准果实再拍一张。' };
  }
  if (mature <= 0) {
    return { kind: WAIT, title: '暂不建议采摘：没有发现疑似成熟果', detail: `检出 ${total} 颗果，都还没到成熟阶段。` };
  }
  const ratio = mature / total;
  const share = `成熟果占 ${percent0(ratio)}（${mature}/${total} 颗）`;
  if (ratio < ratioMin) {
    return { kind: WAIT, title: `暂不建议采摘：${share}，不到 ${percent0(ratioMin)}`, detail: '可以等更多果成熟后再采摘。' };
  }
  const mean = ripeMean(ripeScores);
  if (mean !== null && mean < ripenessMin) {
    return {
      kind: WAIT,
      title: `暂不建议采摘：${share}，但成熟果的平均成熟得分 ${fixed(mean, 0)} 不到 ${general(ripenessMin)}`,
      detail: '可以等成熟果再熟一些再采摘。',
    };
  }
  return { kind: PICK, title: `建议采摘：${share}`, detail: REVIEW };
}

/** 把当前的两条标准写成一句话。 */
export function describeRule(ratioMin, ripenessMin) {
  const a = `成熟果占总果的比例不低于 ${percent0(ratioMin)}` + (ratioMin <= 0 ? '（默认：有一颗成熟果就算）' : '');
  const b =
    `成熟果的平均成熟得分不低于 ${general(ripenessMin)}` +
    (ripenessMin === DEFAULT_RIPENESS_MIN ? '（默认：模型判定成熟的起点，不额外收紧）' : '');
  return `现在的标准：${a}，并且${b}。`;
}
