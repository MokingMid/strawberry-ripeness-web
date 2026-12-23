// 比较网页端的分析结果与桌面版的参考答案（Node 测试和浏览器测试共用）。
// 规则与 B2 的集成测试相同：先把每个框按位置配对（IoU 最大且 ≥ 0.9），再比状态、阶段、检测类别和数值。

export const matureCount = (r) => r.fruits.reduce((n, f) => n + (f.state === 'ripe' ? 1 : 0), 0);

function iou(a, b) {
  const inter =
    Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export function compare(got, want) {
  const problems = [];
  if (got.fruits.length !== want.fruits.length) problems.push(`颗数不同：网页 ${got.fruits.length}，桌面版 ${want.fruits.length}`);
  if (matureCount(got) !== want.mature) problems.push(`成熟数不同：网页 ${matureCount(got)}，桌面版 ${want.mature}`);
  const used = new Set();
  let minIou = 1;
  let maxCenter = 0;
  let maxScore = 0;
  let maxConf = 0;
  for (const f of got.fruits) {
    let best = -1;
    let bestIou = 0;
    want.fruits.forEach((g, j) => {
      if (used.has(j)) return;
      const v = iou(f.boxGlobal, g.box_global);
      if (v > bestIou) {
        bestIou = v;
        best = j;
      }
    });
    if (best < 0 || bestIou < 0.9) {
      problems.push(`框配不上：网页 [${f.boxGlobal.map((v) => v.toFixed(1)).join(', ')}]`);
      continue;
    }
    used.add(best);
    const g = want.fruits[best];
    minIou = Math.min(minIou, bestIou);
    maxCenter = Math.max(
      maxCenter,
      Math.hypot(
        (f.boxGlobal[0] + f.boxGlobal[2] - g.box_global[0] - g.box_global[2]) / 2,
        (f.boxGlobal[1] + f.boxGlobal[3] - g.box_global[1] - g.box_global[3]) / 2
      )
    );
    maxScore = Math.max(maxScore, Math.abs(f.score - g.score));
    maxConf = Math.max(maxConf, Math.abs(f.detScore - g.det_score));
    if (!Number.isFinite(f.score) || !Number.isFinite(f.pRipe)) problems.push(`得分不是有效数字：网页 score ${f.score}，p_ripe ${f.pRipe}`);
    if (f.state !== g.state) problems.push(`状态不同（IoU ${bestIou.toFixed(3)}）：网页 ${f.state} ${f.score.toFixed(1)}，桌面版 ${g.state} ${g.score.toFixed(1)}`);
    if (f.stage !== g.stage) problems.push(`阶段不同：网页 ${f.stage}，桌面版 ${g.stage}`);
    if (f.detClass !== g.det_class) problems.push(`检测类别不同：网页 ${f.detClass}，桌面版 ${g.det_class}`);
    // 成片红占比来自同一些像素上的整数之比。框坐标四舍五入到整数像素时，两边可能差 1 个像素（框边正好落在 .5 附近时），
    // 椭圆取样区域随之改变，占比和成熟得分会有很小的差别；差得多才算问题
    if (Math.abs(f.redRatio - g.red_ratio) > 0.01) problems.push(`成片红占比不同：网页 ${f.redRatio}，桌面版 ${g.red_ratio}`);
    if (maxScore > 0.5) problems.push(`成熟得分差 ${maxScore.toFixed(3)}：网页 ${f.score}，桌面版 ${g.score}`);
  }
  if (got.tileCount !== want.tile_count) problems.push(`切片数不同：网页 ${got.tileCount}，桌面版 ${want.tile_count}`);
  const skip = '无观察区配置（整图推理）';
  if (got.notes.filter((n) => n !== skip).join() !== want.notes.filter((n) => n !== skip).join()) {
    problems.push(`提示不同：网页 ${got.notes}，桌面版 ${want.notes}`);
  }
  const stats = got.fruits.length
    ? `最小 IoU ${minIou.toFixed(4)}，中心偏差最大 ${maxCenter.toFixed(3)} 像素，得分最大差 ${maxScore.toFixed(3)}，置信度最大差 ${maxConf.toExponential(1)}`
    : '没有检出果';
  return { ok: problems.length === 0, text: problems.length ? problems.join('；') : `${got.fruits.length} 颗果、${matureCount(got)} 颗成熟，与桌面版一致；${stats}` };
}
