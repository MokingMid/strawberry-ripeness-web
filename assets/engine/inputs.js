// 上传文件名的解析规则，与 B2 推理系统的 b2/inputs.py、app_b2.py 里的 describe_upload 相同。
// 文件名里带机位的取机位；数据集原图的名字按 cameras.json 查机位；其余（手机照片等）是“未登记机位”，整张照片分析。
// 2023 年的外部测试图也照常分析（B3《前端查看2023需求》，2026-12-23）：机位 2023_RGB-1/2/3 的观察区在 models.json 里
// 登记为全图 [0, 0, 4000, 3000]，与桌面版的 *_2023full 配置相同；这里不做年份上的拦截。

export const UNKNOWN_CAMERA = '未登记机位';

const IMAGE_ID_RE = /^(?<cam>\d{4}_RGB-\d+)_(?<year>\d{4})_(?<mo>\d{2})(?<day>\d{2})_(?<h>\d{2})(?<mi>\d{2})(?<s>\d{2})_(?<slot>\d+)$/;
const GSD_NAME_RE = /^(?<year>\d{4})_(?<mo>\d{2})(?<day>\d{2})_(?<h>\d{2})(?<mi>\d{2})(?<s>\d{2})_(?<slot>\d+)$/;
const PHONE_NAME_RE = /^IMG_(?<year>\d{4})(?<mo>\d{2})(?<day>\d{2})_(?<h>\d{2})(?<mi>\d{2})(?<s>\d{2})(?:_.*)?$/;

/** Python 的 Path(name).stem。 */
function stem(name) {
  const base = name.split(/[\\/]/).pop();
  const i = base.lastIndexOf('.');
  return i > 0 ? base.slice(0, i) : base;
}

function timeOf(g) {
  return `${g.year}-${g.mo}-${g.day} ${g.h}:${g.mi}:${g.s}`;
}

/** 返回 { cameraId, sourceTime }。``cameraIndex`` 是 cameras.json 里的 cameras 表（文件名小写 → 机位）。 */
export function describeUpload(name, cameraIndex) {
  const s = stem(name);
  const m = IMAGE_ID_RE.exec(s);
  if (m) return { cameraId: m.groups.cam, sourceTime: timeOf(m.groups) };
  let sourceTime = '';
  for (const rx of [GSD_NAME_RE, PHONE_NAME_RE]) {
    const g = rx.exec(s);
    if (g) {
      sourceTime = timeOf(g.groups);
      break;
    }
  }
  return { cameraId: cameraIndex[name.toLowerCase()] ?? UNKNOWN_CAMERA, sourceTime };
}
