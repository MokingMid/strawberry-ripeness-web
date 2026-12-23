// 与 Python 的 round() 和格式化写法保持一致的几个小函数。
// 桌面版页面（app_b2.py）里的数字是 Python 算出来、Python 格式化的；网页要显示同样的数字，
// 四舍五入的规则就得一样：Python 是“四舍六入五成双”，JS 的 Math.round 是“五入”。

/** Python 的 round(x)：四舍六入五成双。恰好一半时，两个相邻整数里取偶数。 */
export function pyRound(x) {
  if (Math.abs(x % 1) !== 0.5) return Math.round(x);
  const r = Math.round(x); // JS 的 Math.round 在恰好一半时向正向进位
  return r % 2 === 0 ? r : r - 1;
}

/** Python 的 f"{x:.{decimals}f}"。小数位不为 0 时恰好一半的情况在二进制里表示不出来，toFixed 就够。 */
export function fixed(x, decimals) {
  if (decimals === 0 && !Number.isInteger(x) && Number.isInteger(x * 2)) {
    const f = Math.floor(x);
    return String(f % 2 === 0 ? f : f + 1);
  }
  return x.toFixed(decimals);
}

/** Python 的 f"{x:.0%}"：先乘 100，保留 0 位小数（五成双），带百分号。 */
export function percent0(x) {
  const y = x * 100;
  let n;
  if (!Number.isInteger(y) && Number.isInteger(y * 2)) {
    const f = Math.floor(y);
    n = f % 2 === 0 ? f : f + 1;
  } else n = Math.round(y);
  return `${n}%`;
}

/** Python 的 f"{x:g}"，这里只用于 0–100 的滑块值（整数或有限小数）。 */
export function general(x) {
  return String(x);
}

/** 生成 CSV 的一格：与 Python csv 模块相同，含逗号、引号、换行时加引号，引号写两遍。 */
export function csvCell(value) {
  const s = String(value);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** 与桌面版相同的 UTF-8 带 BOM、CRLF 换行的 CSV（Python csv 模块的默认写法）。 */
export function csvBytes(rows, columns) {
  const lines = [columns.join(",")];
  for (const row of rows) lines.push(columns.map((c) => csvCell(row[c])).join(","));
  return new TextEncoder().encode("\ufeff" + lines.join("\r\n") + "\r\n");
}
