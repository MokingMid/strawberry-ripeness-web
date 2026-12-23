// 网页推理要用的运行库 onnxruntime-web（MIT，Microsoft），放在 vendor/ 里随站点一起发布。
// 浏览器支持 WebGPU 时用 WebGPU 版（快，几秒钟出结果），否则用纯 wasm 版（慢一些，但哪里都能跑）。
// 两个版本都只需要再下载各自的一个 .wasm 文件。

let cached = null;

export function gpuAvailable() {
  return typeof navigator !== 'undefined' && !!navigator.gpu;
}

/** 载入 onnxruntime-web。只载入一次。 */
export async function loadOrt() {
  if (cached) return cached;
  const gpu = gpuAvailable();
  const vendor = new URL('../../vendor/', import.meta.url);
  const mod = await import(new URL(gpu ? 'ort.webgpu.bundle.min.mjs' : 'ort.wasm.bundle.min.mjs', vendor).href);
  const ort = mod.InferenceSession ? mod : mod.default;
  ort.env.wasm.wasmPaths = vendor.href;
  if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1; // 没有跨域隔离时浏览器不允许多线程
  ort.env.logLevel = 'error';
  cached = ort;
  return ort;
}

/** 用下载好的模型建立推理会话。``gpu`` 为假时只用 wasm（测试用）；默认看浏览器是否支持 WebGPU。 */
export async function createSession(ort, modelBytes, { gpu = gpuAvailable() } = {}) {
  const options = gpu
    ? { executionProviders: [{ name: 'webgpu', preferredOutputLocation: 'cpu' }, 'wasm'], enableMemPattern: false }
    : { executionProviders: ['wasm'] };
  return ort.InferenceSession.create(modelBytes, { ...options, graphOptimizationLevel: 'all', logSeverityLevel: 3 });
}

/** 下载模型文件，带进度（已下载字节数、总字节数）。 */
export async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`下载失败（HTTP ${res.status}）：${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress?.(buf.length, buf.length);
    return buf;
  }
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress?.(got, total);
  }
  const out = new Uint8Array(got);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  onProgress?.(got, got);
  return out;
}

/** 文件的 SHA-256（十六进制）。不是安全上下文（例如用 http:// 打开）时浏览器不提供这个接口，返回 null。 */
export async function sha256Hex(bytes) {
  if (!globalThis.crypto?.subtle) return null;
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
