# 网页里跑模型用的运行库（onnxruntime-web）

这个文件夹里的 `.mjs` 和 `.wasm` 文件来自 npm 包 `onnxruntime-web@1.31.1`（https://www.npmjs.com/package/onnxruntime-web ，
源码仓库 https://github.com/microsoft/onnxruntime ，MIT 许可，许可见同目录的 `LICENSE`，第三方声明见 `ThirdPartyNotices.txt`）。
没有改动过内容，只是原样复制过来，页面就不必依赖别的网站提供的运行库。

| 文件 | 用途 |
| --- | --- |
| `ort.webgpu.bundle.min.mjs` | 有显卡加速（WebGPU）的浏览器用：`assets/engine/runtime.js` 里的 `loadOrt()` 优先载入它 |
| `ort-wasm-simd-threaded.asyncify.mjs` / `.wasm` | 上面那个运行库需要的 WebAssembly 部分 |
| `ort.wasm.bundle.min.mjs` | 没有 WebGPU 时的备用方案（纯 CPU） |
| `ort-wasm-simd-threaded.mjs` / `.wasm` | 备用方案需要的 WebAssembly 部分 |

升级运行库时这七个文件要一起换，换完重新做一遍 `tools/validate_node.mjs` 和浏览器里的核对。
