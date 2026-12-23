# 草莓成熟度照片分析（网页版）

打开 <https://mokingmid.github.io/strawberry-ripeness-web/>，上传照片，页面在浏览器里数出成熟的果实并给出是否建议采摘。
照片在浏览器里分析，不上传；不用安装任何东西，也不用下载模型文件来操作。

这是 B2 推理系统交互页面（`B2_推理系统/app_b2.py`，Streamlit 写的桌面页面）的网页版：页面上的内容和说法相同，
三套模型配置（权重插值·研究候选、原B、B_init·评价参考基线）的权重和参数相同，只是把推理搬到了浏览器里。

## 怎么用

1. 用 Chrome 或 Edge 打开上面的链接（第一次打开要下载模型和运行库，约 50–70 MB，之后浏览器会缓存）。
2. 把照片拖进去，或点击选择文件，可以一次选多张。
3. 文件名是数据集原图名字的（如 `2024_0419_075516_1748.JPG`）套用该机位的观察区；手机照片等其它名字整张分析；
   2023 年的外部测试图不在这里分析。
4. 左侧“模型配置”可以换一套模型，换了两套参数不会混在一起：切换后之前分析的照片会清空。

速度（一台带 RTX 4060 显卡的笔记本上测的）：有显卡加速（WebGPU）时一张固定机位照片约 1–3 秒
（权重插值 2.2 秒，原B 2.8 秒，B_init 1.1 秒）；没有时自动改用 CPU，同样的照片要 15–45 秒。
演示建议用装了 Chrome 或 Edge 的笔记本电脑。

## 仓库里有什么

| 路径 | 内容 |
| --- | --- |
| `index.html`、`assets/app.js`、`assets/app.css` | 页面和交互（对应 `app_b2.py`） |
| `assets/engine/` | 推理引擎：切片、YOLO 前后处理、合成检测结果、颜色特征、成熟得分、采摘建议（对应 `b2/` 各模块） |
| `assets/cameras.json` | 数据集原图文件名 → 机位（只放文件名，不放照片） |
| `models/` | 三套模型的 ONNX 文件和 `models.json`（参数、指纹、导出和核对记录） |
| `vendor/` | onnxruntime-web 1.31.1 的运行库（MIT），说明见 `vendor/README.md` |
| `tools/` | 生成和核对的脚本（见下） |

## 公开的内容

这个仓库是公开的：页面代码、三套模型的权重（ONNX 格式，各约 38 MB）、推理参数和颜色阈值任何人都能下载。
数据集的照片不在仓库里，`samples/` 文件夹（示例照片）默认没有放。想放的话见下面“添加示例照片”。

## 模型文件是怎么来的

`tools/build_models.py` 把 B1 交付的同一份权重导出成 ONNX（fp32，opset 17，输入尺寸动态，因为桌面版按最小矩形补边），
参数取自 B2 推理系统的注册表 `configs/models.json` 和它引用的 B1 配置文件。导出后与 PyTorch 的结果逐片比较
（框坐标最大差 0.004 像素，得分最大差 2.2e-6），记录写在 `models/models.json` 的 `check` 和 `source` 里。

## 核对过什么（2026-12-23）

都在 `tools/` 里，可以重跑：

| 核对项 | 方法 | 结果 |
| --- | --- | --- |
| OpenCV 函数的 JS 实现 | `node tools/validate_node.mjs cv`（与 OpenCV 逐字节比较） | 42 个样本全部一致 |
| 预处理、NMS、坐标换算 | `node tools/validate_node.mjs nms`（与 ultralytics 在显卡上的结果比较） | 54 个样本全部一致 |
| 采摘建议的文字 | `node tools/validate_node.mjs advice`（与 `b2/advice.py` 逐字比较） | 2912 个样本、126 条标准说明全部相同 |
| 整条流程（Node，纯 CPU） | `node tools/validate_node.mjs engine`（4 张不同尺寸的测试照片 × 3 套模型，与桌面版逐果比较） | 12 项全部一致 |
| 真实浏览器（Chrome 内核，WebGPU） | `tools/validate.html`，同一批 96 项 | 95 项相同；1 项框边离半像素约 0.006 像素，整数裁切差 1 像素，红果比例 0.871 对 0.863，得分差 0.16，阶段相同 |

没有显卡加速的 CPU 路径也在浏览器里跑过（`runValidation({ backend: 'wasm' })`），三套模型都与桌面版一致。

## 重新生成和核对

在 `github_web/` 下运行（需要桌面版的 B2 推理系统在上一级目录，Python 环境能导入 ultralytics、onnxruntime、cv2）：

```
python -B tools/build_models.py        # 导出 ONNX，写 models/models.json
python -B tools/make_reference.py      # 桌面版的参考答案（需要显卡）
python -B tools/make_cv_cases.py       # OpenCV 函数的样本
python -B tools/make_nms_cases.py      # NMS 的样本（需要显卡）
python -B tools/make_advice_cases.py   # 采摘建议的样本
node tools/validate_node.mjs           # 全部核对
```

样本和参考答案写在 `tools/_work/`（不入库）。

## 更新网页

改完以后提交到 `main` 分支，GitHub Pages 会在一两分钟内更新（仓库 Settings → Pages → Source 设为 `main` 的根目录）。
浏览器可能缓存旧的脚本和模型，刷新时按 Ctrl+F5；模型文件变了要同时更新 `models/models.json` 里的指纹。

这台机器上 github.com 的 git 传输有时连不上（2026-12-23 发布时就是）。`git push` 失败时先重试；还不行就用 `tools/publish_api.py push`，
它通过 GitHub 接口上传（只传改动过的文件），得到的远端提交号与本地相同。登录信息由 Git Credential Manager 提供，脚本不保存也不显示令牌。

## 添加示例照片

1. 把照片放进 `samples/`（JPG），文件名用数据集原图的名字，或自己起名。
2. 新建 `samples/samples.json`，格式：`{"samples": [{"name": "照片文件名", "camera_id": "2024_RGB-1", "source_time": "2024-04-19 07:53:12"}]}`；
   手机照片 `camera_id` 填 `"未登记机位"`，`source_time` 可省略或填拍摄时间。左侧会出现“示例照片”按钮。
3. 提交。数据集照片的许可是 CC BY-NC-ND（署名、非商业、不改编），公开之前先确认允许再放，并在页面上注明出处。

## 许可

`vendor/` 里的运行库是 MIT 许可（Microsoft），见 `vendor/LICENSE`。其余代码和模型文件属于本项目组，未声明对外许可。
