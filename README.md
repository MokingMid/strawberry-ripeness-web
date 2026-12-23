# 草莓成熟度照片分析（网页版）

打开 <https://mokingmid.github.io/strawberry-ripeness-web/>，上传照片，页面在浏览器里数出成熟的果实并给出是否建议采摘。
照片在浏览器里分析，不上传；不用安装任何东西，也不用下载模型文件来操作。

这是 B2 推理系统交互页面（`B2_推理系统/app_b2.py`，Streamlit 写的桌面页面）的网页版：页面上的内容和说法相同，
三套模型配置（权重插值·研究候选、原B、B_init·评价参考基线）的权重和参数相同，只是把推理搬到了浏览器里。
有一处不同：网页允许分析 2023 年的外部测试图（B3《前端查看2023需求》，2026-12-23），桌面版 `app_b2.py` 目前仍然拦截。

## 怎么用

1. 用 Chrome 或 Edge 打开上面的链接（第一次打开要下载模型和运行库，约 50–70 MB，之后浏览器会缓存）。
2. 把照片拖进去，或点击选择文件，可以一次选多张；左侧的“示例照片 1–5”是桌面版同样的 5 张，点一下就能看结果。
3. 文件名是数据集原图名字的（如 `2024_0419_075516_1748.JPG`）套用该机位的观察区；手机照片等其它名字整张分析；
   2023 年的外部测试图（机位 2023_RGB-1/2/3）按全图口径 `[0, 0, 4000, 3000]` 分析，不拦截，对应桌面版的 `*_2023full` 配置。
4. 左侧“模型配置”可以换一套模型，换了两套参数不会混在一起：切换后之前分析的照片会清空。

速度（一台带 RTX 4060 显卡的笔记本上测的）：有显卡加速（WebGPU）时一张固定机位照片约 1–3 秒
（权重插值 2.2 秒，原B 2.8 秒，B_init 1.1 秒）；2023 年的照片是整张图，分别约 3.1、4.1、1.5 秒。
没有时自动改用 CPU，同样的照片要 15–45 秒。
演示建议用装了 Chrome 或 Edge 的笔记本电脑。

## 仓库里有什么

| 路径 | 内容 |
| --- | --- |
| `index.html`、`assets/app.js`、`assets/app.css` | 页面和交互（对应 `app_b2.py`） |
| `assets/engine/` | 推理引擎：切片、YOLO 前后处理、合成检测结果、颜色特征、成熟得分、采摘建议（对应 `b2/` 各模块） |
| `assets/cameras.json` | 数据集原图文件名 → 机位（只放文件名，不放照片） |
| `samples/` | 示例照片 5 张（与桌面版相同）和清单 `samples.json`（机位、拍摄时间、指纹、出处） |
| `models/` | 三套模型的 ONNX 文件和 `models.json`（参数、指纹、导出和核对记录） |
| `vendor/` | onnxruntime-web 1.31.1 的运行库（MIT），说明见 `vendor/README.md` |
| `tools/` | 生成和核对的脚本（见下） |

## 公开的内容

这个仓库是公开的：页面代码、三套模型的权重（ONNX 格式，各约 38 MB）、推理参数和颜色阈值任何人都能下载。
数据集的照片只放了 5 张示例照片（`samples/`，与桌面版页面相同）：它们来自 TU Delft 的公开数据集
《Extension of "The Growing Strawberries Dataset"》（4TU.ResearchData，DOI 10.4121/73424098-2e29-4cc0-9fb2-86e379c8ced0.v1），
许可是 CC BY-NC-ND 4.0（署名、非商业、不改动后分发），这里原样使用、没有修改，页面左侧标着出处。其余数据集照片不在仓库里
（2023 年的外部测试图也没有放，只在核对时从本机数据集读取）。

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
| 真实浏览器（Chrome 内核，WebGPU） | `tools/validate.html`，同一批 96 项 | 首次 95 项相同，1 项框边离半像素约 0.006 像素，整数裁切差 1 像素，红果比例 0.871 对 0.863，得分差 0.16，阶段相同；开放 2023 之后重跑，96 项全部相同 |
| 2023 年照片的全图口径（真实浏览器） | `tools/validate.html`，8 张（3 个机位 × 3 个日期）× 3 套模型 = 24 项；权重插值和 B_init 对 B3 最终评分用的结果包，原B 对桌面版的运行结果 | 24 项全部相同（结果包里的得分只保留 1 位小数，所以得分差在 0.06 以内） |

没有显卡加速的 CPU 路径也在浏览器里跑过（`runValidation({ backend: 'wasm' })`），三套模型都与桌面版一致。

## 重新生成和核对

在 `github_web/` 下运行（需要桌面版的 B2 推理系统在上一级目录，Python 环境能导入 ultralytics、onnxruntime、cv2）：

```
python -B tools/build_models.py        # 导出 ONNX，写 models/models.json
python -B tools/make_reference.py      # 桌面版的参考答案（需要显卡）
python -B tools/make_cv_cases.py       # OpenCV 函数的样本
python -B tools/make_nms_cases.py      # NMS 的样本（需要显卡）
python -B tools/make_advice_cases.py   # 采摘建议的样本
python -B tools/make_2023_reference.py  # 2023 照片的参考答案（读 B3 的评分结果包，不重新推理；原B 除外）
node tools/validate_node.mjs           # 全部核对
```

样本和参考答案写在 `tools/_work/`（不入库）。2023 机位的观察区由 `tools/add_2023_area.py` 从桌面版注册表读出来写进
`models/models.json`（`build_models.py` 重新生成时会做同样的合并）：权重插值和 B_init 取各自登记的 `*_2023full` 配置，
并先核对权重和推理参数与原配置完全相同；注册表里没有 `baseline_demo_2023full`，原B 用的是同一个登记版本
（`external2023_full_image_v1`）的观察区，权重和推理参数不变。

## 更新网页

改完以后提交到 `main` 分支，GitHub Pages 会在一两分钟内更新（仓库 Settings → Pages → Source 设为 `main` 的根目录）。
浏览器可能缓存旧的脚本和模型，刷新时按 Ctrl+F5；模型文件变了要同时更新 `models/models.json` 里的指纹。

这台机器上 github.com 的 git 传输有时连不上（2026-12-23 发布时就是）。`git push` 失败时先重试；还不行就用 `tools/publish_api.py push`，
它通过 GitHub 接口上传（只传改动过的文件），得到的远端提交号与本地相同。登录信息由 Git Credential Manager 提供，脚本不保存也不显示令牌。

## 示例照片

`python -B tools/add_samples.py` 把桌面版页面的示例照片（`app_b2.py` 的 `sample_photos()`，取自 `configs/seen28.csv` 的 5 张冒烟图）
原样复制到 `samples/`，并写出 `samples/samples.json`（每张的机位、拍摄时间、指纹，以及出处说明）。页面打开时读到这个清单，
左侧就会出现“示例照片”按钮和出处说明。

换别的照片：把照片放进 `samples/`，在 `samples.json` 的 `samples` 里加一条（`name`、`camera_id`、`source_time`；手机照片
`camera_id` 填 `"未登记机位"`），并更新 `attribution`。网页是公开的，放之前先确认照片的许可允许公开分发，并写明出处；
数据集的 gsd 部分是 CC BY-NC-ND 4.0，要求署名、非商业、不改动。不想要示例照片就删掉 `samples/samples.json`。

## 许可

`vendor/` 里的运行库是 MIT 许可（Microsoft），见 `vendor/LICENSE`。`samples/` 里的示例照片属于原数据集作者
（CC BY-NC-ND 4.0），出处见 `samples/samples.json`。其余代码和模型文件属于本项目组，未声明对外许可。
