# PlateVision

[课程报告](docs/report.pdf) · [学习笔记](docs/学习笔记.md) · [第三方资源](THIRD_PARTY_NOTICES.md)

PlateVision 是一个用于《数字图像处理》课程演示的单机车牌识别实验系统。它在同一张图片上运行两套车牌定位路线，并共用同一个 ONNX 字符识别模型，便于比较传统图像处理与深度学习定位的差异。

![双路线车牌定位工作台，使用合成示例](docs/workbench.png)

## 功能

- OpenCV 定位路线，包含 HSV 颜色分割、Sobel 边缘、形态学处理和轮廓筛选
- ONNX 深度学习定位路线
- 普通蓝牌、新能源绿牌和同图多车识别
- 处理阶段可视化与阈值调节
- 批量识别、SQLite 历史记录、CSV 导出
- 亮度、噪声和模糊条件下的可重复对比实验
- 自动生成的课程报告位于 `docs/report.pdf`

## 环境

- Windows 10/11
- Python 3.12
- Node.js 20.19+（20 系列）或 22.12 及以上，开发环境使用 Node.js 24

模型文件默认放在 `models/`。如果目录为空，启动脚本会运行 `setup_models.py` 下载并校验固定版本的两个 ONNX 权重。也可以传入包含 `20230229/onnx/` 的本地压缩包：

```powershell
.venv\Scripts\python.exe setup_models.py .\20230229.zip
```

## 启动

先克隆仓库，然后在项目目录双击 `start.bat`。首次运行需要联网安装依赖和下载权重。已安装依赖后，修改前端源码需要重新执行 `npm run build`。

```powershell
git clone https://github.com/lhe-hl/PlateVision.git
cd PlateVision
```

手动安装与启动命令如下。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
npm ci
npm run build
.venv\Scripts\python.exe setup_models.py
.venv\Scripts\python.exe run.py --open
```

浏览器打开 `http://127.0.0.1:8000`。这是单端口部署，FastAPI 直接托管 `dist/` 中的 React 构建产物。

## 开发与测试

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm run build
.venv\Scripts\python.exe -m pytest -q
```

当前核心测试覆盖边界框重叠、重复检测框、固定随机扰动、蓝牌、绿牌、双车、无牌图片和历史记录接口。

## 目录说明

| 路径 | 用途 |
| --- | --- |
| `server.py` | FastAPI 接口与静态资源托管 |
| `vision.py` | OpenCV 定位、裁剪、矫正与流程图生成 |
| `models_onnx.py` | ONNX 检测和字符识别适配层 |
| `web/` | React + TypeScript 工作台 |
| `benchmark.py` | 仿真实验和样本标注 |
| `metrics.py` | IoU、漏检、误检和整牌正确率 |
| `tests/` | 自动化测试 |
| `docs/report.pdf` | 已生成的课程报告 |

## 结果口径

实验中的“整牌正确”要求预测框与标注框的 IoU 达到设定阈值，并且整张车牌号码完全一致。报告同时保留定位召回、误检、读号正确率和耗时，避免把“号码读对但框偏了”与完整识别混为一谈。

## 复现实验

打开工作台即可体验合成的蓝牌、绿牌、双车及无牌场景。网页上的对比实验只使用合成场景。报告中的真实组包含 24 张 CCPD 照片，分别施加亮度、噪声、模糊扰动。小样本结果不代表实际道路部署的准确率。

如需复算报告的真实组，请安装开发依赖后按顺序执行以下命令。第一步需要访问 Hugging Face 镜像。请在数据摘要核对成功后再运行后两步。

```powershell
.venv\Scripts\python.exe prepare_data.py
.venv\Scripts\python.exe benchmark.py
.venv\Scripts\python.exe audit.py
```

每条路线要求预测框和标注框的交并比严格大于 0.7。统计真实组时，在 `data/results.csv` 中筛选 sample 以 test 开头的记录。默认在本机保存上传原图和读号记录，请只上传有权处理的照片，不要公开数据库或包含车牌的结果文件。

## 许可证

原创代码采用 [Apache-2.0](LICENSE)。模型、数据与字体的来源和使用说明见 [第三方资源](THIRD_PARTY_NOTICES.md)。

## 说明

项目默认使用本地 CPU 推理。`models/`、`datasets/`、`data/` 和 `dist/` 被 `.gitignore` 排除，便于在公开仓库中避免提交模型权重、实验缓存、历史数据库和构建产物。报告中的实验结果来自当前工作区的固定样本和已记录参数。
