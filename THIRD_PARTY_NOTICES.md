# 第三方资源与复现说明

PlateVision 的原创代码采用 [Apache License 2.0](LICENSE)。以下资源保留各自的授权条件。

| 资源 | 项目中的用途 | 来源与许可 |
| --- | --- | --- |
| HyperLPR3 | ONNX 检测器、字符识别器的输入输出约定及字符表 | [HyperLPR](https://github.com/szad670401/HyperLPR) 代码仓库标注 Apache-2.0。字符表来自上游 common/tokenize.py，项目自行实现了推理适配和解码。 |
| CCPD | 标注格式与课程实验样本 | [CCPD](https://github.com/detectRecog/CCPD)，上游标注 MIT。论文与镜像来源见报告。 |
| Public Sans | 页面字体 | [Public Sans](https://github.com/uswds/public-sans)，字体及子集遵循 [SIL OFL 1.1](web/OFL.txt)。 |

模型权重、CCPD 原始照片和用户历史不随 Git 仓库分发。模型由 setup_models.py 按需下载，下载后按固定 SHA-256 摘要核对。使用或再分发权重前，请核对相应提供方的条款，勿将本仓库的代码许可证直接套用于权重。

samples 下公开的两幅 PNG 是 AI 合成的演示图片，不代表实际车辆。报告与学习笔记中的网页截图取自演示场景。依赖包的版本可在 requirements.txt、requirements-dev.txt 和 package-lock.json 中查阅，各依赖遵循自身许可证。
