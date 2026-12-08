# 输电巡检模型微调工作区

这份仓库以桌面原始 `tower_inspection_jiu` 为基线，保留 Jetson 巡检程序、InsPLAD 原始检测器和状态分类器、公开示例图。当前地面端实时预览继续使用 [tower_](https://github.com/Macation/tower_)；这里用于准备新数据、评估和后续训练，不直接改动正在运行的预览。

## 现有模型

- `models/insplad/detector-640-int8.onnx`：YOLO11s，检测 17 类输电线路部件。
- `models/insplad/classifier.onnx` 和 `classifier.onnx.data`：EfficientNetV2-S，对支持的部件裁图做状态分类；两个文件必须放在一起。
- `models-insplad.json`：原巡检程序的模型参数。

模型来自 [ACloudCenter/yolo11s-insplad-powerline](https://huggingface.co/ACloudCenter/yolo11s-insplad-powerline)，版本 `e444141f5e91f26acc7ecc809b462bc32b2f1d17`，许可为 [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/)，仅限非商业使用。原始 InsPLAD 数据集作者为 Vieira-e-Silva 等，详见上游模型卡。模型结果仅作研究和人工复核，不能直接作设备故障结论。

## 目录

- `inspect_edge.py`、`inspection_*.py`、`receive_inspection.py`：桌面原始巡检和接收程序，复制时未改动。
- `examples/`、`fault-examples/`：原始公开演示及验证图片。
- `docs/README-original.md`：原始说明，保留以便对照；其中部分设备地址和命令可能已过时。
- `training/`：后续微调的数据规范和实验记录。

本仓库不包含原文件夹的 `data/ready` 抓拍记录、锁文件、密码或正在运行的地面端代码。新的实拍数据先在本地整理、标注和按杆塔划分训练与验证集，再决定是否上传。

## 微调前提

现有检测器是 **INT8 ONNX 推理文件**，不能直接作为 Ultralytics 的可训练权重继续训练。上游模型卡只列出 ONNX 发布文件。若取得作者训练时的 `.pt` 检查点，可以从它继续微调；否则需从可训练的 YOLO11s 预训练权重出发，用 InsPLAD 原训练数据和我们的标注数据训练新的检测器。两条路线得到的新模型都要单独评估，不能把旧 ONNX 的基准成绩当成新模型成绩。

开始训练前按 [training/README.md](training/README.md) 准备数据。训练环境、类别定义和数据划分确定后再写实际训练命令，避免把几张相近照片随机拆成看似很高的验证成绩。
