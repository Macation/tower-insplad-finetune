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

## 不训练时的轻量优化与复核

保留原来的 640 模型和 Jetson 配置。Windows 离线图片复核可选 `models-insplad-desktop.json`，仅把 ONNX Runtime CPU 线程从 3 改为 4，**没有修改模型权重、阈值或分类规则**。在本机 3 张示例图的重复测试中，平均每张推理约 126 ms → 103 ms；小新和 Jetson 的收益需要分别实测。

```powershell
python -m pip install -r requirements-inference.txt
python tools/inspect_images.py examples/*.jpg
```

脚本会把候选框图片和 JSON 写入 `review-output/`（默认不上传）。检查自己的高分辨率巡检照片时，可传入图片路径。对 9 张公开缺陷示例，原 640 模型检出目标部件 6/9；同系列 1280 INT8 模型为 4/9，且本机平均推理约 131 ms → 455 ms，因此未替换原模型。

### 小目标：先裁原图再检测

如果知道目标大致区域，可用原图像素坐标指定 `--roi x0,y0,x1,y1`。程序先裁原始图片，再缩到模型输入尺寸，最后把框映射回完整照片。指定区域应包含整个目标和少量背景；裁得过紧可能漏检。示例：

```powershell
python tools/inspect_images.py "C:\path\to\photo.jpg" --roi 2100,2000,4800,4000
```

一张 8000×6000 的实拍绝缘子照片整图检测为 0 个绝缘子候选；裁取上述 2700×2000 区域后得到 1 个候选，置信度 0.50，框覆盖目标主体。模型将其标为 `polymer insulator`，类别仍需人工核对。这只是单张图片的可行性验证，不代表整体召回率提高。**目前地面实时预览只有 960×539；在地面裁这张低分辨率预览无法恢复细节。实时小目标检测要在 Jetson 缩图之前取得高清帧或裁图。**

### 不知道目标位置时：可选重叠分块

`--tiles` 会先跑整图，再跑 3×3 个互相重叠的半幅区域，并按类别去掉重复框；结果仍在完整原图坐标中。约需 10 次推理，适合**离线高清照片复核**，不适合作为当前实时预览默认设置。

```powershell
python tools/inspect_images.py "C:\path\to\photo.jpg" --tiles
```

本地四个杆塔文件夹共 110 张 8000×6000 照片，未上传到公开仓库。抽取其中 24 张文件名标为绝缘子的照片：整图有绝缘子类候选 8 张，重叠分块有候选 15 张；一张此前整图为 0 的 35kV 照片，分块后框住了画面主体的玻璃绝缘子。**文件名不是目标框标注，15/24 不是准确率或召回率**；候选需要人工确认，分块也可能新增误报。四个杆塔应分别保留来源信息，后续标注和评估不能把同塔相似照片随机分到训练和测试两边。
