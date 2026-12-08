# Jetson 无人机输电金具巡检

机载程序通过配置的采集端口读图，在 Jetson 上运行可见光金具检测与部件状态分类。定时样本和异常候选会留在板上，有网络时由 Windows 端通过 SFTP 拉取。记录中包含任务名、可选的杆塔编号、相机状态、图片、推理结果和相机间时间差。

## Jetson 启动

程序安装在 `/home/jetson/tower_inspection`。从这个目录执行一次 15 秒台架采集。

```bash
cd /home/jetson/tower_inspection
python3 inspect_edge.py --mission bench-01 --duration 15
```

指定 `--tower` 可写入杆塔编号。省略 `--duration` 时持续采集，按 Ctrl+C 结束。记录写入 `data/ready`。本次台架配置每 4 秒保存样本，已确认的异常候选单独触发记录。

## Windows 接收

在 Windows 上打开 PowerShell，启动接收并在提示时输入 Jetson 密码。

```powershell
Set-Location -LiteralPath D:\Jetson
python.exe .\receive_inspection.py --watch 3
```

接收目录默认是 `D:\CodexData\workspaces\jetson-inspection\received`。程序会校验 SSH 主机指纹和每张图片的 SHA-256。已下载记录按 ID 去重。链路恢复后接收端会继续拉取板上尚未收到的记录。

当前联调地址是 USB 网络上的 `192.168.55.1`。使用可达的无线或有线地址时通过 `--host` 指定 Jetson IP。接收文件夹中每个记录有 `record.json` 和图片，`received.json` 记录电脑接收时间。

## Windows 四格实时监看

在 Windows 的 PowerShell 打开监看窗口，在密码提示处输入 Jetson 登录密码。

```powershell
Set-Location -LiteralPath D:\Jetson
python.exe .\view_inspection.py
```

窗口的左上、右上、左下和右下依次是可见光、红外、紫外及三光融合。按 F11 切换全屏，按 Esc 退出全屏。预览通过 SSH 读取实际帧。已启动巡检任务时，窗口直接读取巡检帧。需要同时归档时，先启动巡检任务，再打开监看窗口。

仅有单路出图时，融合格显示这一路。多路出图时，使用配置时间窗口内同时采到的帧。完成空间配准的光路可叠加，待配准的光路同步并排显示。用于叠加的本地可选文件 `fusion-calibration.json` 在 `layers.infrared` 和 `layers.ultraviolet` 下分别填写实测 `to_visible` 矩阵与可选的 `opacity`。矩阵为 3×3 单应矩阵，输入和输出均使用范围为 0 到 1 的图像坐标。当前可见光采集尺寸为 1280×720，Mars 红外采集尺寸为 640×512。红外格显示相对强度伪彩。

## 可见光模型台架验证

已安装 InsPLAD 的 640 像素 INT8 YOLO11s 检测器和 EfficientNetV2-S 部件状态分类器。以下命令会重放五张公开巡检照片，使用同一个记录和回传流程。

```bash
cd /home/jetson/tower_inspection
python3 inspect_edge.py --mission bench-public --models models-insplad.json --replay examples/*.jpg
```

在台架上针对实拍帧测试时，去掉 `--replay examples/*.jpg`，可加 `--duration 15`。模型条件标签覆盖部分部件的锈蚀、玻璃绝缘子缺片和鸟巢。结果以异常候选供复核。该权重采用 CC BY-NC 3.0，仅用于非商业联调。运行所采用的模型版本和用途写入每条推理记录。来源见 [模型卡](https://huggingface.co/ACloudCenter/yolo11s-insplad-powerline)、[InsPLAD 数据论文](https://arxiv.org/abs/2311.01619)和[样图来源](https://github.com/Josh-E-S/powerline-inspection-demo/tree/7502dddb660588eb60231e6535e410d8f3068329/app/examples)。

板上还有 9 张带缺陷标注的 InsPLAD 验证集部件裁图。下面的命令使用完整检测和分类流程复测。台架联调中 4 张触发了与标注相符的候选，另外 5 张漏报。该结果说明现有流程已能传回候选，并需要按实际巡检图像继续校验识别表现。[带标注照片来源](https://huggingface.co/datasets/Voxel51/InsPLAD)

```bash
python3 inspect_edge.py --mission bench-defect --models models-insplad.json --replay fault-examples/val-*.jpg
```

## 相机接入

在 `inspection.json` 中逐路配置采集源。普通相机经 Type-C 转接，设备 ID 为 `0bda:0521`，以 `uvcvideo` 采集 MJPG。iTL612Pro 红外相机直插 USB 时显示为 `04b4:f7f7 Mars`。按说明书第 2.3.3 节，程序通过 libusb 读取端点 1 的视频。当前 YUV 输出解出 640×512 的八位灰度帧，监看窗显示相对强度伪彩。本次调试授权 `jetson` 账号访问当前 USB 节点，拔插或重启后需要重新授权。DT 紫外需要确认 USB 采集节点。三路接通后，`--require-all` 可让采集在持续缺帧时退出并报错。

载板上的 HDMI 用于显示。如果 DT 通过转接头提供 HDMI 视频输出，将它接到采集设备的 HDMI 输入，再将设备的 USB 端接到 Jetson。符合 UVC 的采集设备可用板上的 `uvcvideo` 驱动。取得紫外画面后，按 DT 的实际输出模式确认纯紫外图像、叠加图像或仪器数据的含义。[NVIDIA 显示与载板说明](https://docs.nvidia.com/jetson/archives/r39.2.1/DeveloperGuide/HR/JetsonModuleAdaptationAndBringUp/JetsonOrinNxNanoSeries.html#hdmi-support)

红外定量分析需要相机原始 16 位测温像素、厂家给出的换算关系以及检查阈值。紫外候选需要已确认的纯紫外图像和阈值。每路分析都要求校准标识和连续命中帧数。可先启用有图像的通道做采集，再按实际传感器标定启用相应分析。

板上每个任务保留单调时间和设备时间。系统时间尚未设定时，记录仍保留单调时间和电脑接收时间。板上存储达到配置容量或剩余空间保留线时，程序报错停止写入，已保存记录保留。
