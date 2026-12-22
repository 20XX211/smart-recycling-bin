# Smart Recycling Bin | 智能回收箱

把一件物品放到识别台。红外光束检测到物品后，树莓派用相机采集图像并在本地运行分类模型。识别为塑料、金属或玻璃时，系统打开对应箱盖，用户投入物品，箱盖定时复位。低置信度、结果不稳定或模型判为有机物时，箱盖保持关闭。

[项目分析、接线与验收计划](PROJECT.md)

## 浏览器演示

在项目根目录运行 `python3 -m recycling.web`，然后打开 `http://127.0.0.1:8080/`。模拟投放无需安装依赖。照片识别需使用已安装推理依赖的 Python 环境，并先下载模型。网页只演示模拟盖子和单张照片分类。

在树莓派上运行网页时，可以在 Windows 的另一个终端通过 SSH 转发访问。把用户名和地址替换成实际登录树莓派时用的值。

```powershell
ssh -N -L 8080:127.0.0.1:8080 tanxi@ssw3308.local
```

保持两个终端打开，在 Windows 浏览器访问 `http://127.0.0.1:8080/`。

## 电脑模拟

在项目根目录运行。模拟使用固定预测结果，能验证三个箱盖的逻辑和拒绝流程。

```sh
python -m recycling demo
python -m unittest discover -s tests -v
```

## 用照片运行真实推理

使用有依赖包可用的 64 位 Python 3.11–3.13。任选一张清晰的单件物品照片，把命令中的路径改为实际文件位置。

```sh
python -m pip install -r requirements-desktop.txt
python download_model.py
python -m recycling predict bottle.jpg
```

程序输出预测类别、置信度及前两类的分数差。下载脚本校验权重的 SHA-256，模型准备完成后可离线运行。

## 树莓派部署

目标平台为树莓派 4 或 5、64 位 Raspberry Pi OS、CSI 相机或 USB 摄像头。CSI 相机可先用 `rpicam-hello -t 3000` 确认画面。按项目文档接线并复制配置校准。

```sh
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-opencv python3-gpiozero python3-lgpio python3-pil
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
cp config.json config.local.json
python -m recycling --config config.local.json live
```

`live` 使用真实相机与传感器，箱盖动作先输出到日志。USB 摄像头需把 `camera` 改为 `usb`，按设备调整 `usb_index`。完成位置校准和现场验收后启用舵机。

```sh
python -m recycling --config config.local.json live --actuate
```

## 模型来源

使用 Divyansh Shukla 发布的 MobileNetV3-Small ONNX 权重。标签顺序为 metal、plastic、glass、biodegradable。模型仅包含这四类，训练图像与实际投放视角存在差异，遇到纸张、电池、手或多件物品时仍可能给出高分。课堂演示用预先筛选的单件样品，并用现场样品评估误开率。权重由脚本下载，遵循上游模型卡标注的 MIT 许可。[模型卡](https://huggingface.co/TheHelltaker/smart-waste-segregator) · [参考预处理](https://github.com/divyanshuklai/smart-waste-segregator/blob/main/rpi-mobilenet/inference.py)
