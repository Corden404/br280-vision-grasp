# BR280 视觉抓取与分拣控制台

这套控制台通过夹爪摄像头引导 BR280 机械臂在桌面上抓取和放置方块。操作者在浏览器里选择目标，观察机械臂接近方块时的画面。单个抓放模式把指定目标送到选定区域，批量模式则扫描桌面，并记录已经占用的放置槽位。

## 实机演示

两段录像均来自夹爪摄像头，保留了原始视野和播放速度。镜头在复位时转向室内的片段已剪去。两段的最后几秒都可以看到夹爪张开，方块留在桌面。

| 录像 | 可以观察到的动作 |
| --- | --- |
| [指定蓝色方块抓放 · 2 分 10 秒](demos/blue-pick-place.mp4) | 夹爪调整位置后闭合，携带方块移到左侧，随后松开并抬起。 |
| [批量模式中的一次放置 · 1 分 36 秒](demos/scan-and-place.mp4) | 扫描找到蓝色方块后，机械臂在下降时修正对齐，把方块送到预设槽位。此次运行记录放置 1 块。 |

## 抓取流程

1. 机械臂移到观察姿态。控制台用 HSV 颜色阈值识别红、黄、绿、蓝、紫色方块，也支持用课程 ONNX 模型识别猫和鸟图案。
2. 机械臂根据目标与夹爪在图像中的相对位置分步对齐、下降。在闭合前，程序再次检查目标是否进入夹爪范围。
3. 机械臂抬起方块并移往放置区。左侧放置流程会用新画面复检夹持状态，再下降、松开夹爪并抬起。

实现集中在 [控制台源码](outputs/br280-console/)。[视觉检测](outputs/br280-console/camera_bridge.py)给出目标和夹爪位置，[抓取控制](outputs/br280-console/auto_grasp.py)处理运动与复检，[任务模式](outputs/br280-console/task_modes.py)管理搜索顺序和槽位。

## 本地运行

控制端使用 Windows、Python 3、NumPy、OpenCV 和 OpenSSH 客户端。机器人端需提供 Python 2、OpenCV、NumPy 和 `pymycobot`，并能访问机械臂串口与夹爪摄像头。图案识别另外需要课程模型 `beetle_obj.onnx`，将其放入 `outputs/br280-console/`。

在本机 OpenSSH 配置里设置机器人别名 `br280`，确认 `ssh br280` 可以用密钥登录。夹爪摄像头默认使用 `/dev/video2`。使用其他设备节点时可设置环境变量 `BR280_WRIST_CAMERA`，使用单独的 SSH 配置文件时可设置 `BR280_SSH_CONFIG`。

从仓库根目录在 PowerShell 中运行以下命令。这里假设已有名为 `dev` 的 Conda 环境。

```powershell
conda activate dev
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy opencv-python
Set-Location outputs/br280-console
python server.py
```

启动后在浏览器打开 `http://127.0.0.1:18762/`。首次实机运行前，先用手动单步移动核对坐标方向、桌面高度和夹爪位置，再按自己的桌面调整[任务布局](outputs/br280-console/task_layout.json)中的扫描点与放置槽位。硬件急停应保持可用。

在控制台源码目录运行 `python -m unittest discover -s tests`，即可离线检查目标搜索、视觉对齐、运动等待和抓取恢复。
