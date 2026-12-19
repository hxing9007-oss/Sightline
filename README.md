# 镜析 · Sightline

面向 Windows 的本地视觉分析工作台。支持图片、视频和摄像头，展示目标框、OCR 线索、跟踪 ID 和需要复核的结果，可导出标注画面与结构化报告。

## 处理流程

- **检测与跟踪**：YOLO11n，支持 PyTorch / ONNX Runtime；视频用 ByteTrack 关联目标、按轨迹 ID 去重。
- **文字与隐私**：RapidOCR 定位文字，根据本地规则标记或遮挡疑似敏感区域。漏检区域仍可能保留原始信息，分享前要人工检查。
- **细分类与证据**：CLIP 为候选目标提供图文相似度；可选本地 Ollama（默认 Qwen2.5 3B）基于结构化事实生成建议，程序再核对编号及类别。相似度不等同于概率，建议不等同于视觉事实。
- **本地交互**：FastAPI 提供本地工作台，视频与相机功能依赖实际设备、权限和模型。代表帧上的语义分析不代表全片。

## 从源码启动

推荐 Windows x64 和 Python 3.12。安装脚本会配置本地虚拟环境并提示所需依赖，下载需联网；模型没有打包进仓库。

```powershell
.\setup.bat
.\.venv\Scripts\python.exe -m visionlab doctor
.\start.bat
```

默认工作台地址是 `http://127.0.0.1:8765/`，不要把它暴露到公网。可以在命令行测试自己的非敏感图片：

```powershell
.\.venv\Scripts\python.exe -m visionlab image ".\my-image.jpg" --no-llm
```

查看 [接口说明](docs/API.md)、[模型与数据出处](docs/SOURCES.md) 和 [测试](tests/)。

## 公开版本的范围

仓库仅含源码、依赖配置、测试和文档，不包含本地演示媒体、模型权重、评测数据或生成报告。部分内置示例、打包和实测脚本需要自行准备其输入。静态检查不代表模型、实时摄像头或隐私效果已在你的环境验证。
