# 镜析 · Sightline 2.0

基于多模型协同的智能视觉感知与多模态安全分析系统。面向 Windows 的本地视觉分析工作台，可处理图片、视频和摄像头，展示多模型证据、轨迹、事件、复核原因及隐私遮挡，导出标注画面和结构化报告。

## 处理能力

- **目标检测与去重**：YOLO11n 双 PyTorch / ONNX Runtime 检测后端，ByteTrack 多目标跟踪、独立轨迹 ID、连续帧去重。
- **动态多模型融合**：结合 YOLO 检测、CLIP 图文相似度与 RapidOCR 文字线索，形成可追溯证据；依据经验可靠度校准、图像质量及冲突状态自适应增强、复核并标记待确认候选。
- **本地语义检索**：可选启用历史记录，使用 CLIP 向量和 FAISS/SQLite 检索脱敏后的图像、物品与视频关键帧，支持以文搜图、以图搜图和类别、颜色、时间等过滤。
- **视频与摄像头事件**：按用户配置的区域及规则处理出现、消失、进入、离开、停留、静止及数量事件；支持关联轨迹、事件时间与关键帧。摄像头仅在用户授权后启用。
- **证据约束与隐私保护**：OCR 敏感字段识别、可疑指令过滤、遮挡、可选人脸检测；本地 Ollama Qwen2.5 仅使用有限结构化事实，输出经 JSON Schema 和业务规则核验。低置信度和无证据结果不会自动被提升为确认事实。
- **评测与诊断**：提供融合、检索、鲁棒性、推理后端、安全与图文联合等实验入口，以及时延、缓存、降级等统计。实验实现不等于本次发布已复验所有指标。

## 从源码启动

推荐 Windows x64、Python 3.12。安装脚本将创建项目虚拟环境并按需联网获取依赖、模型和 COCO8 测试数据。

~~~powershell
.\setup.bat
.\.venv\Scripts\python.exe -m visionlab doctor
.\start.cmd
~~~

如需 NVIDIA CUDA 构建，请按兼容性使用 `.\setup.bat cuda`。默认工作台地址为 http://127.0.0.1:8765/，仅面向个人本机使用，不应暴露到公网。停止工作台可使用 `stop.cmd`，不会关闭独立运行的 Ollama。

先使用自己的合法、非敏感素材尝试：

~~~powershell
.\.venv\Scripts\python.exe -m visionlab image ".\my-image.jpg" --no-llm
.\.venv\Scripts\python.exe -m visionlab video ".\my-video.mp4" --rules .\docs\event-rules.json --timeline --no-llm
.\.venv\Scripts\python.exe -m visionlab image ".\my-image.jpg" --history --reviews 2
.\.venv\Scripts\python.exe -m visionlab search "桌面上的电子设备" --kind object --top-k 5
~~~

需要语言建议时，单独安装并启动 Ollama，默认模型 `qwen2.5:3b`。可以通过应用设置或 CLI 参数按任务关闭 CLIP、LLM 等组件。检索历史默认关闭，需明确启用；历史数据库、向量索引和预览不经过整库加密，请妥善管理。

### 核心算法与接口

见 [算法和参数](docs/ALGORITHMS.md)、[HTTP / WebSocket 接口](docs/API.md)、[模型、数据与素材出处](docs/SOURCES.md) 和 [测试](tests/)。

- `visionlab/fusion.py`、`visionlab/quality.py`、`visionlab/runtime.py`：融合、质量增强、调度、模型复用和缓存。
- `visionlab/events.py`、`visionlab/tracking.py`：区域事件、轨迹及统计。
- `visionlab/library.py`、`visionlab/retrieval.py`：本地媒体、FAISS 索引与检索。
- `visionlab/privacy.py`、`visionlab/reasoning.py`：隐私处理、结构化证据和决策检查。
- `visionlab/experiments.py`、`visionlab/security_lab.py`：自动化评测入口、安全策略验证。

## 测试与限制

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m visionlab evaluate --help
~~~

评测可能需要另行准备模型、公开验证集、授权示例媒体或实际摄像头；请根据具体实验配置运行。仓库不包含原始测试图片、视频、COCO 图像或标注、模型权重、预生成运行报告或个人历史。内置样例、完整评测及本地打包脚本需要自行准备附加输入，按 [素材出处和许可](docs/SOURCES.md) 获取可合法使用的资料。两份内置安全/场景测试定义是虚构数据，公开校准配置只含 COCO 编号和聚合分箱参数。

OCR、人脸检测和跟踪均可能漏检或误检，分享前必须检查处理后的画面。规则与合成安全实验不能保证对所有敏感信息、恶意输入或复杂场景有效。静态代码检查不能替代真实模型、硬件和完整功能验收。
