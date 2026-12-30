# 模型、数据和示例出处

模型文件不打进源码包。项目采用公开预训练模型，本次工作没有在 COCO 验证集上训练权重。下载地址及固定的 SHA-256 值见 [assets.py](../visionlab/assets.py)。在项目虚拟环境运行 `python -m visionlab prepare --dataset` 校验或补齐权重与小样本。

## 模型与推理实现

| 组件 | 来源和本项目用法 |
| --- | --- |
| YOLO11n | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) 的 [COCO 检测权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)。以 PyTorch 加载，复用预处理和 NMS，导出固定尺寸 ONNX。 |
| ByteTrack | [Ultralytics 8.3.235 跟踪器](https://github.com/ultralytics/ultralytics/blob/v8.3.235/ultralytics/trackers/byte_tracker.py)。沿用其匹配和状态更新，为每段输入分配独立的 ID 计数器。 |
| CLIP ViT-B/32 | [OpenAI CLIP](https://github.com/openai/CLIP) 的[公开权重清单](https://github.com/openai/CLIP/blob/main/clip/clip.py)。使用 [clip-anytorch](https://pypi.org/project/clip-anytorch/) 加载，本项目提供中英文物品映射与细分类短语。 |
| RapidOCR | [RapidOCR](https://github.com/RapidAI/RapidOCR) 的 [RapidOCR ONNX Runtime 包](https://pypi.org/project/rapidocr-onnxruntime/)，使用包内的文字检测、方向和识别模型。 |
| Qwen2.5 | 本地 [Ollama Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b)，按 [Ollama 结构化输出](https://docs.ollama.com/capabilities/structured-outputs)提交 JSON Schema，接收结果后再做独立的证据校验。 |
| 计算后端 | [PyTorch 历史构建](https://pytorch.org/get-started/previous-versions/)、[ONNX Runtime 执行提供程序](https://onnxruntime.ai/docs/execution-providers/)。本机用 cu128 版本 PyTorch 和 CPU 版 ONNX Runtime。 |
| 图像与视频 | [OpenCV](https://opencv.org/) 处理像素、正面人脸检测和命令行取流，[PyAV](https://pyav.org/docs/stable/) 用于网页视频读取和结果编码。 |
| 检索和元数据 | [FAISS](https://github.com/facebookresearch/faiss) 的 CPU 精确内积索引，Python 自带 SQLite 事务库，向量来自同一份 CLIP 权重。 |
| 结构校验与资源观测 | [jsonschema](https://python-jsonschema.readthedocs.io/)、本地 Pydantic 模型与业务校验共同限制输出，[psutil](https://psutil.readthedocs.io/) 读取进程内存与可用 RAM。 |

## 数据与素材

2.0 的[安全样本](../visionlab/fixtures/safety.json)含虚构上下文与无害的类别替换挑战。[表单生成与像素评测](../visionlab/privacy_lab.py)使用虚构字段。检测校准与定量实图评估按 COCO val2017 排序编号分开抽取，使用 `prepare --full-coco` 获取完整图像和标注。中文定性测试从本机归档读取三个手选 ID，原始照片未复制进发布包。

- [COCO 2017](https://cocodataset.org/#download) 的 [val2017 图片](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip)和[训练及验证标注](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip)。只使用验证集图像与 `instances_val2017.json` 计算完整检测指标。[COCO API](https://github.com/cocodataset/cocoapi) 提供评估方法。
- [COCO8](https://docs.ultralytics.com/datasets/detect/coco8/) 的[小样本归档](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip)用于后端联调和速度对照。使用全部八张图片时包含该小包的 train 和 val 两个子目录。
- `desk.jpg` 来自 CoWomen 的 [Modern Opened Laptop and Smartphone on Desk](https://www.pexels.com/photo/modern-opened-laptop-and-smartphone-on-desk-2041623/)。`desk-view.jpg` 和桌面标注图由本项目在该示例上运行生成。
- `coffee.jpg` 来自 Kindel Media 的 [A Laptop on a Wooden Table](https://www.pexels.com/photo/a-laptop-on-a-wooden-table-7054750/)。
- `street.mp4` 取自 [Ultralytics Assets 的演示短片](https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4)，[发布页](https://github.com/ultralytics/assets/releases/tag/v0.0.0)。`street.jpg` 为抽取的首帧，跟踪示例为本程序输出。
- `privacy.png` 是[合成测试卡生成脚本](../scripts/privacy_fixture.py)排版的虚构场景。指令隔离、敏感字段及普通文字测试集见 [evaluation.py](../visionlab/evaluation.py)。

不同项目的代码、权重、数据、图片和视频分别适用各自的许可条件。重新分发或商用前请查阅各来源，尤其是 [Ultralytics 许可](https://www.ultralytics.com/license)、[Pexels 许可](https://www.pexels.com/license/)和 [COCO 使用说明](https://cocodataset.org/#termsofuse)。GitHub 仓库只发布经筛选的源码、必要配置和文档，不随仓库分发这些原始素材、模型或运行报告。
