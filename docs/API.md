# 本机接口

先运行项目根目录的 `start.bat`。默认地址为 `http://127.0.0.1:8765`。页面与接口使用同一端口，服务只绑定本机环回地址。浏览器请求应来自工作台自身。若带 `Origin`，其主机和端口须与 `Host` 一致。普通 Python 客户端可直接连接，无需加 `Origin`。

## 用 Python 分析一张图片

下面的脚本可放在项目根目录运行。发送原始文件字节，分析和预览都在本机完成。示例不上传原始文件名，也不写入结果。

```python
import base64
import io
import json
from pathlib import Path

import httpx
from PIL import Image

path = Path("visionlab/samples/desk.jpg")
options = {"backend": "torch", "confidence": 0.5, "ocr": "sensitive"}
headers = {"Content-Type": "image/jpeg", "X-Vision-Options": json.dumps(options)}
with httpx.Client(base_url="http://127.0.0.1:8765", trust_env=False, timeout=300) as client:
    response = client.post("/api/analyze", headers=headers, content=path.read_bytes())
    response.raise_for_status()
    result = response.json()
report = result["report"]
print(report["decision"]["summary"])
print(report["decision"]["items"])
preview = Image.open(io.BytesIO(base64.b64decode(result["preview"])))
print("预览尺寸", preview.size)
```

## HTTP

| 方法 | 路径 | 响应 |
| --- | --- | --- |
| GET | `/api/health` | 服务标识和 HTTP 就绪状态。首次推理时才加载权重。 |
| GET | `/api/status` | 权重文件是否存在、已加载的模块和本地 Ollama 模型状态。完整权重校验用 `doctor`。 |
| GET | `/api/demo` | 预制的桌面分析报告。预览来自 `/samples/desk-view.jpg`。 |
| GET | `/api/benchmark` | 最近一次标准路径的本地基准报告。有完整验证集报告时附带 `coco` 和 `coco_runs`，后者列出各后端。若已运行表单遮挡评估，还会附带 `privacy_ocr`。读取不会发起测试。 |
| POST | `/api/analyze` | 返回 `type=result`、`report` 和 `preview`。主体是图片字节，无需表单封装。`preview` 是不带前缀的 JPEG Base64。 |

POST 接受 `image/jpeg`、`image/png`、`image/webp`、`image/bmp`、`application/octet-stream`。只支持静态图，最大 20 MiB、2400 万像素，边长 32 至 10000 像素。预览以应用隐私策略后的图片生成，长边上限 2048。不会自动叠加框。

错误格式为 `{"error":"说明"}`。非法输入、媒体解码或隐私处理异常返回 400，跨来源请求返回 403，未生成的报告为 404，图片传输超限为 413，媒体类型不支持为 415，参数错误为 422，服务忙为 429，其他推理错误为 500。隐私处理异常时不会附带画面。

### 选项

`X-Vision-Options` 是可选的 JSON 对象字符串。WebSocket 使用相同的 `options` 对象。未知字段会被拒绝，调用方不能传入模型路径、远程 URL 或生成指令。

| 字段 | 默认 | 可选值与含义 |
| --- | --- | --- |
| `backend` | `torch` | `torch` 或 `onnx`，只控制检测器 |
| `device` | `auto` | `auto`、`cpu`、`cuda`，显式请求不可用的 GPU 时返回错误 |
| `confidence` | 0.35 | 0.15–0.95，图片检测门槛或视频中新建轨迹的门槛。工作台图片预设 0.50 |
| `iou` | 0.55 | 0.2–0.9，同类别 NMS 阈值 |
| `ocr` | `sensitive` | `sensitive` 检查敏感字段和指令，`all_text` 遮挡所有检出的文字，`off` 跳过 OCR 和文字脱敏 |
| `faces` | false | 额外遮挡 OpenCV 检出的正面人脸 |
| `clip` | true | 对候选区域运行零样本图文匹配 |
| `max_crops` | 12 | 1–32，每次 CLIP 处理的区域数上限 |
| `llm` | true | 在存在可信目标时请求本机 Qwen2.5。禁用时使用本地规则 |

## WebSocket

连接 `ws://127.0.0.1:8765/api/stream`，每个连接提交一个任务。15 秒内发送首条文本 JSON，最多 4096 字符。示例可直接使用下列任意一行。

```json
{"mode":"image","sample":"desk","options":{"confidence":0.5}}
```

```json
{"mode":"video","sample":"street","options":{"ocr":"sensitive","clip":false,"llm":false}}
```

```json
{"mode":"camera","options":{"faces":true,"llm":false}}
```

- **图片**　可指定内置样例 `desk`、`coffee` 或 `privacy`。不带 `sample` 时紧接着发送一个二进制图片消息。先收到 `perception`（初始检测、脱敏预览和计时），再收到 `result`（完整报告）。复用第一次的 `preview`。
- **视频**　使用 `street` 或紧接着发送一个完整二进制文件消息。服务依次发送 `ready`、若干 `frame`、`summarizing`、一个二进制 H.264 MP4 消息、最后的 `result`。输出不带音频。客户端应允许最多 160 MiB 的接收消息。浏览器预览会节流，服务仍逐帧跟踪和处理隐私。
- **相机**　不带 `sample`，等到 `ready` 才发送首个二进制 JPEG。每次收到 `frame` 再发送下一帧。单帧上限 4 MiB，等待下一帧的超时为 90 秒。至少提供一帧，随后发送文本 `stop`，收到 `summarizing` 和 `result`。相机模式不会返回整段录像。服务器不会主动打开客户端摄像头。

上传单个文件的等待上限为 120 秒。网页视频支持 MP4、MOV、WebM、MKV 和 AVI，须能被本机解码。最大 80 MiB、5400 帧，每帧最多 420 万像素，单边 32 至 4096 像素。并发分析上限两个，各模型有独立的互斥锁。任务出错时返回 `{"type":"error","message":"说明"}` 并关闭连接。可主动关闭连接取消任务，已经开始的单次推理可能需要执行完毕。

## 报告字段

| 字段 | 如何解读 |
| --- | --- |
| `objects[]` | 目标 ID、COCO 类别、中文名、置信度、框、轨迹 ID、CLIP 候选与相似度、文字引用、复核原因。图片 ID 以 D 开头，轨迹以 T 开头。 |
| `texts[]` | 区域 ID、框、置信度、类型、遮挡标记、物品白名单词与归属目标。OCR 区域为 O，人脸为 F。全部文字模式下的“小字补检”区域只定位，`score` 为 null。没有任意 OCR 原文。 |
| `decision` | 选定场景、场景证据、建议、被修正项、复核 ID 和计数审计。可执行建议中 `source` 为 `qwen` 或 `rule`，`evidence` 引用目标、文字或 CLIP。 |
| `timings_ms` | 检测、跟踪、隐私、属性和决策毫秒数。总耗时是各阶段之和，视频报告对应代表帧。 |
| `stream` | 仅视频和相机。帧数、峰值同时可见数量、唯一轨迹数、每条轨迹首次与末次出现帧、命中次数、代表帧号和全片处理时延。帧号从 1 开始。 |
| `notes` | 可选组件不可用或处理目标个数受限等提示。 |

框为原始图像按 EXIF 方向校正后的像素坐标 `[x1,y1,x2,y2]`，左上角为原点，右端与下端不包含。叠加在缩放预览时，横坐标乘预览宽度除以报告宽度，纵坐标同理。实际遮挡比文字框稍大。

`decision.status` 可能是 `ok`、`disabled`、`no_evidence`、`timeout`、`unavailable` 或 `invalid`。后三种情况均会使用规则回退。个别项的证据修正会记录在 `corrections`，即使状态为 `ok` 也应检查此字段。`verified` 表示通过当前规则检查，不代表客观真值。

完整字段见 [桌面报告](../visionlab/samples/desk.json)和[轨迹报告](../reports/examples/tracking.json)。请在保存或分享图像前人工检查可能漏检的隐私区域。
