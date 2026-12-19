import io

import numpy as np
import pytest
from PIL import Image

from visionlab.catalog import LABELS, NAMES
from visionlab.config import SAMPLES, Options, VisionError
from visionlab.detection import decode, letterbox
from visionlab.evaluation import match, metrics, ratio
from visionlab.media import CappedBuffer, Recorder, UploadedVideo, annotate, decode_image, encode_jpeg
from visionlab.pipeline import Engine, Sequence
from visionlab.tracking import Tracker
from visionlab.types import Object, fit_box, overlap


def test_vocab_and_geometry():
    assert len(NAMES) == 80 and LABELS[63] == "laptop" and NAMES["cell phone"] == "手机"
    assert fit_box((-10.0, -10.0, 70.0, 90.0), 50, 50) == (0, 0, 50, 50)
    assert fit_box((4, 4, 4, 9), 50, 50) is None
    assert fit_box((0, 0, np.inf, 22), 50, 50) is None
    assert overlap((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_letterbox_roundtrip_and_channel_order():
    image = np.zeros((480, 1280, 3), np.uint8)
    image[:] = (0, 0, 255)
    tensor, ratio, pad = letterbox(image)
    assert ratio == 0.5 and pad == (0, 200) and tensor.shape == (1, 3, 640, 640)
    np.testing.assert_allclose(tensor[0, :, 201, 4], [1, 0, 0])
    np.testing.assert_allclose(tensor[0, :, 10, 4], np.array([114] * 3) / 255)
    preds = np.zeros((1, 84, 4), dtype=np.float32)
    preds[0, :4, :] = np.array(
        [[120, 270, 80, 60], [121, 271, 80, 60], [120, 270, 80, 60], [300, 380, 50, 20]]
    ).T
    preds[0, 4, 0] = 0.9
    preds[0, 4, 1] = 0.8
    preds[0, 5, 2] = 0.86
    preds[0, 5, 3] = 0.05
    result = decode(preds, image.shape, ratio, pad, 0.35, 0.55)
    assert len(result) == 2
    assert result[0].box == (160, 80, 320, 200)
    assert [obj.label for obj in result] == ["person", "bicycle"]


def test_no_predictions_invalid_layout():
    pred = np.zeros((1, 84, 1), dtype=np.float32)
    assert decode(pred, (100, 100, 3), 1, (0, 0), 0.3, 0.5) == []
    with pytest.raises(VisionError):
        decode(pred.transpose(0, 2, 1), (100, 100, 3), 1, (0, 0), 0.3, 0.5)


def test_match_is_one_to_one_and_confidence_sorted():
    truth = [(0, (0, 0, 100, 100)), (1, (250, 150, 300, 300))]
    objs = [
        Object("a", 0, (0, 0, 100, 100), 0.9),
        Object("b", 0, (0, 0, 100, 100), 0.8),
        Object("c", 4, (250, 150, 300, 300), 0.8),
    ]
    result = match(objs, truth)
    assert result == (1, 2, 1)
    assert metrics(*result)["f1"] == 0.4
    assert ratio(0, 0) is None


def test_image_limits_and_exif_rotation():
    with pytest.raises(VisionError):
        decode_image(b"not an image")
    with pytest.raises(VisionError):
        decode_image(encode_jpeg(np.zeros((16, 16, 3), np.uint8)))
    image = Image.new("RGB", (120, 48), "white")
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    image.save(buf, "JPEG", exif=exif)
    assert decode_image(buf.getvalue()).shape == (120, 48, 3)


def test_in_memory_video_roundtrip():
    with pytest.raises(VisionError):
        UploadedVideo(b"not a video")
    v = UploadedVideo((SAMPLES / "street.mp4").read_bytes())
    assert v.total == 62 and v.fps == 30
    frame = v.read()
    buffer = CappedBuffer()
    recorder = Recorder(buffer, v.fps, frame.shape)
    for _ in range(4):
        recorder.write(annotate(frame, [Object("D1", 0, (15, 15, 70, 100), 0.96)]))
        frame = v.read()
    recorder.close()
    recorder.close()
    v.close()
    out = UploadedVideo(buffer.getvalue())
    assert out.total == 4 and out.fps == 30
    assert out.read().shape == (360, 640, 3)
    out.close()


def det(x=20, score=0.95):
    return Object("D1", 0, (x, 20, x + 65, 180), score)


def test_bytetrack_independent_streams_low_score_and_reactivation():
    shape = (400, 600, 3)
    a = Tracker(0.35, 30)
    assert a.update([det()], shape)[0].id == "T1"
    b = Tracker(0.35, 30)
    assert b.update([det(200)], shape)[0].id == "T1"
    assert a.update([det(21, 0.24)], shape)[0].id == "T1"
    assert not a.update([], shape)
    assert a.update([det(24)], shape)[0].id == "T1"
    a.update([det(26), det(250)], shape)
    assert {x.id for x in a.update([det(27), det(251)], shape)} == {"T1", "T2"}
    assert b.update([det(201)], shape)[0].id == "T1"
    assert a.counts() == {"人": 2} and b.counts() == {"人": 1}
    assert b.history[1].hits == 2 and a.history[1].hits == 5


def test_clip_and_llm_do_not_run_per_frame(monkeypatch):
    engine = Engine()
    options = Options(ocr="off", clip=True, llm=False)
    calls = []

    class Fake:
        def classify(self, img, objects):
            calls.append(len(objects))

    engine.models["clip"] = Fake()
    monkeypatch.setattr(engine, "_objects", lambda *_: ([det()], "cpu"))
    seq = Sequence(engine, options, 30)
    for _ in range(12):
        seq.step(np.zeros((256, 256, 3), dtype=np.uint8))
    assert calls == []
    data = seq.finish().report
    assert calls == [1] and data["stream"]["unique"] == 1
    assert data["stream"]["frame"] == 12
    assert data["stream"]["tracks"][0]["hits"] == 12
