import sys
import threading
import types
from contextlib import nullcontext

import numpy as np

from detection.plate_ocr import PlateOCR


def test_concurrent_availability_waits_for_reader_initialization(tmp_path, monkeypatch):
    weights_path = tmp_path / "weights.safetensors"
    dict_path = tmp_path / "dict.txt"
    weights_path.touch()
    dict_path.touch()

    initialization_started = threading.Event()
    release_initialization = threading.Event()
    second_call_started = threading.Event()
    second_call_finished = threading.Event()
    build_calls = []

    class FakeTensor:
        def numpy(self):
            return None

    class FakeModel:
        owner_thread = None

        def eval(self):
            return self

        def set_state_dict(self, state_dict):
            self.owner_thread = threading.get_ident()
            initialization_started.set()
            assert release_initialization.wait(timeout=2)

        def __call__(self, _tensor):
            assert threading.get_ident() == self.owner_thread
            return FakeTensor()

    def build_model(_config):
        build_calls.append(True)
        return FakeModel()

    paddle = types.ModuleType("paddle")
    paddle.is_compiled_with_cuda = lambda: False
    paddle.set_device = lambda _device: None
    paddle.to_tensor = lambda value: value
    paddle.no_grad = nullcontext

    safetensors_numpy = types.ModuleType("safetensors.numpy")
    safetensors_numpy.load_file = lambda _path: {}
    architecture = types.ModuleType("ppocr.modeling.architectures")
    architecture.build_model = build_model
    postprocess = types.ModuleType("ppocr.postprocess")
    postprocess.build_post_process = lambda _config: lambda _pred: [("TEST123", 0.95)]

    for name, module in {
        "paddle": paddle,
        "safetensors.numpy": safetensors_numpy,
        "ppocr.modeling.architectures": architecture,
        "ppocr.postprocess": postprocess,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    ocr = PlateOCR(weights_path=weights_path, dict_path=dict_path)
    monkeypatch.setattr(ocr, "_ensure_paddleocr", lambda: tmp_path)
    results = []

    first = threading.Thread(target=lambda: results.append(ocr.is_available))

    def call_from_second_thread():
        second_call_started.set()
        results.append(ocr.is_available)
        second_call_finished.set()

    second = threading.Thread(target=call_from_second_thread)
    first.start()
    assert initialization_started.wait(timeout=2)
    second.start()
    assert second_call_started.wait(timeout=2)
    assert not second_call_finished.wait(timeout=0.1)

    release_initialization.set()
    first.join(timeout=2)
    second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert results == [True, True]
    assert len(build_calls) == 1

    read_results = []
    reader = threading.Thread(
        target=lambda: read_results.append(
            ocr.read_plate(np.zeros((20, 40, 3), dtype=np.uint8))
        )
    )
    reader.start()
    reader.join(timeout=2)

    assert not reader.is_alive()
    assert read_results == [("TEST123", 0.95)]
