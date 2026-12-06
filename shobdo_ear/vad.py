"""Two-stage streaming VAD: ultra-fast Energy/ZCR pre-gate + Apache-2.0 TEN-VAD ONNX companion."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import math
from pathlib import Path


class EnergyZCRGate:
    """<0.01 ms zero-dependency Stage-1 energy + zero-crossing-rate voice activity pre-gate."""

    def __init__(self, rms_threshold: float = 0.015, max_zcr: float = 0.45):
        self.rms_threshold = float(rms_threshold)
        self.max_zcr = float(max_zcr)

    def features(self, frame: Sequence[float]) -> tuple[float, float]:
        n = len(frame)
        if n == 0:
            return 0.0, 0.0
        rms = math.sqrt(sum(float(x) * float(x) for x in frame) / n)
        zcr = sum(1 for a, b in zip(frame[:-1], frame[1:]) if (a >= 0.0) != (b >= 0.0)) / max(n - 1, 1)
        return rms, zcr

    def is_speech(self, frame: Sequence[float]) -> bool:
        rms, zcr = self.features(frame)
        return rms >= self.rms_threshold and zcr <= self.max_zcr


class StreamingVADState:
    """Stateful utterance endpointing with 240 ms pre-roll ring buffer and 700 ms silence commit."""

    def __init__(self, frame_ms: int = 20, preroll_ms: int = 240, onset_ms: int = 160, silence_commit_ms: int = 700, prob_threshold: float = 0.5):
        self.frame_ms = int(frame_ms)
        self.preroll_frames = max(1, preroll_ms // frame_ms)
        self.onset_frames = max(1, onset_ms // frame_ms)
        self.commit_frames = max(1, silence_commit_ms // frame_ms)
        self.prob_threshold = float(prob_threshold)
        self.preroll: deque[list[float]] = deque(maxlen=self.preroll_frames)
        self.in_speech = False
        self._pos_run = 0
        self._sil_run = 0

    def step(self, frame: Sequence[float], prob: float) -> str:
        active = float(prob) >= self.prob_threshold
        if not self.in_speech:
            self.preroll.append(list(frame))
            if active:
                self._pos_run += 1
                if self._pos_run >= self.onset_frames:
                    self.in_speech = True
                    self._sil_run = 0
                    return "start"
            else:
                self._pos_run = 0
            return "silence"
        if active:
            self._sil_run = 0
            return "speech"
        self._sil_run += 1
        if self._sil_run >= self.commit_frames:
            self.in_speech = False
            self._pos_run = 0
            self._sil_run = 0
            self.preroll.clear()
            return "commit"
        return "hangover"


class TenVadONNX:
    """Optional Stage-2 Apache-2.0 TEN-VAD ONNX Runtime wrapper (0.45 MB)."""

    def __init__(self, onnx_path: Path, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self._in_names = [i.name for i in self.session.get_inputs()]

    def prob(self, frame_16k) -> float:
        import numpy as np

        arr = np.asarray(frame_16k, dtype=np.float32)[None, :]
        out = self.session.run(None, {self._in_names[0]: arr})
        return float(out[0].reshape(-1)[0])
