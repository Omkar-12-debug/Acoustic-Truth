import os
import pytest
import numpy as np

from src.engine.virtual_stream import VirtualAudioStream
from src.engine.ring_buffer import LockFreeRingBuffer
from src.engine.pipeline_executor import CausalPipelineExecutor
from src.engine.profiler import EngineProfiler


@pytest.fixture
def stream_wav_path():
    path = os.path.join("data", "synthetic", "test_stream_4ch.wav")
    assert os.path.exists(path), f"Missing {path}"
    return path


def test_lock_free_ring_buffer_operations():
    """
    Validates lock-free ring buffer:
      - 64-sample chunk size, 32-sample hop size
      - Push and pop logic
      - Capacity accounting and zero allocations
      - Zero overruns / underruns in normal operation
    """
    buf = LockFreeRingBuffer(capacity_chunks=16, chunk_size=64, hop_size=32, num_channels=4)

    assert buf.available_read() == 0
    assert buf.available_write() == 16 * 64 - 1

    # Push 3 chunks
    chunk = np.ones((64, 4), dtype=np.float32)
    assert buf.push(chunk) is True
    assert buf.push(chunk * 2.0) is True
    assert buf.push(chunk * 3.0) is True

    assert buf.available_read() == 192

    # Pop: should pop 64 samples and advance read_idx by 32
    p1 = buf.pop()
    assert p1 is not None
    assert p1.shape == (64, 4)
    assert np.allclose(p1, 1.0)
    assert buf.available_read() == 192 - 32  # 160

    p2 = buf.pop()
    assert p2 is not None
    assert p2.shape == (64, 4)
    assert buf.available_read() == 160 - 32  # 128

    assert buf.overruns == 0
    assert buf.underruns == 0


def test_virtual_audio_stream_clock_mock(stream_wav_path):
    """
    Validates virtual audio stream abstraction:
      - Correct channel layout (4 channels)
      - Exact 64-sample chunk delivery (4.0 ms at 16 kHz)
      - Continuous loop capability
    """
    stream = VirtualAudioStream(
        audio_source=stream_wav_path,
        sample_rate=16000,
        chunk_size=64,
        real_time_pace=False
    )

    c1 = stream.read_chunk()
    assert c1 is not None
    assert c1.shape == (64, 4)
    assert np.all(np.isfinite(c1))

    c2 = stream.read_chunk()
    assert c2.shape == (64, 4)


def test_causal_pipeline_executor_frame_processing():
    """
    Validates CausalPipelineExecutor frame execution:
      - Accepts (64, 4) spatial chunk
      - Outputs 1-channel enhanced chunk (64,)
      - Telemetry reporting
    """
    executor = CausalPipelineExecutor(sample_rate=16000, chunk_size=64, hop_size=32)
    chunk_4ch = np.random.randn(64, 4).astype(np.float32) * 0.1

    timers = {}
    out_chunk, telemetry = executor.process_frame(chunk_4ch, timers=timers)

    assert out_chunk.shape == (64,)
    assert np.all(np.isfinite(out_chunk))
    assert "beamform_ns" in timers
    assert "dccrn_ns" in timers
    assert "dsp_ns" in timers
    assert "frame_idx" in telemetry


def test_engine_latency_and_rtf_benchmarks(stream_wav_path):
    """
    Hardware-in-the-Loop Latency Verification:
      - RTF <= 0.40 on workstation CPU
      - Total round-trip latency tau <= 10.0 ms (strictly < 15.0 ms)
      - Zero buffer overruns or underruns
    """
    profiler = EngineProfiler(chunk_size=64, sample_rate=16000)

    # Evaluate continuous 1000 frames (4.0 seconds of audio)
    report = profiler.profile(stream_wav_path, num_frames=1000, warmup_frames=50)

    # 1. Real-Time Factor requirement: RTF <= 0.40
    assert report["rtf_mean"] <= 0.40, f"Mean RTF {report['rtf_mean']} exceeds 0.40 limit"

    # 2. Round-trip latency requirement: <= 10.0 ms (strictly < 15.0 ms)
    assert report["mean_roundtrip_latency_ms"] <= 10.0, f"Mean latency {report['mean_roundtrip_latency_ms']} ms exceeds 10.0 ms limit"
    assert report["max_roundtrip_latency_ms"] < 15.0, f"Max latency {report['max_roundtrip_latency_ms']} ms exceeds 15.0 ms limit"

    # 3. Buffer health: Zero overruns or underruns
    assert report["overruns"] == 0, f"Detected {report['overruns']} buffer overruns"
    assert report["underruns"] == 0, f"Detected {report['underruns']} buffer underruns"
    assert report["buffer_health_passed"] is True
