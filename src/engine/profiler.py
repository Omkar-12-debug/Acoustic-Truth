import os
import sys
import time
import argparse
from typing import Dict, Any, List
import numpy as np
import soundfile as sf

# Ensure UTF-8 output on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.engine.virtual_stream import VirtualAudioStream
from src.engine.ring_buffer import LockFreeRingBuffer
from src.engine.pipeline_executor import CausalPipelineExecutor


class EngineProfiler:
    """
    Precision Latency Profiler for Project SANATAN KALKI - Phase 5.
    Records nanosecond-accurate latency metrics across continuous audio frames:
      - T_read:      Ring buffer pop I/O
      - T_beamform:  Spatial MVDR beamforming
      - T_dccrn:     INT8 neural inference
      - T_dsp:       Biquad EQ, notching, and limiter
      - T_total:     Total round-trip execution latency per 4.0 ms chunk
      - RTF:         Real-Time Factor = T_total / 4.0 ms
    """

    def __init__(
        self,
        chunk_size: int = 64,
        sample_rate: int = 16000
    ):
        self.chunk_size = chunk_size
        self.sample_rate = sample_rate
        self.chunk_duration_ms = (chunk_size / sample_rate) * 1000.0  # 4.0 ms

    def profile(
        self,
        audio_stream_path: str,
        num_frames: int = 2500,
        warmup_frames: int = 50
    ) -> Dict[str, Any]:
        """
        Profiles the real-time audio pipeline over continuous frames.
        """
        if not os.path.exists(audio_stream_path):
            raise FileNotFoundError(f"Audio stream not found: {audio_stream_path}")

        stream = VirtualAudioStream(
            audio_source=audio_stream_path,
            sample_rate=self.sample_rate,
            chunk_size=self.chunk_size,
            real_time_pace=False
        )

        ring_buffer = LockFreeRingBuffer(
            capacity_chunks=512,
            chunk_size=self.chunk_size,
            hop_size=self.chunk_size,
            num_channels=4
        )

        executor = CausalPipelineExecutor(
            sample_rate=self.sample_rate,
            chunk_size=self.chunk_size,
            hop_size=32
        )

        # Pre-fill buffer with initial chunks
        for _ in range(16):
            chunk = stream.read_chunk()
            ring_buffer.push(chunk)

        # Warmup
        for _ in range(warmup_frames):
            c = ring_buffer.pop()
            if c is not None:
                executor.process_frame(c)
            chunk = stream.read_chunk()
            ring_buffer.push(chunk)

        t_read_list: List[float] = []
        t_bf_list: List[float] = []
        t_dccrn_list: List[float] = []
        t_dsp_list: List[float] = []
        t_total_list: List[float] = []

        timers = {}

        for frame_idx in range(num_frames):
            # Ingest fresh chunk from mock hardware stream
            fresh_chunk = stream.read_chunk()
            ring_buffer.push(fresh_chunk)

            # 1. Measure T_read
            t_start = time.perf_counter_ns()
            c = ring_buffer.pop()
            t_read = time.perf_counter_ns() - t_start

            if c is None:
                continue

            # 2. Process frame (T_beamform, T_dccrn, T_dsp)
            out_chunk, meta = executor.process_frame(c, timers=timers)
            t_total = time.perf_counter_ns() - t_start

            # Convert nanoseconds to milliseconds
            t_read_list.append(t_read / 1e6)
            t_bf_list.append(timers.get("beamform_ns", 0) / 1e6)
            t_dccrn_list.append(timers.get("dccrn_ns", 0) / 1e6)
            t_dsp_list.append(timers.get("dsp_ns", 0) / 1e6)
            t_total_list.append(t_total / 1e6)

        t_total_arr = np.array(t_total_list)
        t_read_arr = np.array(t_read_list)
        t_bf_arr = np.array(t_bf_list)
        t_dccrn_arr = np.array(t_dccrn_list)
        t_dsp_arr = np.array(t_dsp_list)

        mean_total = float(np.mean(t_total_arr))
        p95_total = float(np.percentile(t_total_arr, 95))
        p99_total = float(np.percentile(t_total_arr, 99))
        max_total = float(np.max(t_total_arr))

        rtf = mean_total / self.chunk_duration_ms
        rtf_p95 = p95_total / self.chunk_duration_ms

        report = {
            "num_frames_evaluated": len(t_total_arr),
            "chunk_duration_ms": self.chunk_duration_ms,
            "mean_read_ms": round(float(np.mean(t_read_arr)), 3),
            "mean_beamform_ms": round(float(np.mean(t_bf_arr)), 3),
            "mean_dccrn_ms": round(float(np.mean(t_dccrn_arr)), 3),
            "mean_dsp_ms": round(float(np.mean(t_dsp_arr)), 3),
            "mean_roundtrip_latency_ms": round(mean_total, 3),
            "p95_roundtrip_latency_ms": round(p95_total, 3),
            "p99_roundtrip_latency_ms": round(p99_total, 3),
            "max_roundtrip_latency_ms": round(max_total, 3),
            "rtf_mean": round(rtf, 3),
            "rtf_p95": round(rtf_p95, 3),
            "overruns": ring_buffer.overruns,
            "underruns": ring_buffer.underruns,
            "rtf_threshold_passed": bool(rtf <= 0.40),
            "latency_budget_passed": bool(mean_total <= 10.0 and max_total < 15.0),
            "buffer_health_passed": bool(ring_buffer.overruns == 0 and ring_buffer.underruns == 0)
        }
        executor.close()
        return report


def main():
    parser = argparse.ArgumentParser(description="Precision Real-Time Engine Latency Profiler")
    parser.add_argument("--stream", type=str, default=os.path.join("data", "synthetic", "test_stream_4ch.wav"))
    parser.add_argument("--frames", type=int, default=2500)
    args = parser.parse_args()

    profiler = EngineProfiler()
    print(f"=== Profiling Real-Time Audio Engine on {args.stream} ===")
    print(f"Evaluating {args.frames} continuous frames (Chunk: 64 samples = 4.0 ms)...")

    report = profiler.profile(args.stream, num_frames=args.frames)

    print("\n--- Latency Breakdown (per 4.0 ms chunk) ---")
    print(f"  T_read (Ring Buffer):       {report['mean_read_ms']} ms")
    print(f"  T_beamform (Spatial MVDR):  {report['mean_beamform_ms']} ms")
    print(f"  T_dccrn (INT8 Inference):   {report['mean_dccrn_ms']} ms")
    print(f"  T_dsp (EQ, Notch, Limiter): {report['mean_dsp_ms']} ms")
    print(f"  T_total (Mean Round-Trip):  {report['mean_roundtrip_latency_ms']} ms (Target <= 10.0 ms) -> {'PASSED' if report['latency_budget_passed'] else 'FAILED'}")
    print(f"  P95 Latency:                {report['p95_roundtrip_latency_ms']} ms")
    print(f"  P99 Latency:                {report['p99_roundtrip_latency_ms']} ms")
    print(f"  Max Latency:                {report['max_roundtrip_latency_ms']} ms (Target < 15.0 ms)")
    print(f"\n--- Real-Time Factor (RTF) ---")
    print(f"  RTF Mean:                   {report['rtf_mean']} (Target <= 0.40) -> {'PASSED' if report['rtf_threshold_passed'] else 'FAILED'}")
    print(f"  RTF P95:                    {report['rtf_p95']}")
    print(f"\n--- Buffer Health ---")
    print(f"  Overruns:                   {report['overruns']}")
    print(f"  Underruns:                  {report['underruns']} -> {'PASSED' if report['buffer_health_passed'] else 'FAILED'}")


if __name__ == "__main__":
    main()
