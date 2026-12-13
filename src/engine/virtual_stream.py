import time
import threading
from typing import Optional, Callable
import numpy as np
import soundfile as sf


class VirtualAudioStream:
    """
    Virtual Audio Stream Mock for Project SANATAN KALKI - Phase 5.
    Mocks physical ALSA / I2S ReSpeaker 4-channel microphone capture.
    Ingests 4-channel audio and feeds it to an audio callback or consumer
    at real-world sample clock rates (16,000 samples/sec, 64 samples per 4.0 ms).
    """

    def __init__(
        self,
        audio_source: str,
        sample_rate: int = 16000,
        chunk_size: int = 64,
        real_time_pace: bool = True
    ):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.chunk_duration_sec = chunk_size / sample_rate  # 0.004 s = 4.0 ms
        self.real_time_pace = real_time_pace

        # Load 4-channel audio
        audio, sr = sf.read(audio_source, dtype='float32')
        if audio.ndim == 1:
            # Broadcast to 4 channels if mono
            audio = np.tile(audio[:, np.newaxis], (1, 4))
        elif audio.shape[1] != 4 and audio.shape[0] == 4:
            audio = audio.T

        self.audio_data = audio
        self.total_samples = audio.shape[0]
        self.read_pos = 0

        self.running = False
        self.thread: Optional[threading.Thread] = None

    def read_chunk(self) -> Optional[np.ndarray]:
        """
        Reads the next 64-sample 4-channel chunk (64, 4).
        Loops continuously if end of stream is reached.
        """
        if self.total_samples < self.chunk_size:
            return np.zeros((self.chunk_size, 4), dtype=np.float32)

        start = self.read_pos
        end = start + self.chunk_size

        if end <= self.total_samples:
            chunk = self.audio_data[start:end, :]
            self.read_pos = end if end < self.total_samples else 0
        else:
            part1 = self.audio_data[start:, :]
            rem = self.chunk_size - part1.shape[0]
            part2 = self.audio_data[:rem, :]
            chunk = np.vstack([part1, part2])
            self.read_pos = rem

        return chunk

    def start_streaming(self, callback: Callable[[np.ndarray], None]):
        """Starts background streaming thread feeding chunks to the callback."""
        self.running = True
        self.thread = threading.Thread(target=self._stream_loop, args=(callback,), daemon=True)
        self.thread.start()

    def _stream_loop(self, callback: Callable[[np.ndarray], None]):
        next_time = time.perf_counter()
        while self.running:
            chunk = self.read_chunk()
            callback(chunk)

            if self.real_time_pace:
                next_time += self.chunk_duration_sec
                sleep_dur = next_time - time.perf_counter()
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
            else:
                # Yield control for high-speed simulation
                time.sleep(0)

    def stop(self):
        """Stops streaming thread."""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
