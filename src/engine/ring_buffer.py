import numpy as np
from typing import Optional, Tuple


class LockFreeRingBuffer:
    """
    Lock-Free Circular Ring Buffer for Project SANATAN KALKI - Phase 5.
    Decouples real-time audio capture callback from neural DSP workers.

    Real-time performance constraints:
      - Chunk size: 64 samples (4.0 ms at 16 kHz)
      - Hop size: 32 samples (2.0 ms overlap)
      - Channels: 4 channels (spatial array)
      - Zero dynamic memory allocations (malloc) in push/pop hot loops.
      - Tracks overruns and underruns.
    """

    def __init__(
        self,
        capacity_chunks: int = 256,
        chunk_size: int = 64,
        hop_size: int = 32,
        num_channels: int = 4
    ):
        self.chunk_size = chunk_size
        self.hop_size = hop_size
        self.num_channels = num_channels
        self.capacity_samples = capacity_chunks * chunk_size

        # Pre-allocated circular storage (Zero malloc during streaming)
        self.buffer = np.zeros((self.capacity_samples, num_channels), dtype=np.float32)

        # Pre-allocated output pop buffer
        self._output_chunk = np.zeros((chunk_size, num_channels), dtype=np.float32)

        # Head and tail pointers (samples)
        self.write_idx = 0
        self.read_idx = 0

        # Health telemetry
        self.overruns = 0
        self.underruns = 0
        self.total_pushed_chunks = 0
        self.total_popped_chunks = 0

    def available_read(self) -> int:
        """Returns number of available unread samples in the ring buffer."""
        return (self.write_idx - self.read_idx) % self.capacity_samples

    def available_write(self) -> int:
        """Returns remaining sample write capacity before an overrun occurs."""
        return self.capacity_samples - 1 - self.available_read()

    def push(self, chunk: np.ndarray) -> bool:
        """
        Pushes a 4-channel chunk (64, 4) into the circular ring buffer.
        Zero dynamic memory allocations.
        Returns:
          True if successfully pushed, False if an overrun occurred.
        """
        n_samples = chunk.shape[0]
        if self.available_write() < n_samples:
            # Overrun condition: buffer full
            self.overruns += 1
            return False

        w = self.write_idx
        end_w = w + n_samples

        if end_w <= self.capacity_samples:
            self.buffer[w:end_w, :] = chunk
        else:
            first_part = self.capacity_samples - w
            self.buffer[w:, :] = chunk[:first_part, :]
            self.buffer[:n_samples - first_part, :] = chunk[first_part:, :]

        self.write_idx = (self.write_idx + n_samples) % self.capacity_samples
        self.total_pushed_chunks += 1
        return True

    def pop(self, advance_samples: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Pops a 64-sample chunk from the ring buffer and advances read index by hop_size (or advance_samples).
        Provides overlap for continuous causal STFT synthesis without frame drops.
        Zero dynamic allocations: re-uses pre-allocated self._output_chunk.
        Returns:
          chunk of shape (64, 4), or None if underrun.
        """
        if self.available_read() < self.chunk_size:
            # Underrun condition: insufficient samples
            self.underruns += 1
            return None

        r = self.read_idx
        end_r = r + self.chunk_size

        if end_r <= self.capacity_samples:
            self._output_chunk[:, :] = self.buffer[r:end_r, :]
        else:
            first_part = self.capacity_samples - r
            self._output_chunk[:first_part, :] = self.buffer[r:, :]
            self._output_chunk[first_part:, :] = self.buffer[:self.chunk_size - first_part, :]

        # Advance by advance_samples or default hop_size
        adv = self.hop_size if advance_samples is None else advance_samples
        self.read_idx = (self.read_idx + adv) % self.capacity_samples
        self.total_popped_chunks += 1
        return self._output_chunk

    def reset(self):
        """Resets pointers and diagnostics."""
        self.write_idx = 0
        self.read_idx = 0
        self.overruns = 0
        self.underruns = 0
        self.total_pushed_chunks = 0
        self.total_popped_chunks = 0
