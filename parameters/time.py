"""Equivalente a parameters.Time (Vienna 5G SL Simulator)."""
import numpy as np

class Time:
    def __init__(self):
        self.numberOfChunks = 1
        self.slotDuration = 1e-3
        self.slotsPerChunk = 10
        self.timeBetweenChunksInSlots = 50
        self.feedbackDelay = 3

    @property
    def nSlotsTotal(self) -> int:
        return self.numberOfChunks * self.slotsPerChunk

    def generate_time_matrix(self) -> np.ndarray:
        time_between_chunks = self.slotDuration * self.timeBetweenChunksInSlots
        tmp_time_matrix = np.repeat(
            (np.arange(self.numberOfChunks) * (time_between_chunks + self.slotDuration * self.slotsPerChunk))[:, np.newaxis],
            self.slotsPerChunk, axis=1
        )
        time_matrix = tmp_time_matrix + np.tile(
            np.arange(self.slotsPerChunk) * self.slotDuration,
            (self.numberOfChunks, 1)
        )
        return time_matrix

    def check_parameters(self) -> None:
        if self.numberOfChunks <= 0:
            raise ValueError('At least one chunk has to be simulated.')
        if self.slotsPerChunk <= 0:
            raise ValueError('At least one slot per chunk has to be simulated.')
        if self.slotDuration <= 0:
            raise ValueError('The duration of a slot has to be strictly positive.')
        if self.feedbackDelay <= 0:
            raise ValueError('Feedback Delay must be > 0 at the moment.')