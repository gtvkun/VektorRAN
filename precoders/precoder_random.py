"""Equivalente a precoders.PrecoderRandom."""
import numpy as np
from .precoder import Precoder

class PrecoderRandom(Precoder):
    def calculate_precoder(self, assigned_rbs, n_layer, antenna, feedback, i_antenna):
        return self.calculate_random_precoder(n_layer, antenna.nTX)

    @staticmethod
    def calculate_random_precoder(n_layer, n_tx):
        n_rb = len(n_layer)
        precoder = []
        for i_rb in range(n_rb):
            w = np.random.randn(n_tx, n_layer[i_rb]) + 1j * np.random.randn(n_tx, n_layer[i_rb])
            w = w / np.linalg.norm(w, 'fro')
            precoder.append({'W': w})
        return precoder