"""Equivalente a precoders.PrecoderLTEDL."""
import numpy as np
from .precoder import Precoder

class PrecoderLTEDL(Precoder):
    def __init__(self):
        self.codebook = [None] * 4
        j = 1j

        # nTX = 1
        self.codebook[0] = [np.array([[1]])]

        # nTX = 2
        p1 = np.zeros((2, 1, 4), dtype=complex)
        p1[:, :, 0] = np.array([[1], [1]]) / np.sqrt(2)
        p1[:, :, 1] = np.array([[1], [-1]]) / np.sqrt(2)
        p1[:, :, 2] = np.array([[1], [j]]) / np.sqrt(2)
        p1[:, :, 3] = np.array([[1], [-j]]) / np.sqrt(2)
        
        p2 = np.zeros((2, 2, 3), dtype=complex)
        p2[:, :, 0] = np.array([[1, 0], [0, 1]]) / np.sqrt(2)
        p2[:, :, 1] = np.array([[1, 1], [1, -1]]) / 2
        p2[:, :, 2] = np.array([[1, 1], [j, -j]]) / 2
        self.codebook[1] = [p1, p2]

        # nTX = 4
        pp = (1 + j) / np.sqrt(2)
        pm = (1 - j) / np.sqrt(2)
        mp = (-1 + j) / np.sqrt(2)
        mm = (-1 - j) / np.sqrt(2)
        U = np.array([
            [1, -1, -1, -1, 1, mm, 1, mp, 1, -1, 1, 1, 1, 1, 1, 1],
            [1, -j, 1, j, 1, pm, 1, mp, -j, -j, 1, j, -1, -1, 1, 1],
            [1, 1, -1, 1, -j, j, -j, j, 1, -1, 1, -1, -1, 1, -1, 1],
            [1, j, 1, -j, pm, mm, mp, pp, 1, -j, -1, j, 1, -1, -1, 1]
        ]).T # Transposta para ficar 4x16 igual ao MATLAB

        s1 = np.array([1]*16) - 1
        s2 = np.array([[1]*16, [4, 2, 2, 2, 4, 4, 3, 3, 2, 4, 3, 3, 2, 3, 3, 2]]) - 1
        s3 = np.array([[1]*16, [2, 2, 2, 2, 2, 2, 3, 3, 2, 3, 2, 3, 2, 2, 2, 2], [4, 3, 3, 3, 4, 4, 4, 4, 4, 4, 3, 4, 3, 3, 3, 3]]) - 1
        s4 = np.array([[1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1], [2, 2, 2, 2, 2, 2, 3, 3, 2, 2, 3, 3, 2, 3, 2, 2], [3, 3, 1, 1, 3, 3, 2, 2, 3, 3, 2, 2, 3, 2, 1, 3], [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]]) - 1

        p1 = np.zeros((4, 1, 16), dtype=complex)
        p2 = np.zeros((4, 2, 16), dtype=complex)
        p3 = np.zeros((4, 3, 16), dtype=complex)
        p4 = np.zeros((4, 4, 16), dtype=complex)

        for i in range(16):
            u = U[:, i].reshape(-1, 1)
            W = np.eye(4) - 2 * (u @ u.conj().T) / (u.conj().T @ u)
            p1[:, :, i] = W[:, s1[i]]
            p2[:, :, i] = W[:, s2[:, i]] / np.sqrt(2)
            p3[:, :, i] = W[:, s3[:, i]] / np.sqrt(3)
            p4[:, :, i] = W[:, s4[:, i]] / 2
            
        self.codebook[3] = [p1, p2, p3, p4]

    def get_codebook(self, antenna):
        n_tx = sum([ant.nTX for ant in antenna])
        return self.codebook[n_tx - 1]

    def calculate_precoder(self, assigned_rbs, n_layer, antennas, feedback, i_antenna):
        precoder = [{'W': []} for _ in range(len(assigned_rbs))]
        for i_rb in range(len(assigned_rbs)):
            pmi = feedback.PMI[assigned_rbs[i_rb]]
            n_tx = sum([ant.nTX for ant in antennas])
            bs_precoder = self.codebook[n_tx - 1][n_layer[i_rb] - 1][:, :, pmi]
            precoder[i_rb]['W'] = self.get_das_antenna_precoder(antennas, i_antenna, bs_precoder)
        return precoder