"""Equivalente a precoders.Precoder5GUL."""
import numpy as np
from .precoder import Precoder

class Precoder5GUL(Precoder):
    def __init__(self):
        self.codebook = [None] * 4

        # nTX = 1
        self.codebook[0] = [np.array([[1]])]

        # nTX = 2
        sub21 = np.zeros((2, 1, 6), dtype=complex)
        sub21[:, :, 0] = 1/np.sqrt(2) * np.array([[1], [0]])
        sub21[:, :, 1] = 1/np.sqrt(2) * np.array([[0], [1]])
        sub21[:, :, 2] = 1/np.sqrt(2) * np.array([[1], [1]])
        sub21[:, :, 3] = 1/np.sqrt(2) * np.array([[1], [-1]])
        sub21[:, :, 4] = 1/np.sqrt(2) * np.array([[1], [1j]])
        sub21[:, :, 5] = 1/np.sqrt(2) * np.array([[1], [-1j]])

        sub22 = np.zeros((2, 2, 3), dtype=complex)
        sub22[:, :, 0] = 1/np.sqrt(2) * np.array([[1, 0], [0, 1]])
        sub22[:, :, 1] = 1/2 * np.array([[1, 1], [1, -1]])
        sub22[:, :, 2] = 1/2 * np.array([[1, 1], [1j, -1j]])
        self.codebook[1] = [sub21, sub22]

        # nTX = 4
        # nLayer = 1
        sub41 = np.zeros((4, 1, 28), dtype=complex)
        sub41[:, :, 0] = 1/2 * np.array([[1], [0], [0], [0]])
        sub41[:, :, 1] = 1/2 * np.array([[0], [1], [0], [0]])
        sub41[:, :, 2] = 1/2 * np.array([[0], [0], [1], [0]])
        sub41[:, :, 3] = 1/2 * np.array([[0], [0], [0], [1]])
        sub41[:, :, 4] = 1/2 * np.array([[1], [0], [1], [0]])
        sub41[:, :, 5] = 1/2 * np.array([[1], [0], [-1], [0]])
        sub41[:, :, 6] = 1/2 * np.array([[1], [0], [1j], [0]])
        sub41[:, :, 7] = 1/2 * np.array([[1], [0], [-1j], [0]])
        sub41[:, :, 8] = 1/2 * np.array([[0], [1], [0], [1]])
        sub41[:, :, 9] = 1/2 * np.array([[0], [1], [0], [-1]])
        sub41[:, :, 10] = 1/2 * np.array([[0], [1], [0], [1j]])
        sub41[:, :, 11] = 1/2 * np.array([[0], [1], [0], [-1j]])
        sub41[:, :, 12] = 1/2 * np.array([[1], [1], [1], [1]])
        sub41[:, :, 13] = 1/2 * np.array([[1], [1], [1j], [1j]])
        sub41[:, :, 14] = 1/2 * np.array([[1], [1], [-1], [-1]])
        sub41[:, :, 15] = 1/2 * np.array([[1], [1], [-1j], [-1j]])
        sub41[:, :, 16] = 1/2 * np.array([[1], [1j], [1], [1j]])
        sub41[:, :, 17] = 1/2 * np.array([[1], [1j], [1j], [-1]])
        sub41[:, :, 18] = 1/2 * np.array([[1], [1j], [-1], [-1j]]) # Corrigido do original que pulava pro 29
        sub41[:, :, 19] = 1/2 * np.array([[1], [1j], [-1j], [1]])
        sub41[:, :, 20] = 1/2 * np.array([[1], [-1], [1], [-1]])
        sub41[:, :, 21] = 1/2 * np.array([[1], [-1], [1j], [-1j]])
        sub41[:, :, 22] = 1/2 * np.array([[1], [-1], [-1], [1]])
        sub41[:, :, 23] = 1/2 * np.array([[1], [-1], [-1j], [1j]])
        sub41[:, :, 24] = 1/2 * np.array([[1], [-1j], [1], [-1j]])
        sub41[:, :, 25] = 1/2 * np.array([[1], [-1j], [1j], [1]])
        sub41[:, :, 26] = 1/2 * np.array([[1], [-1j], [-1], [1j]])
        sub41[:, :, 27] = 1/2 * np.array([[1], [-1j], [-1j], [-1]])

        # nLayer = 2
        sub42 = np.zeros((4, 2, 22), dtype=complex)
        sub42[:, :, 0] = 1/2 * np.array([[1, 0], [0, 1], [0, 0], [0, 0]])
        sub42[:, :, 1] = 1/2 * np.array([[1, 0], [0, 0], [0, 1], [0, 0]])
        sub42[:, :, 2] = 1/2 * np.array([[1, 0], [0, 0], [0, 0], [0, 1]])
        sub42[:, :, 3] = 1/2 * np.array([[0, 0], [1, 0], [0, 1], [0, 0]])
        sub42[:, :, 4] = 1/2 * np.array([[0, 0], [1, 0], [0, 0], [0, 1]])
        sub42[:, :, 5] = 1/2 * np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
        sub42[:, :, 6] = 1/2 * np.array([[1, 0], [0, 1], [1, 0], [0, -1j]])
        sub42[:, :, 7] = 1/2 * np.array([[1, 0], [0, 1], [1, 0], [0, 1j]])
        sub42[:, :, 8] = 1/2 * np.array([[1, 0], [0, 1], [-1j, 0], [0, 1]])
        sub42[:, :, 9] = 1/2 * np.array([[1, 0], [0, 1], [-1j, 0], [0, -1]])
        sub42[:, :, 10] = 1/2 * np.array([[1, 0], [0, 1], [-1, 0], [0, -1j]])
        sub42[:, :, 11] = 1/2 * np.array([[1, 0], [0, 1], [-1, 0], [0, 1j]])
        sub42[:, :, 12] = 1/2 * np.array([[1, 0], [0, 1], [1j, 0], [0, 1]])
        sub42[:, :, 13] = 1/2 * np.array([[1, 0], [0, 1], [1j, 0], [0, -1]])
        sub42[:, :, 14] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [1, 1], [1, -1], [1, -1]])
        sub42[:, :, 15] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [1, 1], [1j, -1j], [1j, -1j]])
        sub42[:, :, 16] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [1j, 1j], [1, -1], [1j, -1j]])
        sub42[:, :, 17] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [1j, 1j], [1j, -1j], [-1, 1]])
        sub42[:, :, 18] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]])
        sub42[:, :, 19] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [-1, -1], [1j, -1j], [-1j, 1j]])
        sub42[:, :, 20] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [-1j, -1j], [1, -1], [-1j, 1j]])
        sub42[:, :, 21] = 1/(2*np.sqrt(2)) * np.array([[1, 1], [-1j, -1j], [1j, -1j], [1, -1]])

        # nLayer = 3
        sub43 = np.zeros((4, 3, 7), dtype=complex)
        sub43[:, :, 0] = 1/2 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
        sub43[:, :, 1] = 1/2 * np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]])
        sub43[:, :, 2] = 1/2 * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        sub43[:, :, 3] = 1/(2*np.sqrt(3)) * np.array([[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]])
        sub43[:, :, 4] = 1/(2*np.sqrt(3)) * np.array([[1, 1, 1], [1, -1, 1], [1j, 1j, -1j], [1j, -1j, -1j]])
        sub43[:, :, 5] = 1/(2*np.sqrt(3)) * np.array([[1, 1, 1], [-1, 1, -1], [1, 1, -1], [-1, 1, 1]])
        sub43[:, :, 6] = 1/(2*np.sqrt(3)) * np.array([[1, 1, 1], [-1, 1, -1], [1j, 1j, -1j], [-1j, 1j, 1j]])

        # nLayer = 4
        sub44 = np.zeros((4, 4, 5), dtype=complex)
        sub44[:, :, 0] = 1/2 * np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        sub44[:, :, 1] = 1/(2*np.sqrt(2)) * np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1]])
        sub44[:, :, 2] = 1/(2*np.sqrt(2)) * np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1j, -1j, 0, 0], [0, 0, 1j, -1j]])
        sub44[:, :, 3] = 1/4 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
        sub44[:, :, 4] = 1/4 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1j, 1j, -1j, -1j], [1j, -1j, -1j, 1j]])

        self.codebook[3] = [sub41, sub42, sub43, sub44]

    def get_codebook(self, user):
        return self.codebook[user.nTX - 1]

    def calculate_precoder(self, assigned_rbs, n_layer, user, feedback, _):
        precoder = [{'W': []} for _ in range(len(assigned_rbs))]
        temp_codebook = self.get_codebook(user)
        for i_rb in range(len(assigned_rbs)):
            pmi = feedback.PMI[assigned_rbs[i_rb]]
            precoder[i_rb]['W'] = temp_codebook[n_layer[i_rb] - 1][:, :, pmi]
        return precoder