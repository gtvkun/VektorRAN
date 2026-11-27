"""Equivalente a precoders.PrecoderKronecker."""
import numpy as np
from .precoder import Precoder

class PrecoderKronecker(Precoder):
    def __init__(self, beta, max_layer, horizontal_oversampling, vertical_oversampling, base_stations):
        self.max_layer = max_layer
        self.beta = beta
        self.horizontal_oversampling = horizontal_oversampling
        self.vertical_oversampling = vertical_oversampling
        
        antenna_list = [ant for bs in base_stations for ant in bs.antennaList]
        
        if antenna_list:
            n_base_stations = len(base_stations)
            max_ntx_per_bs = [sum([ant.nTX for ant in bs.antennaList]) for bs in base_stations]
            cb_size_rows = max(max_ntx_per_bs)
            
            n1_n2_pairs = set((ant.N1, ant.N2) for ant in antenna_list)
            max_n2 = max([pair[1] for pair in n1_n2_pairs])
            
            self.codebooks = [[None for _ in range(max_n2)] for _ in range(cb_size_rows)]
            
            for n1, n2 in n1_n2_pairs:
                self.codebooks[n1 - 1][n2 - 1] = self._calc_codebook(n1, n2)
                
            for i_tx in range(1, cb_size_rows + 1):
                self.codebooks[i_tx - 1][0] = self._calc_codebook(i_tx, 1)

    def get_codebook(self, antennas):
        if len(antennas) == 1:
            ant = antennas[0]
            if ant.nTX == 1:
                return [np.array([[1]])]
            return self.codebooks[ant.N1 - 1][ant.N2 - 1]
        else:
            n_tx = sum([ant.nTX for ant in antennas])
            return self.codebooks[n_tx - 1][0]

    def _calc_codebook(self, n1, n2):
        n_h_words = self.horizontal_oversampling * n1
        n_v_words = self.vertical_oversampling * n2
        words = self._generate_codewords(n1, n2, n_h_words, n_v_words, self.beta)
        
        codebook = [None] * self.max_layer
        for n_layers in range(1, self.max_layer + 1):
            codebook[n_layers - 1] = self._generate_codebook(words, n_layers, n1, n2, self.horizontal_oversampling, self.vertical_oversampling)
        return codebook

    def _generate_codewords(self, n1, n2, n_h_words, n_v_words, beta):
        cv = lambda m: 1/np.sqrt(n2) * np.exp(2j * np.pi * m * np.arange(n2) / (beta * n_v_words)).reshape(-1, 1)
        ch = lambda n: 1/np.sqrt(n1) * np.exp(2j * np.pi * n * np.arange(n1) / n_h_words).reshape(-1, 1)
        
        c = np.zeros((n1 * n2, n_h_words * n_v_words), dtype=complex)
        for m in range(n_v_words):
            for n in range(n_h_words):
                c[:, n_h_words * m + n] = np.kron(cv(m), ch(n)).flatten()
        return c

    def _generate_codebook(self, codewords, n_layers, n1, n2, o1, o2):
        n_tx, n_codewords = codewords.shape
        n_precoder = n_codewords // n_layers
        n_h_words = o1 * n1
        n_v_words = o2 * n2
        
        codebook = np.zeros((n_tx, n_layers, n_precoder), dtype=complex)
        distance = min(o1, self.beta * o2) + 1
        
        for i in range(n_precoder):
            mask = (i + 1) * np.ones(n_layers, dtype=int)
            mask[1:] += distance * np.arange(1, n_layers)
            mask = (mask - 1) % (n_h_words * n_v_words)
            codebook[:, :, i] = codewords[:, mask] / np.sqrt(n_layers)
        return codebook

    def calculate_precoder(self, assigned_rbs, n_layer, antennas, feedback, i_antenna):
        precoder = [{'W': []} for _ in range(len(assigned_rbs))]
        for i_rb in range(len(assigned_rbs)):
            pmi = feedback.PMI[assigned_rbs[i_rb]]
            cbook = self.get_codebook(antennas)
            bs_precoder = cbook[n_layer[i_rb] - 1][:, :, pmi]
            precoder[i_rb]['W'] = self.get_das_antenna_precoder(antennas, i_antenna, bs_precoder)
        return precoder