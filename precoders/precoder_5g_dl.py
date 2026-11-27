"""Equivalente a precoders.Precoder5GDL."""
import numpy as np
from .precoder import Precoder

class Precoder5GDL(Precoder):
    def __init__(self):
        self.supported_configs = [[4, 1], [6, 1], [2, 2], [3, 2]]
        self.basic_codebooks = {}
        self.codebooks = {}
        
        self.basic_codebooks[1] = [np.array([[1]])]
        self.basic_codebooks[2] = self._calculate_basic_codebooks()
        
        for n1, n2 in self.supported_configs:
            self.codebooks[(n1, n2)] = self._calculate_codebook_single_polarized(n1, n2)

    def get_codebook(self, antennas):
        if len(antennas) == 1:
            ant = antennas[0]
            if ant.nTX <= 2:
                return self.basic_codebooks[ant.nTX]
            return self.codebooks[(ant.N1, ant.N2)]
        else:
            n_tx_sum = sum([a.nTX for a in antennas])
            if n_tx_sum <= 2:
                return self.basic_codebooks[n_tx_sum]
            return self.codebooks.get((n_tx_sum, 1), self.codebooks[(sum([a.nTX for a in antennas]), 1)])

    def calculate_precoder(self, assigned_rbs, n_layer, antennas, feedback, i_antenna):
        precoder = [{'W': []} for _ in range(len(assigned_rbs))]
        for i_rb in range(len(assigned_rbs)):
            pmi = feedback.PMI[assigned_rbs[i_rb]]
            cbook = self.get_codebook(antennas)
            bs_precoder = cbook[n_layer[i_rb] - 1][:, :, pmi]
            precoder[i_rb]['W'] = self.get_das_antenna_precoder(antennas, i_antenna, bs_precoder)
        return precoder

    def _calculate_basic_codebooks(self):
        p1 = np.zeros((2, 1, 4), dtype=complex)
        p1[:, :, 0] = 1/np.sqrt(2) * np.array([[1], [1]])
        p1[:, :, 1] = 1/np.sqrt(2) * np.array([[1], [1j]])
        p1[:, :, 2] = 1/np.sqrt(2) * np.array([[1], [-1]])
        p1[:, :, 3] = 1/np.sqrt(2) * np.array([[1], [-1j]])
        
        p2 = np.zeros((2, 2, 2), dtype=complex)
        p2[:, :, 0] = 1/2 * np.array([[1, 1], [1, -1]])
        p2[:, :, 1] = 1/2 * np.array([[1, 1], [1j, -1j]])
        return [p1, p2]

    def _calculate_codebook_single_polarized(self, n1, n2):
        o1 = 4
        o2 = 4 if n2 > 1 else 1
        p = n1 * n2
        
        mapping = self._get_mapping(n1, n2, o1, o2)
        
        u = lambda m: np.exp(2j * np.pi * m / (o2 * n2) * np.arange(n2))
        v = lambda l, m: np.kron(np.exp(2j * np.pi * l / (o1 * n1) * np.arange(n1)), u(m)).T
        v_tilda = lambda l, m: np.kron(np.exp(4j * np.pi * l / (o1 * n1) * np.arange(n1 // 2)), u(m)).T
        theta = lambda p_idx: np.exp(1j * np.pi * p_idx / 4)
        
        codebook = {}
        
        # 1 Layer
        index = 0
        cb1 = np.zeros((p, 1, n1*o1*n2*o2), dtype=complex)
        for i12 in range(n2 * o2):
            for i11 in range(n1 * o1):
                vlm = v(i11, i12)
                cb1[:, :, index] = 1/np.sqrt(p) * vlm.reshape(-1, 1)
                index += 1
        codebook[0] = cb1
        
        # 2 Layers
        index = 0
        n_precoders = (len(mapping[0]) - 1) * n1 * o1 * n2 * o2
        cb2 = np.zeros((p, 2, n_precoders), dtype=complex)
        for i13 in range(1, len(mapping[0])):
            k1, k2 = mapping[0][i13]
            for i12 in range(n2 * o2):
                for i11 in range(n1 * o1):
                    vlm = v(i11, i12)
                    vlm_prim = v(i11 + k1, i12 + k2)
                    cb2[:, :, index] = 1/np.sqrt(2 * p) * np.column_stack((vlm, vlm_prim))
                    index += 1
        codebook[1] = cb2
        
        # 3 Layers
        index = 0
        cb3 = np.zeros((p, 3, n1*o1*n2*o2), dtype=complex)
        for i13 in [0]:
            for i12 in range(n2 * o2):
                for i11 in range(n1 * o1):
                    vlm_tilda = v_tilda(i11, i12)
                    vlm_tilda_hat = v_tilda(i11 + o1, i12 + o2)
                    thetap = theta(0)
                    m1 = 1/np.sqrt(3 * p) * vlm_tilda
                    m2 = 1/np.sqrt(3 * p) * vlm_tilda_hat
                    m3 = 1/np.sqrt(3 * p) * (thetap * vlm_tilda)
                    cb3[:, :, index] = np.column_stack((m1, m2, m3))
                    index += 1
        codebook[2] = cb3
        
        # 4 Layers
        index = 0
        cb4 = np.zeros((p, 4, (n1*o1//2)*n2*o2), dtype=complex)
        thetap = theta(0)
        for i13 in [0]:
            for i12 in range(n2 * o2):
                for i11 in range(n1 * o1 // 2):
                    vlm_tilda = v_tilda(i11, i12)
                    vlm_tilda_hat = v_tilda(i11 + o1, i12 + o2)
                    m1 = 1/np.sqrt(4 * p) * vlm_tilda
                    m2 = 1/np.sqrt(4 * p) * vlm_tilda
                    m3 = 1/np.sqrt(4 * p) * vlm_tilda_hat
                    m4 = 1/np.sqrt(4 * p) * vlm_tilda_hat
                    cb4[:, :, index] = np.column_stack((m1, m2, m3, m4))
                    index += 1
        codebook[3] = cb4
        
        return [codebook[i] for i in range(4)]

    def _get_mapping(self, n1, n2, o1, o2):
        mapping_1 = {}
        if n1 > n2 and n2 > 1:
            mapping_1 = {0: [0, 0], 1: [o1, 0], 2: [0, o2], 3: [2 * o1, 0]}
        elif n1 == n2:
            mapping_1 = {0: [0, 0], 1: [o1, 0], 2: [0, o2], 3: [o1, o2]}
        elif n1 == 2 and n2 == 1:
            mapping_1 = {0: [0, 0], 1: [o1, 0]}
        else:
            mapping_1 = {0: [0, 0], 1: [o1, 0], 2: [2 * o1, 0], 3: [3 * o1, 0]}
            
        mapping_2 = {}
        if n1 == 2 and n2 == 1:
            mapping_2 = {0: [o1, 0]}
        elif n1 == 4 and n2 == 1:
            mapping_2 = {0: [o1, 0], 1: [2 * o1, 0], 2: [3 * o1, 0]}
        elif n1 == 6 and n2 == 1:
            mapping_2 = {0: [o1, 0], 1: [2 * o1, 0], 2: [3 * o1, 0], 3: [4 * o1, 0]}
        elif n1 == 2 and n2 == 2:
            mapping_2 = {0: [o1, 0], 1: [0, o2], 2: [o1, o2]}
        elif n1 == 3 and n2 == 2:
            mapping_2 = {0: [o1, 0], 1: [0, o2], 2: [o1, o2], 3: [2 * o1, 0]}
            
        return [mapping_1, mapping_2]