"""Equivalente a precoders.PrecoderOlsmDl."""
import numpy as np
from .precoder import Precoder

class PrecoderOlsmDl(Precoder):
    def __init__(self):
        j = 1j
        # Matrizes W predefinidas
        self.w = [
            [[np.array([[1]]), np.array([[1]]), np.array([[1]]), np.array([[1]])]],
            [
                [np.array([[1], [1]])/np.sqrt(2), np.array([[1, 0], [0, 1]])/np.sqrt(2)],
                [np.array([[1], [1]])/np.sqrt(2), np.array([[1, 0], [0, 1]])/np.sqrt(2)],
                [np.array([[1], [1]])/np.sqrt(2), np.array([[1, 0], [0, 1]])/np.sqrt(2)],
                [np.array([[1], [1]])/np.sqrt(2), np.array([[1, 0], [0, 1]])/np.sqrt(2)]
            ],
            [],
            [
                [np.array([[1], [1], [1], [-1]])/2, np.array([[1, 1], [1, 1], [1, -1], [-1, 1]])/(2*np.sqrt(2)), np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]])/(2*np.sqrt(3)), np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]])/4],
                [np.array([[1], [1], [-1], [1]])/2, np.array([[1, -1], [1, 1], [-1, 1], [1, 1]])/(2*np.sqrt(2)), np.array([[1, 1, -1], [1, 1, 1], [-1, 1, 1], [1, -1, 1]])/(2*np.sqrt(3)), np.array([[1, -1, 1, 1], [1, 1, 1, -1], [-1, 1, 1, 1], [1, 1, -1, 1]])/4],
                [np.array([[1], [-1], [1], [1]])/2, np.array([[1, 1], [-1, 1], [1, 1], [1, -1]])/(2*np.sqrt(2)), np.array([[1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]])/(2*np.sqrt(3)), np.array([[1, -1, 1, 1], [1, 1, -1, 1], [1, 1, 1, -1], [-1, 1, 1, 1]])/4],
                [np.array([[1], [-1], [-1], [-1]])/2, np.array([[1, -1], [-1, 1], [-1, -1], [-1, -1]])/(2*np.sqrt(2)), np.array([[1, -1, -1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]])/(2*np.sqrt(3)), np.array([[1, -1, -1, -1], [-1, 1, -1, -1], [-1, -1, 1, -1], [-1, -1, -1, 1]])/4]
            ]
        ]
        
        self.d = [
            np.array([[1]]),
            np.array([[1, 0], [0, np.exp(-1j*2*np.pi/2)]]),
            np.diag([1, np.exp(-1j*2*np.pi/3), np.exp(-1j*4*np.pi/3)]),
            np.diag([1, np.exp(-1j*2*np.pi/4), np.exp(-1j*4*np.pi/4), np.exp(-1j*6*np.pi/4)])
        ]
        
        self.u = [
            np.array([[1]]),
            1/np.sqrt(2) * np.array([[1, 1], [1, np.exp(-1j*2*np.pi/2)]]),
            1/np.sqrt(3) * np.array([[1, 1, 1], [1, np.exp(-1j*2*np.pi/3), np.exp(-1j*4*np.pi/3)], [1, np.exp(-1j*4*np.pi/3), np.exp(-1j*8*np.pi/3)]]),
            1/2 * np.array([[1, 1, 1, 1], [1, np.exp(-1j*2*np.pi/4), np.exp(-1j*4*np.pi/4), np.exp(-1j*6*np.pi/4)], [1, np.exp(-1j*4*np.pi/4), np.exp(-1j*8*np.pi/4), np.exp(-1j*12*np.pi/4)], [1, np.exp(-1j*6*np.pi/4), np.exp(-1j*12*np.pi/4), np.exp(-1j*18*np.pi/4)]])
        ]
        
        self.codebook = [None] * 4
        self.codebook[0] = [np.array([[1]])]
        self.codebook[1] = [self.w[1][0][0], self.w[1][0][1] @ self.u[1]]
        self.codebook[3] = [
            self.w[3][0][0] @ self.u[0],
            self.w[3][0][1] @ self.u[1],
            self.w[3][0][2] @ self.u[2],
            self.w[3][0][3] @ self.u[3]
        ]

    def calculate_precoder(self, assigned_rbs, n_layer, antenna, feedback, _):
        precoder = [{'W': []} for _ in range(len(assigned_rbs))]
        for i_rb in range(len(assigned_rbs)):
            k = (feedback.PMI[assigned_rbs[i_rb]] % 4)
            d_pow = np.diag(np.diag(self.d[n_layer[i_rb] - 1]) ** feedback.PMI[assigned_rbs[i_rb]])
            precoder[i_rb]['W'] = self.w[antenna.nTX - 1][k][n_layer[i_rb] - 1] @ d_pow @ self.u[n_layer[i_rb] - 1]
        return precoder