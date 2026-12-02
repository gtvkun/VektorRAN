"""Equivalente a macroscopicPathlossModel.Cost231Indoor (Vienna 5G SL Simulator)."""
import numpy as np

from .pathloss_model import PathlossModel


class Cost231Indoor(PathlossModel):
    """Path loss indoor — 3GPP TR 25.952 V5.2.0 seção 5.1.1 (derivado do COST 231 Indoor).

    NOTE: a perda de penetração de parede não é considerada.
    Como no Vienna, esta classe não implementa get_pathloss (fica abstrata);
    a subclasse Indoor o implementa.
    """

    def __init__(self):
        self.L0 = 33
        self.n = 4
        self.Lw_i = np.array([3.4, 6.9])
        self.Lf = 18.3
        self.b = 0.46
        self.a = 0.62

    # parametrizações padrão — COST231 p. 178, tabela 4.7.2
    def set_default_open(self):
        self.L0 = 42
        self.n = 1.9
        self.Lw_i = np.array([3.4, 6.9])
        self.Lf = 18.3
        self.b = 0.46
        self.a = 0.22

    def set_default_large(self):
        self.L0 = 37.5
        self.n = 2
        self.Lw_i = np.array([3.4, 6.9])
        self.Lf = 18.3
        self.b = 0.46
        self.a = np.nan

    def set_default_corridor(self):
        self.L0 = 39.2
        self.n = 1.4
        self.Lw_i = np.array([3.4, 6.9])
        self.Lf = 18.3
        self.b = 0.46
        self.a = np.nan

    def set_default_dense(self, nFloors=None):
        """Ambiente denso.

        NOTE: no Vienna há o bug `if varagin == 0` (variável inexistente,
        sempre erro); aqui implementado o comportamento pretendido
        (nFloors padrão = 1).
        """
        if nFloors is None:
            nFloors = 1
        self.Lw_i = np.array([3.4, 6.9])
        self.Lf = 18.3
        self.b = 0.46

        if nFloors == 1:
            self.L0 = 33
            self.n = 4
            self.a = 0.62
        elif nFloors == 2:
            self.L0 = 21.9
            self.n = 5.2
            self.a = 0.62
        else:
            self.L0 = 44.9
            self.n = 5.4
            self.a = 2.8

    def set_parameters_one_slope_model(self, L0, n):
        """L0: path loss a 1 m em dB; n: índice de decaimento de potência."""
        self.L0 = L0
        self.n = n

    def set_parameters_linear_attenuation_model(self, a):
        """a: coeficiente de atenuação linear."""
        self.a = a

    def one_slope_model(self, d):
        """COST231 p. 176 Eq. 4.7.1."""
        return self.L0 + 10 * self.n * np.log10(np.asarray(d, dtype=float))

    def multi_wall_model(self, d, kw_i, kf):
        """COST231 p. 176 Eq. 4.7.2 (múltiplas paredes e andares).

        input:
            d:    [nLinks] distância
            kw_i: [nWallTypes x nLinks] número de paredes do tipo i atravessadas
            kf:   [nLinks] número de andares atravessados
        NOTE: no MATLAB `Lw_i * kw_i` é produto matricial [1 x nWallTypes]*[nWallTypes x nLinks];
        aqui Lw_i é achatado para 1D (no Vienna os setDefault* usam vetor coluna, o que daria erro).
        """
        d = np.asarray(d, dtype=float)
        kw_i = np.asarray(kw_i, dtype=float)
        kf = np.asarray(kf, dtype=float)
        Lfs = 10 * self.n * np.log10(d)
        return Lfs + self.L0 + np.ravel(self.Lw_i) @ kw_i + kf ** ((kf + 2) / (kf + 1) - self.b) * self.Lf

    def linear_attenuation_model(self, d):
        """COST231 p. 177 Eq. 4.7.3."""
        d = np.asarray(d, dtype=float)
        Lfs = self.n * 10 * np.log10(d)
        return Lfs + self.a * d
