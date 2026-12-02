"""Equivalente a linkQualityModel.InterNumerologyInterference (Vienna 5G SL Simulator).

Calcula e armazena fatores de interferência inter-numerologia (INI). O INI é
pré-calculado no início da simulação e passado ao LinkQualityModel.

Assume-se que ambas as numerologias têm o mesmo número de RBs em frequência
em toda a banda (usado para agregar o INI de subportadoras em RBs).

Baseado em: A. B. Kihero, M. S. J. Solaija, A. Yazar e H. Arslan,
"Inter-Numerology Interference Analysis for 5G and Beyond", IEEE Globecom
Workshops 2018, doi: 10.1109/GLOCOMW.2018.8644394.

NSN: narrow subcarrier numerology; WSN: wide subcarrier numerology.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.linalg import toeplitz

from ._stubs import HiddenHandle


def _colon(a, step, b):
    """Equivalente ao operador ``a:step:b`` do MATLAB (com tolerância de ponto flutuante)."""
    n = int(np.floor((b - a) / step + 1e-10)) + 1
    if n <= 0:
        return np.zeros(0)
    return a + step * np.arange(n)


class InterNumerologyInterference(HiddenHandle):
    """Fatores de INI pré-calculados."""

    def __init__(self, resourceGrid, numerologies, oversampling):
        """Constrói o objeto e calcula os fatores de INI.

        input:
            resourceGrid: parameters.resourceGrid.ResourceGrid
            numerologies: [nNum]lista de todas as numerologias da simulação
            oversampling: [1x1]double fator de sobreamostragem da FFT
        """
        # cache[fromNum][toNum] -> [nRBFreq x nRBFreq]double fatores de INI
        # (indexado diretamente pelo valor da numerologia, 0-based; no Vienna
        # era cache{i+1, j+1}). Entradas não calculadas são None.
        self.cache = None

        nRBFreq = resourceGrid.nRBFreq
        cp = resourceGrid.cpRatio

        numerologies = sorted(set(np.atleast_1d(numerologies).tolist()))

        if len(numerologies) == 1:
            return

        pairs = list(combinations(numerologies, 2))
        nPairs = len(pairs)

        # MATLAB: cell(length(numerologies)) e cresce automaticamente se a
        # numerologia for maior que o tamanho; aqui dimensionamos pelo máximo
        size = max(len(numerologies), int(max(numerologies)) + 1)
        self.cache = [[None] * size for _ in range(size)]

        print(f"Calculating INI factors for {nPairs} numerology pair(s).")

        for num1, num2 in pairs:
            scs1 = resourceGrid.subcarrierSpacingHz(num1)
            scs2 = resourceGrid.subcarrierSpacingHz(num2)
            nCarriersPerRB1 = resourceGrid.nSubcarrierRb(num1)
            nCarriersPerRB2 = resourceGrid.nSubcarrierRb(num2)

            self.cache[num1][num2] = self.calculate_NSN_TO_WSN(
                nRBFreq, scs1, nCarriersPerRB1, scs2, nCarriersPerRB2, cp, oversampling)
            self.cache[num2][num1] = self.calculate_WSN_TO_NSN(
                nRBFreq, scs1, nCarriersPerRB1, scs2, nCarriersPerRB2, cp, oversampling)

    def get_factors(self, fromNum, toNum):
        """Matriz [nRBFreq x nRBFreq] de fatores de INI de fromNum para toNum."""
        return self.cache[int(fromNum)][int(toNum)]

    # ------------------------------------------------------------------
    @staticmethod
    def calculate_WSN_TO_NSN(nRBFreq, scs1, nCarriersPerRB1, scs2, nCarriersPerRB2, cp, oversampling):
        """Fatores de INI da numerologia larga (WSN) para a estreita (NSN).

        output:
            A_WSN_TO_NSN: [nRBFreq x nRBFreq]double
        """
        InterNumerologyInterference.check_subcarrier_spacing_configuration(scs1, scs2)

        nCarrier1 = nRBFreq * nCarriersPerRB1  # N
        nCarrier2 = nRBFreq * nCarriersPerRB2  # M

        n1 = 1 / nRBFreq  # eta_1
        n2 = 1 - n1       # eta_2
        Q = scs2 / scs1

        nRows = int(round(nCarrier1 * n1))
        nCols = int(round(nCarrier2 * n2))
        PSI = np.zeros((nRows, nCols))

        # INI de WSN para NSN
        k = _colon(0, Q, n2 * nCarrier1 - 1)  # apenas múltiplos de Q
        for v in range(int(np.floor(n1 * nCarrier1 - 1 + 1e-10)) + 1):
            PSI[v, :] = ((np.abs(np.sin(np.pi / Q * (1 + (1 - Q) * cp) * (k - v))) ** 2
                          + (Q - 1) * np.abs(np.sin(np.pi / Q * (1 + cp) * (k - v))) ** 2)
                         / np.abs(np.sin(np.pi / oversampling / nCarrier1 * (k - v + n1 * nCarrier1))) ** 2)

        # bloco -> soma sobre as subportadoras (reshape column-major)
        block = PSI.reshape(nRows, int(round(nCarriersPerRB2)), -1, order="F")
        A = block.sum(axis=(0, 1)) / nCarrier1 / nCarrier2 / oversampling ** 2
        # simetria: matriz de Toeplitz
        return toeplitz(np.concatenate(([0.0], A)))

    @staticmethod
    def calculate_NSN_TO_WSN(nRBFreq, scs1, nCarriersPerRB1, scs2, nCarriersPerRB2, cp, oversampling):
        """Fatores de INI da numerologia estreita (NSN) para a larga (WSN).

        output:
            A_NSN_TO_WSN: [nRBFreq x nRBFreq]double
        """
        InterNumerologyInterference.check_subcarrier_spacing_configuration(scs1, scs2)

        nCarrier1 = nRBFreq * nCarriersPerRB1  # N
        nCarrier2 = nRBFreq * nCarriersPerRB2  # M

        n2 = 1 / nRBFreq  # eta_2
        n1 = 1 - n2       # eta_1
        Q = scs2 / scs1

        nRows = int(round(nCarrier2 * n2))
        nCols = int(round(nCarrier1 * n1))
        PSI = np.zeros((nRows, nCols))

        k = _colon(0, 1, n1 * nCarrier1 - 1)
        for p in _colon(0, Q, n2 * nCarrier1 - 1):  # apenas múltiplos de Q
            PSI[int(round(p / Q)), :] = np.abs(
                np.sin(np.pi / Q * (k - p))
                / np.sin(np.pi / oversampling / nCarrier1 * (k - p - n1 * nCarrier1))) ** 2

        block = PSI.reshape(nRows, int(round(nCarriersPerRB1)), -1, order="F")
        A = block.sum(axis=(0, 1)) / nCarrier1 / nCarrier2 / oversampling ** 2

        # assumiu-se o último RB como de interesse: inverter por simetria
        A = A[::-1]
        return toeplitz(np.concatenate(([0.0], A)))

    @staticmethod
    def check_subcarrier_spacing_configuration(scs1, scs2):
        """Verifica se a combinação de espaçamentos de subportadora é válida."""
        if scs1 > scs2:
            raise ValueError("ini:invalidParameters - subcarrierspacing 1 must be smaller than subcarrierspacing 2")
        if scs1 == scs2:
            raise ValueError("ini:invalidParameters - INI can not be calculated for equal subcarrierspacings")
