"""Equivalente a linkQualityModel/exampleINI.m (Vienna 5G SL Simulator).

Usa InterNumerologyInterference para calcular a INI entre dois sistemas
OFDM e plota os resultados.
"""
from __future__ import annotations

import numpy as np

from parameters.resource_grid.lte import LTE

from .inter_numerology_interference import InterNumerologyInterference


def example_ini(showPlot: bool = True):
    numerologies = [0, 1]
    resourceGrid = LTE(20e6, 1e-3)
    resourceGrid.cpRatio = 1 / 16
    oversampling = 1
    iniCalc = InterNumerologyInterference(resourceGrid, numerologies, oversampling)

    nRB = resourceGrid.nRBFreq
    scs1 = resourceGrid.subcarrierSpacingHz(numerologies[0])
    nCarriersPerRB1 = resourceGrid.nSubcarrierRb(numerologies[0])
    scs2 = resourceGrid.subcarrierSpacingHz(numerologies[1])
    nCarriersPerRB2 = resourceGrid.nSubcarrierRb(numerologies[1])
    cp = resourceGrid.cpRatio

    A_NSN_TO_WSN = iniCalc.calculate_NSN_TO_WSN(nRB, scs1, nCarriersPerRB1, scs2, nCarriersPerRB2, cp, oversampling)
    A_WSN_TO_NSN = iniCalc.calculate_WSN_TO_NSN(nRB, scs1, nCarriersPerRB1, scs2, nCarriersPerRB2, cp, oversampling)

    # espectro dividido ao meio entre as numerologias
    blocks = np.arange(1, nRB + 1)
    half = nRB // 2
    powerNSN = np.concatenate([np.ones(half), np.zeros(nRB - half)]) / nCarriersPerRB1
    powerWSN = np.concatenate([np.zeros(half), np.ones(nRB - half)]) / nCarriersPerRB2

    INI_NSN = A_WSN_TO_NSN @ powerWSN
    INI_WSN = A_NSN_TO_WSN @ powerNSN

    INI_NSN = INI_NSN[powerNSN != 0]
    INI_WSN = INI_WSN[powerWSN != 0]

    maxVal = max(INI_NSN.max(), INI_WSN.max()) * 1.1

    if showPlot:
        import matplotlib.pyplot as plt
        fig = plt.figure("INI Calculator Example")
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.bar(blocks[powerNSN != 0], INI_NSN)
        ax1.set_title("INI Power Numerology 0")
        ax1.set_xlabel("RB index")
        ax1.set_ylabel("P_I")
        ax1.set_ylim(0, maxVal)
        ax1.grid(True)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.bar(blocks[powerWSN != 0], INI_WSN)
        ax2.set_title("INI Power Numerology 1")
        ax2.set_xlabel("RB index")
        ax2.set_ylabel("P_I")
        ax2.set_ylim(0, maxVal)
        ax2.grid(True)

        print(f"Total INI NSN: {INI_NSN.sum():f}")
        print(f"Total INI WSN: {INI_WSN.sum():f}")

    return INI_NSN, INI_WSN


if __name__ == "__main__":
    example_ini()
