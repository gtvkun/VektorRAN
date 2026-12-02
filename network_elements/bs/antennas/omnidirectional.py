"""Equivalente a networkElements.bs.antennas.Omnidirectional (Vienna 5G SL Simulator)."""
from __future__ import annotations

import numpy as np

from ..antenna import Antenna


class Omnidirectional(Antenna):
    """Antena omnidirecional: ganho constante gaindBmax em todas as direções."""

    def gain(self, User, iSlot=None, iSegment=None):
        """Ganho em dB para cada usuário (a posição não influencia).

        output:
            gaindB: [nUser]double
        """
        return self.gaindBmax * np.ones(len(User))

    def plot_antenna_pattern(self):
        """Plota o padrão (fatia phi=0) em coordenadas polares.

        NOTE: o Vienna usa patternCustom (Antenna Toolbox); aqui é um gráfico
        polar matplotlib equivalente à fatia.
        """
        import matplotlib.pyplot as plt
        fig = plt.figure("Omnidirectional")
        theta = np.arange(-180, 181)
        # NOTE: o ganho é aumentado, senão o gráfico não mostra o padrão
        self.gaindBmax = 1
        gain = self.gaindBmax * np.ones(theta.shape)
        ax = fig.add_subplot(projection="polar")
        ax.plot(np.deg2rad(theta), gain)
        return ax
