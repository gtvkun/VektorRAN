"""Equivalente a networkElements.bs.Antenna (Vienna 5G SL Simulator).

Superclasse das antenas (na verdade arrays de antenas) de estação base.
Cada antena pertence a uma estação base.

Convenções do porte:
    - ``positionList`` é sempre [3 x nSlot x nWrap] (nWrap = 9 em
      wraparound, senão 1). Índice de wrap 0 = região central:
          |1|2|3|
          |4|0|5|
          |6|7|8|
    - ``iSlot``/``iSegment``/``timeIndex`` são 0-based.
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.interference import Interference

from ..network_element_with_position import NetworkElementWithPosition
from .._stubs import AnalogPrecoderSuperclass, get_dl_transmission_parameters


class Antenna(NetworkElementWithPosition, ABC):
    """Antena de estação base (superclasse abstrata)."""

    def __init__(self):
        super().__init__()
        # [1x1]enum parameters.setting.BaseStationType
        self.baseStationType = None
        # portadoras usadas (parameters.Carrier)
        self.usedCCs = None
        # [1x1]logical antena sempre transmitindo (interferente) mesmo sem usuários
        self.alwaysOn = True
        # [1x1]handleObject scheduler.signaling.BaseStationScheduling
        self.baseStationScheduling = None
        # [1x1]double ganho máximo em dBi
        self.gaindBmax = None
        # [1x1]handleObject precoders.analog.AnalogPrecoderSuperclass
        self.precoderAnalog = None
        # [nTXelements x nTX]complex precoder analógico, ou 1 se não houver
        self.W_a = 1
        # [1x1]double azimute de ganho máximo (graus)
        self.azimuth = None
        # [1x1]double elevação de ganho máximo (graus)
        self.elevation = None
        # [1x1]double offset de elevação (graus) para beams fixos
        self.elevationOffset = 45
        # [1x1]integer número de antenas de recepção
        self.nRX = None

        # defaults das propriedades da superclasse
        self.isInROI = True       # todas as antenas na ROI
        self.positionList = np.zeros((3, 1, 1))
        self.transmitPower = 1    # W

    # ------------------------------------------------------------------
    @abstractmethod
    def gain(self, User, iSlot, iSegment):
        """Ganho da antena em dB na direção dos usuários.

        input:
            User:     lista de networkElements.ue.User
            iSlot:    [1x1]integer índice do slot (0-based)
            iSegment: [1x1]integer índice do segmento (0-based)
        output:
            gaindB: [nUser]double
        """

    @staticmethod
    def get_default_scalar_element():
        """Equivalente a getDefaultScalarElement (matlab.mixin.Heterogeneous)."""
        from .antennas.omnidirectional import Omnidirectional
        return Omnidirectional()

    # ------------------------------------------------------------------
    def set_generic_parameters(self, antennaParameters, positionList, params):
        """Define parâmetros da antena a partir de parameters.basestation.antennas.Parameters.

        input:
            antennaParameters: parameters.basestation.antennas.Parameters
            positionList:      [3 x nSlot]double posição da antena em cada slot
            params:            parameters.Parameters
        """
        self.nTX = antennaParameters.nTX
        # para antenas que não são arrays há um elemento por porta
        self.nTXelements = self.nTX
        self.nRX = antennaParameters.nRX
        self.baseStationType = antennaParameters.baseStationType
        self.rxNoiseFiguredB = antennaParameters.rxNoiseFiguredB
        self.set_thermal_noise_power(get_dl_transmission_parameters(params).resourceGrid.sizeRbFreqHz)
        self.alwaysOn = antennaParameters.alwaysOn
        # adiciona altura da antena à coordenada z (cópia: semântica de valor)
        positionList = np.array(positionList, dtype=float, copy=True).reshape(3, -1)
        positionList[2, :] = positionList[2, :] + antennaParameters.height
        self.set_position_list(positionList, params)
        self.check_region_of_interest(params.regionOfInterest)
        self.usedCCs = params.carrierDL
        self.precoderAnalog = AnalogPrecoderSuperclass.generate_analog_precoder(antennaParameters)
        self.technology = antennaParameters.technology
        self.numerology = antennaParameters.numerology
        self.azimuth = antennaParameters.azimuth
        self.elevation = antennaParameters.elevation
        self.gaindBmax = antennaParameters.gaindBmax

        tp = antennaParameters.transmitPower
        if tp is None or (np.isscalar(tp) and np.isnan(tp)):
            # valores default se a potência não for especificada
            if self.baseStationType == BaseStationType.macro:
                self.transmitPower = 20    # W
            elif self.baseStationType == BaseStationType.pico:
                self.transmitPower = 2     # W
            elif self.baseStationType == BaseStationType.femto:
                self.transmitPower = 0.1   # W
        else:
            self.transmitPower = tp

    def set_position_list(self, positionList, params):
        """Define positionList, replicando para as 8 regiões vizinhas em wraparound."""
        positionList = np.asarray(positionList, dtype=float).reshape(3, -1)
        roi = params.regionOfInterest
        if roi.interference == Interference.wraparound:
            xs, ys = roi.xSpan, roi.ySpan
            offsets = [
                (0, 0),      # 0: central
                (-xs, ys),   # 1
                (0, ys),     # 2
                (xs, ys),    # 3
                (-xs, 0),    # 4
                (xs, 0),     # 5
                (-xs, -ys),  # 6
                (0, -ys),    # 7
                (xs, -ys),   # 8
            ]
            self.positionList = np.zeros((3, positionList.shape[1], 9))
            for i, (dx, dy) in enumerate(offsets):
                self.positionList[:, :, i] = positionList + np.array([[dx], [dy], [0.0]])
        else:
            self.positionList = np.zeros((3, positionList.shape[1], 1))
            self.positionList[:, :, 0] = positionList

    def _bs_and_user_positions(self, Users, iSlot, iSegment):
        """Helper (não existe no Vienna; código comum de Sector.gain/AntennaArray.gain).

        Retorna (bsPositions [3 x nUser], userPositions [3 x nUser]), usando
        para cada usuário a cópia de wraparound indicada por
        ``user.wrapIndicator[self.id, iSegment]`` (0-based).
        """
        userPosition = np.stack([np.asarray(u.positionList, dtype=float).reshape(3, -1)[:, iSlot]
                                 for u in Users], axis=1)
        wrap = np.array([np.atleast_2d(u.wrapIndicator)[self.id, iSegment] for u in Users], dtype=int)
        pos = np.asarray(self.positionList, dtype=float)
        if pos.ndim == 2:
            pos = pos[:, :, np.newaxis]
        bsPosition = pos[:, iSlot, wrap]
        return bsPosition, userPosition

    # ------------------------------------------------------------------
    def _position(self, timeIndex):
        pos = np.asarray(self.positionList)
        if pos.ndim == 2:
            return pos[:, timeIndex]
        return pos[:, timeIndex, 0]

    def plot(self, timeIndex, color, ax=None):
        """Plota a antena em 3D (timeIndex 0-based)."""
        import matplotlib.pyplot as plt
        if ax is None:
            fig = plt.gcf()
            ax = fig.gca() if fig.axes and getattr(fig.gca(), "name", "") == "3d" else fig.add_subplot(projection="3d")
        p = self._position(timeIndex)
        return ax.scatter(p[0], p[1], p[2], s=75, c=[color] if not isinstance(color, str) else color)

    def plot_2d(self, timeIndex, color, ax=None):
        """Plota a antena em 2D (timeIndex 0-based)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        p = self._position(timeIndex)
        return ax.scatter(p[0], p[1], s=75, c=[color] if not isinstance(color, str) else color)

    # ------------------------------------------------------------------
    @property
    def nCC(self):
        """[1x1]integer número de portadoras usadas (length(usedCCs))."""
        cc = self.usedCCs
        if cc is None:
            return 0
        if isinstance(cc, (list, tuple, np.ndarray)):
            return len(cc)
        return 1

    @nCC.setter
    def nCC(self, nCC):
        if nCC != self.nCC:
            warnings.warn("The number of component carriers cannot be set to something other "
                          "than the number of used component carriers.")

    # ------------------------------------------------------------------
    @staticmethod
    def plot_antenna_gain_pattern(antenna=None):
        """Plota o padrão de ganho numa grade 201x201 (default: Sector)."""
        import matplotlib.pyplot as plt
        from ..ue.user import User
        from .antennas.sector import Sector

        if not isinstance(antenna, Antenna):
            antenna = Sector()
            antenna.id = 0
            antenna.gaindBmax = 15
            antenna.maxAttenuation = 20
            antenna.theta3dB = 65
            antenna.positionList = np.zeros((3, 1, 1))
        antenna.id = 0
        antenna.azimuth = 0

        x, y = np.meshgrid(np.arange(-100, 101), np.arange(-100, 101))
        # x(:) em MATLAB é column-major
        x = x.reshape(-1, order="F")
        y = y.reshape(-1, order="F")

        users = []
        for xi, yi in zip(x, y):
            u = User()
            u.positionList = np.array([[xi], [yi], [1.0]])
            u.wrapIndicator = np.zeros((1, 1), dtype=int)  # 0 = região central
            users.append(u)
        g = np.asarray(antenna.gain(users, 0, 0))
        g = g.reshape(201, 201, order="F")
        plt.imshow(g, origin="upper", aspect="auto")
        c = plt.colorbar()
        c.set_label("Gain in dBi")
        plt.xlabel("x")
        plt.ylabel("y")
