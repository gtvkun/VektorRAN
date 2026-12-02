"""Equivalente a networkElements.bs.BaseStation (Vienna 5G SL Simulator).

Uma estação base possui recursos físicos e usuários associados. Pode ter
várias antenas (RRH, DAS) e várias tecnologias/numerologias. Um site com
3 setores corresponde a 3 estações base com uma antena cada.

NOTE: o escalonamento ainda não considera restrição de potência conjunta
para várias antenas da mesma estação base.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .._stubs import HiddenHandle


class BaseStation(HiddenHandle):
    """Estação base."""

    def __init__(self):
        # [nAnt]list de networkElements.bs.Antenna (acessar por ``antennaList``)
        self._antennaList = []
        # usuários associados: lista de networkElements.ue.User
        self.attachedUsers = None
        # [2 x nNOMA]integer pares NOMA (IDs 0-based)
        #   linha 0: usuário com canal ruim (sofre interferência adicional)
        #   linha 1: usuário com canal bom (executa SIC)
        self.nomaPairs = None
        # [1x1]logical indica se a BS está na ROI
        self.isRoi = None
        # struct com o precoder de banda base: precoder.DL -> precoders.Precoder
        self.precoder = SimpleNamespace()

    # ------------------------------------------------------------------
    def plot_antennas(self, timeIndex, color, ax=None):
        """Plota as antenas da estação base (timeIndex 0-based)."""
        handle = None
        for ant in self.antennaList:
            handle = ant.plot(timeIndex, color, ax=ax)
        return handle

    def set_is_roi(self, isInROI, iSlot):
        """Define isInROI de todas as antenas no slot iSlot (0-based).

        Em DL isInROI só é falso para todas as antenas se todos os usuários de
        todas as antenas desta BS estiverem na região de interferência.
        """
        from .composite_basestation import CompositeBasestation

        self.isRoi = isInROI

        if isinstance(self, CompositeBasestation):
            for sub in self.subBaseStationList or []:
                sub.isRoi = isInROI

        for ant in self.antennaList:
            ant.isInROI = _set_index(ant.isInROI, iSlot, isInROI)

    # ------------------------------------------------------------------
    @property
    def antennaList(self):
        """[nAnt]list de antenas (subclasses podem sobrescrever o helper)."""
        return self.antenna_list_subclass_getter_helper(self._antennaList)

    @antennaList.setter
    def antennaList(self, value):
        if value is None:
            value = []
        elif not isinstance(value, list):
            value = list(value) if isinstance(value, (tuple, np.ndarray)) else [value]
        self._antennaList = value

    @property
    def nAnt(self):
        """[1x1]integer número de antenas associadas."""
        return len(self.antennaList)

    @property
    def technology(self):
        """Tecnologia(s) única(s) das antenas (unique([antennaList.technology])).

        Retorna o enum se houver apenas uma tecnologia (como o escalar MATLAB),
        senão uma lista ordenada.
        """
        techs = sorted({ant.technology for ant in self.antennaList})
        if len(techs) == 1:
            return techs[0]
        return techs

    def antenna_list_subclass_getter_helper(self, antennaList):
        """Retorna a antennaList (sobrescrito em subclasses)."""
        return antennaList


def _set_index(arr, idx, value):
    """Equivalente a ``arr(idx) = value`` em MATLAB (cresce o array se preciso)."""
    a = np.atleast_1d(np.asarray(arr if arr is not None else [], dtype=bool)).copy()
    if idx >= a.size:
        a = np.concatenate([a, np.zeros(idx + 1 - a.size, dtype=bool)])
    a[idx] = value
    return a
