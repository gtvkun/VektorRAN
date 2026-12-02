"""Equivalente a simulation.results.ResultsNetwork (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .._stubs import myColors


class ResultsNetwork:
    """Resultados de rede (elementos de rede e blockages) e seus plots."""

    def __init__(self, params: Any = None, networkElements: Any = None) -> None:
        self.params: Any = params
        self.buildingList: list = []
        self.wallBlockageList: list = []
        self.streetSystemList: list = []
        self.baseStationList: list = []
        self.userList: list = []
        if networkElements is not None:
            self.buildingList = networkElements.buildingList
            self.wallBlockageList = networkElements.wallBlockageList
            self.streetSystemList = networkElements.streetSystemList
            self.baseStationList = networkElements.baseStationList
            self.userList = networkElements.userList

    def plot_all_network_elements(self, time: int, iFigure: Optional[int] = None) -> None:
        """Plota todos os elementos de rede no slot ``time`` (0-based).

        NOTE: no Vienna o teste ``exist('i','var')`` nunca é verdadeiro, então
        sempre era criada uma nova figura; aqui ``iFigure`` é respeitado.
        """
        import matplotlib.pyplot as plt

        if iFigure is not None:
            plt.figure(iFigure)
        else:
            plt.figure()

        for i_chunk in range(self.params.time.numberOfChunks):
            self.plot_users(time + i_chunk * self.params.time.slotsPerChunk)

        self.plot_base_stations(time)
        self.plot_buildings()
        self.plot_walls()
        self.plot_streets()

        ax = plt.gca()
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    def plot_users(self, time: int) -> None:
        """Plota as posições de todos os usuários no slot ``time``."""
        for user in self.userList:
            user.plot(time, myColors.matlabBlue)

    def plot_base_stations(self, time: int) -> Any:
        """Plota as posições das antenas no slot ``time``."""
        handle = self.baseStationList[0].plot_antennas(time, myColors.matlabRed)
        for bs in self.baseStationList[1:]:
            # antenas da região de interferência em cor mais clara
            if np.asarray(bs.antennaList[0].isInROI).ravel()[0]:
                bs_color = myColors.matlabRed
            else:
                bs_color = np.minimum(myColors.matlabRed * 1.5, [1, 1, 1])
            bs.plot_antennas(time, bs_color)
        return handle

    def plot_buildings(self) -> None:
        for building in self.buildingList:
            building.plot([0.9, 0.9, 0.9], 0.5)

    def plot_walls(self) -> None:
        for wall in self.wallBlockageList:
            wall.plot_wall([0.95, 0.95, 0.95], 1)

    def plot_streets(self) -> None:
        for street in self.streetSystemList:
            street.plot()

    def plot_buildings_floor_plan(self) -> None:
        for building in self.buildingList:
            building.plot_floor_plan(myColors.black)

    @staticmethod
    def estimate_result_size(params: Any) -> float:
        """Tamanho estimado (bytes) dos resultados de rede."""
        mem = 0
        n_slots_total = params.time.nSlotsTotal
        n_users = 0
        for upa in params.userParameters.values():
            n_users += upa.get_estimated_user_count(params)

        mem += n_slots_total * n_users   # isInROI
        mem += n_slots_total * 3         # positionList
        return mem * 8
