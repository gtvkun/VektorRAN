"""Equivalente a networkElements.bs.CompositeBasestation (Vienna 5G SL Simulator).

Estação base com sub-estações base. Usada para criar dependências entre
várias BSs, permitindo um Dynamic Spectrum Scheduler ligando várias BSs
com mais de uma tecnologia.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .base_station import BaseStation


class CompositeBasestation(BaseStation, ABC):
    """Estação base composta (abstrata)."""

    def __init__(self, originalBaseStation=None):
        """Converte uma BaseStation numa BS composta.

        input:
            originalBaseStation: networkElements.bs.BaseStation (ou None para
                                 pré-alocação, como no MATLAB)
        """
        super().__init__()
        # [nBS]list de networkElements.bs.BaseStation
        self.subBaseStationList = []

        if originalBaseStation is None or (isinstance(originalBaseStation, (list, tuple))
                                           and len(originalBaseStation) == 0):
            return

        originalAntennas = list(originalBaseStation.antennaList)
        # splitters determinam o mapeamento antena -> sub BS
        antennaSplitter = list(self.get_network_element_splitter(originalAntennas))
        baseStationSplitter = sorted(set(antennaSplitter))  # unique() ordena

        subBaseStations = []
        for iSplitter in baseStationSplitter:
            actAntennas = [ant for ant, s in zip(originalAntennas, antennaSplitter) if s == iSplitter]
            # mesmas propriedades da BS original
            sub = originalBaseStation.copy()
            # antenas com o mesmo splitter (referências às originais)
            sub.antennaList = actAntennas
            subBaseStations.append(sub)
        self.subBaseStationList = subBaseStations

    @abstractmethod
    def get_network_element_splitter(self, networkelement):
        """Retorna um valor de atribuição para cada elemento de rede.

        input:
            networkelement: lista de elementos de rede
        output:
            splitter: [nNE]lista (normalmente strings)
        """

    def antenna_list_subclass_getter_helper(self, antennaList):
        """antennaList = concatenação das antenas de todas as sub BSs."""
        if not self.subBaseStationList:
            return []
        out = []
        for sub in self.subBaseStationList:
            out.extend(sub.antennaList)
        return out
