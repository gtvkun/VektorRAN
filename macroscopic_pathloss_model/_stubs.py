"""Stubs para dependências de macroscopic_pathloss_model ainda não portadas."""
import numpy as np


def to_db(x):
    """STUB: portar tools.todB (Vienna 5G SL Simulator).

    Converte potência linear para dB: 10*log10(x).
    """
    return 10 * np.log10(x)


class Blockage:
    """STUB: portar blockages.Blockage (Vienna 5G SL Simulator).

    Apenas o método estático getOrderedWallList é necessário aqui.
    """

    @staticmethod
    def get_ordered_wall_list(buildingsList, wallBlockageList):
        """STUB: portar blockages.Blockage.getOrderedWallList.

        Ordem global: 1) paredes que formam os prédios, 2) paredes avulsas.
        """
        wallList = []
        for building in (buildingsList or []):
            wallList.extend(list(building.wallList))
        if wallBlockageList is not None and len(wallBlockageList) > 0:
            wallList.extend(list(wallBlockageList))
        return wallList
