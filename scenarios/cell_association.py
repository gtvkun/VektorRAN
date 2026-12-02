"""Equivalente a scenarios.cellAssociation (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.cell_association_strategy import CellAssociationStrategy
from parameters.setting.channel_model import ChannelModel
from parameters.setting.indoor import Indoor
from parameters.setting.interference import Interference
from parameters.setting.los import Los

from ._deps import get_pathloss_model, new, set_pathloss_model


def cell_association(params: Any, stepSize: float) -> Any:
    """Cenário de exemplo para associação de células.

    Cria uma grade de usuários; o launcher plota mapas de associação de
    célula e da métrica de associação.

    input:
        params:   parameters.parameters.Parameters
        stepSize: distância entre usuários da grade em metros

    see also launcher_files.launcher_cell_association_example
    """
    # estratégia de associação de célula
    params.cellAssociationStrategy = CellAssociationStrategy.maxReceivePower

    # estações base
    # (como no Vienna: o HexRing é criado e logo substituído pelo Poisson2D)
    base_stations = new("parameters.basestation", "HexRing")
    base_stations.interBSdistance = 2000
    base_stations.nRing = 1

    base_stations = new("parameters.basestation", "Poisson2D")
    base_stations.nElements = 5

    # antena da estação base
    base_stations.antenna = new("parameters.basestation.antennas", "ThreeSector")
    base_stations.nSectors = 3  # 1 para omnidirecional
    params.baseStationParameters["baseStations"] = base_stations

    # %% Configuração geral
    params.time.slotsPerChunk = 1
    params.postprocessor = new("simulation.postprocessing", "LiteWithNetworkPP")

    # região de interesse e região de interferência
    params.regionOfInterest.xSpan = 4000
    params.regionOfInterest.ySpan = 4000
    params.regionOfInterest.zSpan = 150
    params.regionOfInterest.interference = Interference.none
    params.regionOfInterest.interferenceRegionFactor = 1

    # resultados adicionais
    params.save.receivePower = True

    # path loss
    outdoor = Indoor.outdoor
    LOS = Los.LOS
    NLOS = Los.NLOS
    macro = BaseStationType.macro
    set_pathloss_model(params, macro, outdoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro3D"))
    set_pathloss_model(params, macro, outdoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro3D"))
    get_pathloss_model(params, macro, outdoor, LOS).isIndoor = False
    get_pathloss_model(params, macro, outdoor, NLOS).isIndoor = False
    get_pathloss_model(params, macro, outdoor, LOS).isLos = True
    get_pathloss_model(params, macro, outdoor, NLOS).isLos = False

    # parede
    wall = new("parameters.blockages", "PredefinedWall")
    wall.cornerList = 2000 * np.array([[0, 0, 1, 1, 0],
                                       [0, 0, 0, 0, 0],
                                       [0, 0.5, 0.5, 0, 0]])
    wall.loss = 50
    wall.positions = np.array([[-25], [-25], [0]])
    params.wallParameters["predefWall"] = wall

    # usuários
    poisson_users_siso = new("parameters.user", "PredefinedPositions")
    sqrt_n_user = int(round(2000 / stepSize * 2 + 1))
    grid = np.arange(-2000, 2000 + stepSize / 2, stepSize)  # -2000:stepSize:2000
    poisson_users_siso.positions = np.vstack([
        np.tile(grid, sqrt_n_user),           # repmat(-2000:stepSize:2000, 1, sqrtNuser)
        np.repeat(grid[::-1], sqrt_n_user),   # repelem(2000:-stepSize:-2000, sqrtNuser)
        1.5 * np.ones(sqrt_n_user ** 2),
    ])
    poisson_users_siso.nRX = 1
    poisson_users_siso.nTX = 1
    poisson_users_siso.indoorDecision = new("parameters.indoor_decision", "Static", Indoor.outdoor)
    poisson_users_siso.losDecision = new("parameters.los_decision", "Geometry")
    poisson_users_siso.transmitPower = 1
    poisson_users_siso.channelModel = ChannelModel.AWGN
    params.userParameters["poissonUser"] = poisson_users_siso

    return params
