"""Equivalente a scenarios.basicScenario (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.channel_model import ChannelModel
from parameters.setting.interference import Interference

from ._deps import new


def basic_scenario(params: Any) -> Any:
    """Estações base distribuídas por processo de Poisson e usuários móveis.

    Mostra como configurar um cenário com antenas de três setores
    distribuídas por um processo pontual de Poisson e usuários com os três
    tipos de movimento. Um prédio é colocado no cenário. Mostra também como
    configurar chunks para paralelização da simulação.

    input:
        params: parameters.parameters.Parameters
    output:
        params: parameters.parameters.Parameters

    see also launcher_files.launcher_example, parameters.parameters.Parameters
    """
    # %% Parâmetros gerais
    # configuração de tempo
    params.time.numberOfChunks = 10  # chunks suficientes para ganho de paralelização
    params.time.feedbackDelay = 3  # slots até o feedback chegar na estação base
    params.time.slotsPerChunk = 20  # os 3 primeiros slots são descartados (sem feedback)
    params.time.timeBetweenChunksInSlots = 100  # chunks devem ser independentes

    # frequência da portadora e banda
    params.carrierDL.centerFrequencyGHz = 2  # em GHz
    params.transmissionParameters["DL"].bandwidthHz = 5e6  # em Hz

    # comprimento do trace de canal (realizações independentes para todos os usuários)
    params.smallScaleParameters.traceLengthSlots = 50000

    # região de interesse
    params.regionOfInterest.xSpan = 500  # ROI de -250 m a 250 m
    params.regionOfInterest.ySpan = 500
    params.regionOfInterest.zSpan = 100  # alta o suficiente para conter as estações base
    params.regionOfInterest.interferenceRegionFactor = 1.5  # região de interferência com raio adicional de 0.5 da ROI
    params.regionOfInterest.interference = Interference.regionIndependentUser  # sem usuários na região de interferência

    # %% prédio
    building = new("parameters.blockages", "PredefinedBuilding")
    building.floorPlan = 40 * np.array([[1, 0, 0, 1, 1],
                                        [0, 0, 1, 1, 0]])  # prédio fechado: 1º canto = último canto
    building.height = 15
    building.loss = 20  # perda (dB) dos enlaces que atravessam paredes
    building.positions = np.array([[-50], [-50]])  # move o centro do prédio
    params.buildingParameters["predefBuildings"] = building

    # %% Estações base
    poisson_bs = new("parameters.basestation", "Poisson2D")
    poisson_bs.density = 10e-6  # 10 estações base por km^2
    poisson_bs.antenna = new("parameters.basestation.antennas", "ThreeSector")
    poisson_bs.antenna.nTX = 1
    poisson_bs.nSectors = 3  # gera os três setores
    params.baseStationParameters["Poisson"] = poisson_bs

    # %% Usuários com movimento
    # random walk
    random_walk = new("parameters.user", "Poisson2D")
    random_walk.density = 20e-6  # 20 usuários por km^2
    random_walk.nRX = 1
    random_walk.speed = 500 / 3.6  # velocidade alta para ver mais movimento
    random_walk.indoorDecision = new("parameters.indoor_decision", "Geometry")  # depende do prédio
    random_walk.losDecision = new("parameters.los_decision", "UrbanMacro5G")
    random_walk.movement = new("parameters.user.movement", "RandomWalk")
    random_walk.movement.correlation = 1
    random_walk.channelModel = ChannelModel.VehA
    params.userParameters["randomWalkUser"] = random_walk

    # movimento numa direção com velocidade constante
    rand_direction = new("parameters.user", "Poisson2D")
    rand_direction.density = 20e-6
    rand_direction.nRX = 1
    rand_direction.speed = 500 / 3.6
    rand_direction.indoorDecision = new("parameters.indoor_decision", "Geometry")
    rand_direction.losDecision = new("parameters.los_decision", "UrbanMacro5G")
    rand_direction.movement = new("parameters.user.movement", "RandomDirection")
    rand_direction.channelModel = ChannelModel.VehA
    params.userParameters["randDirectionUser"] = rand_direction

    # posição predefinida para cada slot [3 x nSlotsTotal x nUser]
    n_slots_total = params.time.nSlotsTotal
    positions = np.vstack([
        np.arange(n_slots_total) - 100,
        np.arange(n_slots_total) - 100,
        1.5 * np.ones(n_slots_total),
    ])
    predef_user = new("parameters.user", "PredefinedPositions")
    predef_user.positions = np.array([[0], [0], [0]])  # sobrescrita pelas posições do movimento
    predef_user.nRX = 1
    predef_user.speed = 500 / 3.6  # afeta apenas o Doppler no modelo de canal
    predef_user.indoorDecision = new("parameters.indoor_decision", "Geometry")
    predef_user.losDecision = new("parameters.los_decision", "UrbanMacro5G")
    predef_user.movement = new("parameters.user.movement", "Predefined")
    predef_user.movement.positionList = positions
    predef_user.channelModel = ChannelModel.VehB
    params.userParameters["predefinedMovementUser"] = predef_user

    return params
