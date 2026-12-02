"""Equivalente a scenarios.simulationTime (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.channel_model import ChannelModel

from ._deps import new


def simulation_time(params: Any, nChunks: int, nSlotsPerChunk: int, nUsers: int,
                    bandwidthHz: float, postprocessor: Any, nAnt: int) -> Any:
    """Cenário para mostrar a influência de parâmetros na duração da simulação.

    input:
        params:         parameters.parameters.Parameters
        nChunks:        número de chunks
        nSlotsPerChunk: número de slots por chunk
        nUsers:         número de usuários (também 10*nBaseStations)
        bandwidthHz:    banda em Hz
        postprocessor:  simulation.postprocessing.PostProcessorSuperclass
        nAnt:           número de antenas (nRX dos usuários / nTX das BS)

    see also launcher_files.launcher_simulation_time
    """
    # %% tempo
    params.time.numberOfChunks = nChunks
    params.time.slotsPerChunk = nSlotsPerChunk

    # %% usuários
    # usuário com movimento para fixar o número de segmentos
    # MATLAB: repmat(..., 1, nSlotsPerChunk/2) (exige nSlotsPerChunk par)
    half = int(nSlotsPerChunk / 2)
    one_chunk = np.hstack([
        np.tile(np.array([[0], [0], [1.5]]), (1, half)),
        np.tile(np.array([[10], [10], [1.5]]), (1, half)),
    ])
    positions = np.tile(one_chunk, (1, nChunks))
    moving_predefined_users = new("parameters.user", "PredefinedPositions")
    moving_predefined_users.nRX = nAnt
    moving_predefined_users.channelModel = ChannelModel.PedA
    moving_predefined_users.positions = np.array([[0], [0], [0]])  # NOTE: sobrescrita pelo movimento
    moving_predefined_users.movement = new("parameters.user.movement", "Predefined")
    moving_predefined_users.movement.positionList = positions  # [3 x nSlotsTotal x nUser]
    params.userParameters["predefinedMovementUser"] = moving_predefined_users

    # usuários distribuídos aleatoriamente
    poisson_users = new("parameters.user", "Poisson2D")
    poisson_users.nElements = nUsers - 1  # um usuário tem posições predefinidas
    poisson_users.nRX = nAnt
    poisson_users.channelModel = ChannelModel.PedA
    params.userParameters["poissonUser"] = poisson_users

    # %% estações base
    n_base_station = nUsers / 10
    antenna_omni = new("parameters.basestation.antennas", "Omnidirectional")
    antenna_omni.nTX = nAnt
    poisson_bs = new("parameters.basestation", "Poisson2D")
    poisson_bs.nElements = int(n_base_station) if float(n_base_station).is_integer() else n_base_station
    poisson_bs.antenna = antenna_omni
    params.baseStationParameters["poissonBS"] = poisson_bs

    # %% parâmetros de transmissão
    params.transmissionParameters["DL"].bandwidthHz = bandwidthHz

    # %% pós-processador
    params.postprocessor = postprocessor

    # %% distância máxima de correlação - 2 segmentos por chunk
    params.maximumCorrelationDistance = 1

    return params
