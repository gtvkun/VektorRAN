"""Equivalente a scenarios.exampleTimeline (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.channel_model import ChannelModel

from ._deps import new


def example_timeline(params: Any) -> Any:
    """Simulação lite com usuário em movimento.

    Mostra os efeitos das diferentes unidades de tempo na simulação.

    see also launcher_files.launcher_example_timeline
    """
    # linha do tempo da simulação
    params.time.numberOfChunks = 3
    params.time.slotDuration = 1e-3
    params.time.slotsPerChunk = 10
    params.time.timeBetweenChunksInSlots = 3

    # distância máxima percorrida antes de iniciar novo segmento (m)
    params.maximumCorrelationDistance = 5
    # apenas simulação lite
    params.postprocessor = new("simulation.postprocessing", "LiteWithNetworkPP")

    # usuário com posições predefinidas para 3 chunks
    x_position = np.concatenate([
        np.arange(15, 61, 5),     # 15:5:60
        np.arange(100, 110),      # 100:109
        np.arange(200, 291, 10),  # 200:10:290
    ])
    y_position = np.zeros(30)
    z_position = 1.5 * np.ones(30)
    predefined_users = new("parameters.user", "PredefinedPositions")
    predefined_users.positions = np.array([[0], [0], [0]])  # NOTE: sobrescrita pelo movimento
    predefined_users.speed = 0  # velocidade para o Doppler no modelo de canal
    predefined_users.movement = new("parameters.user.movement", "Predefined")
    predefined_users.movement.positionList = np.vstack([x_position, y_position, z_position])
    predefined_users.channelModel = ChannelModel.PedA
    params.userParameters["predefUsers"] = predefined_users

    # estação base no centro
    predefined_bs = new("parameters.basestation", "PredefinedPositions")
    predefined_bs.positions = np.array([[0], [0]])
    predefined_bs.antenna = new("parameters.basestation.antennas", "Omnidirectional")
    params.baseStationParameters["predefBS"] = predefined_bs

    return params
