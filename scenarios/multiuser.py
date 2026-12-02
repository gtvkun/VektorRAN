"""Equivalente a scenarios.multiuser (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.channel_model import ChannelModel
from parameters.setting.feedback_type import FeedbackType
from parameters.setting.interference import Interference
from parameters.setting.scheduler_type import SchedulerType
from parameters.setting.scheduler_user_grouping import SchedulerUserGrouping

from ._deps import new, set_dl_precoder


def multiuser(params: Any) -> Any:
    """Cenário para mostrar transmissões multiusuário.

    Usuários distribuídos aleatoriamente por um processo de Poisson 2D e
    estações base numa grade hexagonal. Configura scheduling multiusuário e
    agrupamento de usuários.

    see also parameters.parameters.Parameters
    """
    # configuração de tempo
    params.time.numberOfChunks = 1  # número de chunks
    params.time.slotDuration = 1e-3  # duração em segundos
    params.time.slotsPerChunk = 60  # slots por chunk
    params.time.timeBetweenChunksInSlots = 50  # intervalo entre chunks
    params.time.feedbackDelay = 1  # slots até o feedback chegar na estação base

    # pós-processamento
    params.postprocessor = new("simulation.postprocessing", "FullPP")

    # região de interesse
    params.regionOfInterest.origin2D = np.array([0.0, 0.0])
    params.regionOfInterest.xSpan = 1000
    params.regionOfInterest.ySpan = 1000
    params.regionOfInterest.zSpan = 100
    params.regionOfInterest.interferenceRegionFactor = 1.5
    params.regionOfInterest.interference = Interference.regionIndependentUser

    # frequência da portadora
    params.carrierDL.centerFrequencyGHz = 2

    # canal
    params.smallScaleParameters.traceLengthSlots = 2000

    # parâmetros de transmissão
    params.transmissionParameters["DL"].bandwidthHz = 10e6
    params.transmissionParameters["DL"].feedbackType = FeedbackType.muMIMO  # feedback muMIMO

    # scheduler
    params.schedulerParameters.type = SchedulerType.multiUser  # scheduler multiusuário
    params.schedulerParameters.groupingParameters.userGrouping = SchedulerUserGrouping.SUS  # algoritmo de agrupamento
    params.schedulerParameters.groupingParameters.susAlpha = 0.2  # parâmetro do agrupamento
    params.schedulerParameters.groupingParameters.nSlotsGroupingConstant = 5  # slots com agrupamento constante

    # antena
    antenna = new("parameters.basestation.antennas", "Omnidirectional")
    antenna.nTX = 32  # array com 32 elementos
    antenna.nRX = 1
    antenna.height = 15
    antenna.transmitPower = 1
    antenna.alwaysOn = True

    # estações base
    base_stations = new("parameters.basestation", "HexGrid")
    base_stations.interBSdistance = 400
    base_stations.nSectors = 1
    base_stations.antenna = antenna
    set_dl_precoder(base_stations, new("parameters.precoders", "ZeroForcing"))  # precoder zero-forcing
    params.baseStationParameters["baseStations"] = base_stations

    # usuários
    users = new("parameters.user", "Poisson2D")
    users.nElements = 100
    users.height = 1.5
    users.nRX = 1  # usuários com uma antena
    users.speed = 5 / 3.6  # pedestres lentos
    users.movement = new("parameters.user.movement", "RandomDirection")  # direções aleatórias
    users.channelModel = ChannelModel.PedA  # modelo PDP 3GPP PedA
    params.userParameters["users"] = users

    return params
