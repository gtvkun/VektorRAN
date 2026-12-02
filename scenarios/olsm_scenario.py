"""Equivalente a scenarios.olsmScenario (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from parameters.setting.channel_model import ChannelModel
from parameters.setting.feedback_type import FeedbackType

from ._deps import new, set_dl_precoder


def olsm_scenario(params: Any) -> Any:
    """Cenário de multiplexação espacial em malha aberta (OLSM).

    input:
        params: parameters.parameters.Parameters
    output:
        params: parameters.parameters.Parameters

    see also launcher_files.launcher_olsm, parameters.parameters.Parameters
    """
    # %% tempo
    params.time.numberOfChunks = 5
    params.time.slotsPerChunk = 20
    params.time.feedbackDelay = 5

    # %% região de interesse
    params.regionOfInterest.xSpan = 500
    params.regionOfInterest.ySpan = 500
    params.regionOfInterest.zSpan = 30

    # %% parâmetros de transmissão
    params.transmissionParameters["DL"].feedbackType = FeedbackType.olsm

    # %% usuários distribuídos por processo de Poisson 2D
    poisson_user = new("parameters.user", "Poisson2D")
    poisson_user.density = 500e-6  # 500 usuários por km^2
    poisson_user.nRX = 4
    poisson_user.channelModel = ChannelModel.PedA
    params.userParameters["poissonUser"] = poisson_user

    # random walk com velocidade constante
    moving_users_walk = new("parameters.user", "Poisson2D")
    moving_users_walk.density = 500e-6  # 500 usuários por km^2
    moving_users_walk.nRX = 4
    moving_users_walk.channelModel = ChannelModel.VehA
    moving_users_walk.speed = 50 / 3.6  # rápido para ver movimento
    moving_users_walk.movement = new("parameters.user.movement", "RandomDirection")
    params.userParameters["ConstSpeedRandomWalkUser"] = moving_users_walk

    # %% estações base distribuídas por processo de Poisson 2D
    poisson_basestation = new("parameters.basestation", "Poisson2D")
    poisson_basestation.density = 10e-6  # 10 estações base por km^2
    poisson_basestation.antenna = new("parameters.basestation.antennas", "Omnidirectional")
    poisson_basestation.antenna.nTX = 4
    set_dl_precoder(poisson_basestation, new("parameters.precoders", "PrecoderOlsmDl"))
    params.baseStationParameters["poissonBasestation"] = poisson_basestation

    return params
