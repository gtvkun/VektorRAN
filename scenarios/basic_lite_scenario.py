"""Equivalente a scenarios.basicLiteScenario (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.channel_model import ChannelModel
from parameters.setting.indoor import Indoor
from parameters.setting.interference import Interference
from parameters.setting.los import Los

from ._deps import get_pathloss_model, new, set_pathloss_model


def basic_lite_scenario(params: Any) -> Any:
    """Cenário simples no modo de simulação lite.

    Cria um cenário com estações base em anéis de uma grade hexagonal,
    usuários distribuídos por um processo pontual de Poisson e uma parede
    grande.

    see also launcher_files.launcher_lite_simulation
    """
    # %% Configuração geral
    params.time.slotsPerChunk = 10

    # pós-processamento
    params.postprocessor = new("simulation.postprocessing", "LiteWithNetworkPP")

    # região de interesse e região de interferência
    params.regionOfInterest.xSpan = 600
    params.regionOfInterest.ySpan = 600
    params.regionOfInterest.zSpan = 150
    params.regionOfInterest.interference = Interference.regionIndependentUser
    params.regionOfInterest.interferenceRegionFactor = 1.5

    # path loss
    indoor = Indoor.indoor
    outdoor = Indoor.outdoor
    LOS = Los.LOS
    NLOS = Los.NLOS

    # modelos de path loss
    macro = BaseStationType.macro
    set_pathloss_model(params, macro, indoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro3D"))
    set_pathloss_model(params, macro, indoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro3D"))
    set_pathloss_model(params, macro, outdoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro3D"))
    set_pathloss_model(params, macro, outdoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro3D"))
    get_pathloss_model(params, macro, indoor, LOS).isIndoor = True
    get_pathloss_model(params, macro, indoor, NLOS).isIndoor = True
    get_pathloss_model(params, macro, outdoor, LOS).isIndoor = False
    get_pathloss_model(params, macro, outdoor, NLOS).isIndoor = False
    get_pathloss_model(params, macro, indoor, LOS).isLos = True
    get_pathloss_model(params, macro, indoor, NLOS).isLos = False
    get_pathloss_model(params, macro, outdoor, LOS).isLos = True
    get_pathloss_model(params, macro, outdoor, NLOS).isLos = False

    # %% Geometria da rede
    # parede
    wall = new("parameters.blockages", "PredefinedWall")
    wall.cornerList = 200 * np.array([[0, 0, 1, 1, 0],
                                      [0, 0, 1, 1, 0],
                                      [0, 0.5, 0.5, 0, 0]])
    wall.loss = 10
    wall.positions = np.array([[-250], [-250], [0]])
    params.wallParameters["predefWall"] = wall

    # estações base
    hex_ring = new("parameters.basestation", "HexRing")
    hex_ring.interBSdistance = 150
    hex_ring.nRing = 3
    params.baseStationParameters["hexRing"] = hex_ring

    # usuários
    poisson_users_siso = new("parameters.user", "Poisson2D")
    poisson_users_siso.density = 200e-6
    poisson_users_siso.nRX = 1
    poisson_users_siso.nTX = 1
    poisson_users_siso.indoorDecision = new("parameters.indoor_decision", "Random", 0.1)
    poisson_users_siso.losDecision = new("parameters.los_decision", "Geometry")
    poisson_users_siso.transmitPower = 1
    poisson_users_siso.channelModel = ChannelModel.TU
    params.userParameters["poissonUser"] = poisson_users_siso

    # usuários na região de interferência
    interference_user = new("parameters.user", "InterferenceRegion")
    interference_user.nElements = 30
    interference_user.nRX = 1
    interference_user.nTX = 1
    interference_user.indoorDecision = new("parameters.indoor_decision", "Random", 0.5)
    interference_user.losDecision = new("parameters.los_decision", "Random")
    interference_user.losDecision.losProbability = 0.5
    interference_user.transmitPower = 1
    interference_user.channelModel = ChannelModel.PedA
    params.userParameters["interferenceUser"] = interference_user

    return params
