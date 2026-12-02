"""Equivalente a scenarios.HetNet (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.cell_association_strategy import CellAssociationStrategy
from parameters.setting.channel_model import ChannelModel
from parameters.setting.indoor import Indoor
from parameters.setting.los import Los
from parameters.setting.must_idx import MUSTIdx
from parameters.setting.scheduler_type import SchedulerType

from ._deps import get_pathloss_model, new, set_pathloss_model


def het_net(params: Any) -> Any:
    """Cenário heterogêneo com vários tipos de estação base e usuário.

    Estações macro, pico e femto e usuários pedestres e veículos são
    colocados na região. Células femto são favorecidas na associação e NOMA
    é usado na transmissão. Os modelos de fading macroscópico são definidos
    individualmente por tipo de enlace. Decisões indoor e LOS são definidas
    por tipo de usuário; canais PDP para pedestres/veículos e AWGN/Rayleigh
    para usuários em clusters em torno das femto. Um scheduler round robin
    ponderado favorece usuários veiculares.

    see also launcher_files.launcher_het_net
    """
    # %% Configuração geral
    params.time.slotsPerChunk = 10
    params.time.feedbackDelay = 1  # feedback delay pequeno

    # parâmetros NOMA
    params.noma.mustIdx = MUSTIdx.Idx01
    params.noma.interferenceFactorSic = 0  # sem propagação de erro
    params.noma.deltaPairdB = 7
    # transmissão NOMA mesmo com CQI baixo do usuário distante
    params.noma.abortLowCqi = True

    # região de interesse
    params.regionOfInterest.xSpan = 300
    params.regionOfInterest.ySpan = 300

    # frequência da portadora e banda
    params.carrierDL.centerFrequencyGHz = 2  # em GHz
    params.transmissionParameters["DL"].bandwidthHz = 10e6  # em Hz

    # associa à célula de maior potência recebida - favorece femto
    params.cellAssociationStrategy = CellAssociationStrategy.maxReceivePower
    # MATLAB: [0, 0, 5] indexado por BaseStationType (macro, pico, femto)
    params.pathlossModelContainer.cellAssociationBiasdB = dict(
        zip(BaseStationType, [0, 0, 5])
    )

    # round robin ponderado - pesos definidos no usuário
    params.schedulerParameters.type = SchedulerType.roundRobin

    # resultados adicionais
    params.save.losMapUEAnt = True
    params.save.isIndoor = True

    # %% container de modelos de path loss
    indoor = Indoor.indoor
    outdoor = Indoor.outdoor
    LOS = Los.LOS
    NLOS = Los.NLOS

    # macro
    macro = BaseStationType.macro
    set_pathloss_model(params, macro, indoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    get_pathloss_model(params, macro, indoor, LOS).isLos = True
    set_pathloss_model(params, macro, indoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    get_pathloss_model(params, macro, indoor, NLOS).isLos = False
    set_pathloss_model(params, macro, outdoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    get_pathloss_model(params, macro, outdoor, LOS).isLos = True
    set_pathloss_model(params, macro, outdoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    get_pathloss_model(params, macro, outdoor, NLOS).isLos = False
    # pico
    pico = BaseStationType.pico
    set_pathloss_model(params, pico, indoor, LOS, new("parameters.pathloss_parameters", "FreeSpace"))
    set_pathloss_model(params, pico, indoor, NLOS, new("parameters.pathloss_parameters", "FreeSpace"))
    set_pathloss_model(params, pico, outdoor, LOS, new("parameters.pathloss_parameters", "FreeSpace"))
    set_pathloss_model(params, pico, outdoor, NLOS, new("parameters.pathloss_parameters", "FreeSpace"))
    # femto
    femto = BaseStationType.femto
    set_pathloss_model(params, femto, indoor, LOS, new("parameters.pathloss_parameters", "Indoor"))
    set_pathloss_model(params, femto, indoor, NLOS, new("parameters.pathloss_parameters", "Indoor"))
    set_pathloss_model(params, femto, outdoor, LOS, new("parameters.pathloss_parameters", "StreetCanyonLOS"))
    set_pathloss_model(params, femto, outdoor, NLOS, new("parameters.pathloss_parameters", "StreetCanyonNLOS"))

    # %% Elementos de rede
    # estações macro
    macro_bs = new("parameters.basestation", "HexGrid")
    macro_bs.interBSdistance = 120
    macro_bs.antenna = new("parameters.basestation.antennas", "Omnidirectional")
    macro_bs.antenna.nTX = 4
    macro_bs.antenna.transmitPower = 40
    macro_bs.antenna.baseStationType = BaseStationType.macro
    macro_bs.antenna.height = 35
    params.baseStationParameters["macro"] = macro_bs

    # estações pico ao longo de uma rua reta
    pos_pico = np.array([[-145, -75, 0, 75, 145],
                         [24, 36, 24, 36, 24]])
    street_pico_bs = new("parameters.basestation", "PredefinedPositions")
    street_pico_bs.positions = pos_pico
    street_pico_bs.antenna = new("parameters.basestation.antennas", "Omnidirectional")
    street_pico_bs.antenna.nTX = 1
    street_pico_bs.antenna.height = 5
    street_pico_bs.antenna.baseStationType = BaseStationType.pico
    street_pico_bs.antenna.transmitPower = 20
    params.baseStationParameters["pico"] = street_pico_bs

    # usuários em cluster com femto no centro
    clustered_user = new("parameters.user", "UniformCluster")
    clustered_user.density = 250e-6  # densidade de clusters
    clustered_user.clusterRadius = 5
    clustered_user.clusterDensity = 5e-2  # densidade de usuários no cluster
    clustered_user.nRX = 1
    clustered_user.speed = 0  # usuário estático
    clustered_user.movement = new("parameters.user.movement", "Static")
    clustered_user.schedulingWeight = 1  # não favorece este tipo
    clustered_user.indoorDecision = new("parameters.indoor_decision", "Static", Indoor.indoor)
    clustered_user.losDecision = new("parameters.los_decision", "StreetCanyon")
    clustered_user.channelModel = ChannelModel.Rayleigh
    clustered_user.withFemto = True
    clustered_user.femtoParameters.antenna = new("parameters.basestation.antennas", "Omnidirectional")
    clustered_user.femtoParameters.antenna.nTX = 1
    clustered_user.femtoParameters.antenna.height = 1.5
    clustered_user.femtoParameters.antenna.transmitPower = 1
    clustered_user.femtoParameters.antenna.baseStationType = BaseStationType.femto
    params.userParameters["clusterUser"] = clustered_user

    # pedestres
    poisson_pedestrians = new("parameters.user", "Poisson2D")
    poisson_pedestrians.nElements = 30
    poisson_pedestrians.nRX = 1
    poisson_pedestrians.speed = 0
    poisson_pedestrians.movement = new("parameters.user.movement", "Static")
    poisson_pedestrians.schedulingWeight = 10  # 10 blocos de recurso quando escalonado
    poisson_pedestrians.indoorDecision = new("parameters.indoor_decision", "Random", 0.5)
    poisson_pedestrians.losDecision = new("parameters.los_decision", "UrbanMacro5G")
    poisson_pedestrians.channelModel = ChannelModel.PedA
    params.userParameters["poissonUserPedestrian"] = poisson_pedestrians

    # carros distribuídos por processo de Poisson
    poisson_cars = new("parameters.user", "Poisson2D")
    poisson_cars.nElements = 30
    poisson_cars.nRX = 2
    poisson_cars.speed = 50 / 3.6
    poisson_cars.movement = new("parameters.user.movement", "RandomDirection")
    poisson_cars.schedulingWeight = 10
    poisson_cars.indoorDecision = new("parameters.indoor_decision", "Static", Indoor.outdoor)
    poisson_cars.losDecision = new("parameters.los_decision", "UrbanMacro5G")
    poisson_cars.channelModel = ChannelModel.VehB
    params.userParameters["poissonUserCar"] = poisson_cars

    # carros na rua servidos pelas pico
    width_y = 8
    width_x = 150
    n_user = 30
    x_random = width_x * np.random.rand(n_user) - width_x / 2
    y_random = 30 + width_y * np.random.rand(n_user) - width_y / 2
    pos_user3 = np.vstack([x_random, y_random, 1.5 * np.ones(n_user)])
    street_cars = new("parameters.user", "PredefinedPositions")
    street_cars.positions = pos_user3
    street_cars.nRX = 2
    street_cars.speed = 100 / 3.6
    street_cars.movement = new("parameters.user.movement", "RandomDirection")
    street_cars.schedulingWeight = 10
    street_cars.indoorDecision = new("parameters.indoor_decision", "Static", Indoor.outdoor)
    street_cars.losDecision = new("parameters.los_decision", "Static")
    street_cars.losDecision.isLos = True
    street_cars.channelModel = ChannelModel.VehA
    params.userParameters["vehicle"] = street_cars

    return params
