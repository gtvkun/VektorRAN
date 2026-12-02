"""Equivalente a scenarios.ManhattanTR38901 (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.channel_model import ChannelModel
from parameters.setting.cqi_parameter_type import CqiParameterType
from parameters.setting.indoor import Indoor
from parameters.setting.los import Los
from parameters.setting.must_idx import MUSTIdx
from parameters.setting.network_element_technology import NetworkElementTechnology
from parameters.setting.precoder_analog_type import PrecoderAnalogType
from parameters.setting.scheduler_type import SchedulerType

from ._deps import get_pathloss_model, new, set_dl_precoder, set_pathloss_model


def manhattan_tr38901(params: Any) -> Any:
    """Grade Manhattan com ruas e bloqueios, canal 3D (TR 38.901) e HARQ.

    Estações base no topo de prédios; usuários distribuídos por processo de
    Poisson nas ruas e em toda a região. Usa arrays de antenas e HARQ.

    see also launcher_files.launcher_manhattan_tr38901
    """
    # %% Configuração geral
    params.time.slotsPerChunk = 10
    params.useHARQ = True  # habilita HARQ
    params.noma.mustIdx = MUSTIdx.Idx00  # desabilitado para usar HARQ
    params.transmissionParameters["DL"].cqiParameterType = CqiParameterType.Cqi64QAM  # único compatível com HARQ
    params.time.feedbackDelay = 1  # necessário para HARQ

    # região de interesse
    params.regionOfInterest.xSpan = 300
    params.regionOfInterest.ySpan = 300
    params.regionOfInterest.zSpan = 100

    # scheduler best CQI
    params.schedulerParameters.type = SchedulerType.bestCqi

    # resultados adicionais
    params.save.losMapUEAnt = True  # para plotar conexões LOS
    params.save.isIndoor = True  # para plotar usuários indoor/outdoor

    # modelo de path loss
    indoor = Indoor.indoor
    outdoor = Indoor.outdoor
    LOS = Los.LOS
    NLOS = Los.NLOS
    macro = BaseStationType.macro
    set_pathloss_model(params, macro, indoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    set_pathloss_model(params, macro, indoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    set_pathloss_model(params, macro, outdoor, LOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    set_pathloss_model(params, macro, outdoor, NLOS, new("parameters.pathloss_parameters", "UrbanMacro5G"))
    get_pathloss_model(params, macro, indoor, LOS).isLos = True
    get_pathloss_model(params, macro, indoor, NLOS).isLos = False
    get_pathloss_model(params, macro, outdoor, LOS).isLos = True
    get_pathloss_model(params, macro, outdoor, NLOS).isLos = False

    # %% Elementos de rede
    # cidade Manhattan
    manhattan_city = new("parameters.city", "Manhattan")
    manhattan_city.ySize = 60
    manhattan_city.xSize = 60
    manhattan_city.streetWidth = 25
    manhattan_city.minBuildingHeight = 20
    manhattan_city.maxBuildingHeight = 60
    manhattan_city.heightRandomSeed = "shuffle"
    manhattan_city.wallLossdB = 10
    manhattan_city.saveFile = None
    manhattan_city.loadFile = None
    manhattan_city.makeStreets = True  # importante para gerar usuários Poisson nas ruas
    params.cityParameters["manhattan"] = manhattan_city

    # Estações base
    n_ant_element = 4  # corresponde a 4x4
    antenna = new("parameters.basestation.antennas", "AntennaArray")
    # elementos por painel na horizontal e vertical
    antenna.nH = n_ant_element
    antenna.nV = n_ant_element
    # painéis na horizontal e vertical
    antenna.nPH = 1  # painel único
    antenna.nPV = 1  # painel único
    # cadeias RF de transmissão
    antenna.nTX = n_ant_element ** 2
    antenna.N1 = n_ant_element  # cadeias tx horizontais
    antenna.N2 = n_ant_element  # cadeias tx verticais
    antenna.dH = 0.5  # espaçamento horizontal
    antenna.dV = 0.5  # espaçamento vertical
    antenna.precoderAnalogType = PrecoderAnalogType.none  # desabilita precoder analógico
    antenna.height = 4
    antenna.transmitPower = 40
    antenna.numerology = 0  # mesma tecnologia/numerologia para HARQ
    antenna.technology = NetworkElementTechnology.LTE

    # estações macro no topo dos prédios
    macro_on_buildings = new("parameters.basestation", "MacroOnBuildings")
    macro_on_buildings.occupationProbability = 0.5  # probabilidade de prédio ocupado por estação base
    macro_on_buildings.margin = 2
    macro_on_buildings.antenna = antenna
    set_dl_precoder(macro_on_buildings, new("parameters.precoders", "Kronecker"))
    macro_on_buildings.precoder.DL.horizontalOversampling = 1  # menor resolução, menor tempo
    macro_on_buildings.precoder.DL.verticalOversampling = 1
    params.baseStationParameters["macroOnBuildings"] = macro_on_buildings

    # usuários
    poisson_users = new("parameters.user", "Poisson2D")
    poisson_users.nRX = 1
    poisson_users.density = 400e-6
    poisson_users.height = 1.8
    poisson_users.speed = 5 / 3.6
    poisson_users.channelModel = ChannelModel.TR38901
    # poisson_users.channelModel = ChannelModel.PedA  # descomente se TR38901 indisponível
    poisson_users.numerology = 0
    poisson_users.technology = NetworkElementTechnology.LTE
    params.userParameters["poissonUser"] = poisson_users

    # usuários nas ruas
    manhattan_users = new("parameters.user", "PoissonStreets")
    manhattan_users.density = 400e-6
    manhattan_users.height = 1.8
    manhattan_users.streetSystemName = "manhattan"
    manhattan_users.nRX = 1
    manhattan_users.speed = 5 / 3.6
    manhattan_users.channelModel = ChannelModel.TR38901
    # manhattan_users.channelModel = ChannelModel.PedA  # descomente se TR38901 indisponível
    manhattan_users.numerology = 0
    manhattan_users.technology = NetworkElementTechnology.LTE
    params.userParameters["manhattanusers"] = manhattan_users

    return params
