"""Equivalente a scenarios.openStreetMap (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.channel_model import ChannelModel
from parameters.setting.cqi_parameter_type import CqiParameterType
from parameters.setting.indoor import Indoor
from parameters.setting.los import Los
from parameters.setting.network_element_technology import NetworkElementTechnology
from parameters.setting.spectrum_scheduler_type import SpectrumSchedulerType
from parameters.setting.traffic_model_type import TrafficModelType

from ._deps import (
    check_toolbox,
    new,
    set_dl_precoder,
    set_pathloss_model,
    set_tech_precoder,
)


def open_street_map(params: Any) -> Any:
    """Cenário com ruas e bloqueios baseado em dados do OpenStreetMap.

    Estações base em posições predefinidas e usuários distribuídos
    aleatoriamente. Cada estação base tem uma antena 5G e uma LTE, com
    número igual de usuários 5G e LTE (os 5G têm taxa maior). O scheduler
    de espectro dinâmico aloca espectro conforme o tráfego. Modulações até
    1024-QAM são usadas.

    input:
        params: parameters.parameters.Parameters
    output:
        params: parameters.parameters.Parameters com o cenário configurado

    see also launcher_files.launcher_open_street_map
    """
    # %% Configuração geral
    params.time.slotDuration = 1e-3
    params.time.slotsPerChunk = 15

    # tipo do scheduler de espectro
    params.schedulerParameters.spectrumScheduler = SpectrumSchedulerType.dynamicTraffic

    # habilita/desabilita INI
    params.calculateIni = True
    params.iniOversampling = 2

    # região de interesse
    params.regionOfInterest.xSpan = 400
    params.regionOfInterest.ySpan = 300
    params.regionOfInterest.zSpan = 50

    # parâmetros de transmissão
    params.carrierDL.centerFrequencyGHz = 2
    params.transmissionParameters["DL"].bandwidthHz = 10e6
    params.transmissionParameters["DL"].cqiParameterType = CqiParameterType.Cqi1024QAM

    # %% Bloqueios
    # A área real é especificada por latitudes e longitudes (obtidas em
    # openstreetmap.com via "Export").
    open_street_map_city = new("parameters.city", "OpenStreetMap")
    open_street_map_city.makeStreets = True
    open_street_map_city.latitude = [48.18970, 48.19305]
    open_street_map_city.longitude = [16.35773, 16.36580]
    open_street_map_city.streetWidth = 5
    # alturas aleatórias uniformes entre mínimo e máximo; seed inteira
    # opcional para reprodutibilidade
    open_street_map_city.minBuildingHeight = 10
    open_street_map_city.maxBuildingHeight = 25
    open_street_map_city.heightRandomSeed = "shuffle"
    open_street_map_city.wallLossdB = 0
    # a configuração da cidade pode ser salva/carregada de arquivos JSON
    open_street_map_city.saveFile = None
    open_street_map_city.loadFile = "dataFiles/blockages/OSMWien.json"
    params.cityParameters["OSMCity"] = open_street_map_city

    # %% container de modelos de path loss
    outdoor = Indoor.outdoor
    indoor = Indoor.indoor
    LOS = Los.LOS
    NLOS = Los.NLOS
    macro = BaseStationType.macro

    if check_toolbox("Communications"):
        # usa ray tracing se disponível - senão o default free space
        ray_tracing = new("parameters.pathloss_parameters", "RayTracing")
        ray_tracing.maxNumReflections = 3
        ray_tracing.cityMap = "dataFiles/blockages/OSMWien.osm"
        # (mesmo objeto/handle em todas as entradas, como no Vienna)
        set_pathloss_model(params, macro, outdoor, LOS, ray_tracing)
        set_pathloss_model(params, macro, outdoor, NLOS, ray_tracing)
        set_pathloss_model(params, macro, outdoor, LOS, ray_tracing)
        set_pathloss_model(params, macro, outdoor, NLOS, ray_tracing)
        set_pathloss_model(params, macro, indoor, LOS, ray_tracing)
        set_pathloss_model(params, macro, indoor, NLOS, ray_tracing)
        set_pathloss_model(params, macro, indoor, LOS, ray_tracing)
        set_pathloss_model(params, macro, indoor, NLOS, ray_tracing)

    # %% Estações base
    # antenas
    antenna_lte = new("parameters.basestation.antennas", "ThreeSector")
    antenna_lte.nTX = 4
    antenna_lte.numerology = 0  # numerologia 0
    antenna_lte.technology = NetworkElementTechnology.LTE
    antenna_lte.alwaysOn = False
    antenna_5g = new("parameters.basestation.antennas", "ThreeSector")
    antenna_5g.nTX = 4
    antenna_5g.numerology = 1  # numerologia 1
    antenna_5g.technology = NetworkElementTechnology.NRMN_5G
    antenna_5g.alwaysOn = False
    # precoders
    precoder_technology = new("parameters.precoders", "Technology")
    set_tech_precoder(precoder_technology, NetworkElementTechnology.LTE,
                      new("parameters.precoders", "LteDL"))
    set_tech_precoder(precoder_technology, NetworkElementTechnology.NRMN_5G,
                      new("parameters.precoders", "LteDL"))
    # primeira estação base
    bs1 = new("parameters.basestation", "PredefinedPositions")
    bs1.positions = np.array([[-191.968], [70.4545]])  # [x;y] na cidade OSM
    bs1.nSectors = 3
    bs1.antenna = [antenna_lte, antenna_5g]  # handles compartilhados, como no Vienna
    set_dl_precoder(bs1, precoder_technology)
    params.baseStationParameters["BS1"] = bs1
    # segunda estação base
    bs2 = new("parameters.basestation", "PredefinedPositions")
    bs2.positions = np.array([[147.677], [-30.2005]])  # [x;y] na cidade OSM
    bs2.nSectors = 3
    bs2.antenna = [antenna_lte, antenna_5g]
    set_dl_precoder(bs2, precoder_technology)
    params.baseStationParameters["BS2"] = bs2

    # %% Usuários
    # usuários LTE
    users_lte = new("parameters.user", "Poisson2D")
    users_lte.nElements = 50
    users_lte.nRX = 1
    users_lte.channelModel = ChannelModel.PedB
    users_lte.trafficModel.type = TrafficModelType.ConstantRate
    users_lte.trafficModel.size = 94
    users_lte.trafficModel.numSlots = 2
    users_lte.numerology = 0
    users_lte.technology = NetworkElementTechnology.LTE
    params.userParameters["LTE"] = users_lte
    # usuários 5G
    users_5g = new("parameters.user", "Poisson2D")
    users_5g.nElements = 50
    users_5g.nRX = 1
    users_5g.channelModel = ChannelModel.PedB
    users_5g.trafficModel.type = TrafficModelType.ConstantRate
    users_5g.trafficModel.size = 94 * 5
    users_5g.trafficModel.numSlots = 2
    users_5g.numerology = 1
    users_5g.technology = NetworkElementTechnology.NRMN_5G
    params.userParameters["5G"] = users_5g

    return params
