"""Stubs mínimos para dependências de ``scenarios`` ainda não portadas.

Cada classe só guarda os atributos que os cenários atribuem/leem. Elas são
usadas apenas como *fallback* por ``scenarios._deps.get_class`` quando a
classe real (em ``parameters.*``, ``simulation.*`` ou ``tools``) ainda não
existe ou não pode ser importada.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.channel_model import ChannelModel
from parameters.setting.indoor import Indoor
from parameters.setting.network_element_technology import NetworkElementTechnology
from parameters.setting.precoder_analog_type import PrecoderAnalogType
from parameters.setting.traffic_model_type import TrafficModelType


# ---------------------------------------------------------------------------
# parameters.precoders
# ---------------------------------------------------------------------------
class PrecoderParameters:
    """STUB: portar parameters.precoders.Parameters"""


class LteDL(PrecoderParameters):
    """STUB: portar parameters.precoders.LteDL"""


class Precoder5G(PrecoderParameters):
    """STUB: portar parameters.precoders.Precoder5G"""


class Kronecker(PrecoderParameters):
    """STUB: portar parameters.precoders.Kronecker"""

    def __init__(self) -> None:
        self.horizontalOversampling = 4
        self.verticalOversampling = 4


class ZeroForcing(PrecoderParameters):
    """STUB: portar parameters.precoders.ZeroForcing"""


class PrecoderOlsmDl(PrecoderParameters):
    """STUB: portar parameters.precoders.PrecoderOlsmDl"""


class Technology(PrecoderParameters):
    """STUB: portar parameters.precoders.Technology"""

    def __init__(self) -> None:
        self._tech2PrecoderParams: dict = {}
        self.set_tech_precoder(NetworkElementTechnology.LTE, LteDL())
        self.set_tech_precoder(NetworkElementTechnology.NRMN_5G, Precoder5G())

    def set_tech_precoder(self, technology, precoder) -> None:
        self._tech2PrecoderParams[technology] = precoder

    def get_tech_precoder(self, technology):
        return self._tech2PrecoderParams[technology]


# ---------------------------------------------------------------------------
# parameters.basestation.antennas
# ---------------------------------------------------------------------------
class AntennaParameters:
    """STUB: portar parameters.basestation.antennas.Parameters"""

    def __init__(self) -> None:
        self.nTX = 1
        self.nRX = 1
        self.transmitPower = math.nan
        self.height = 30
        self.baseStationType = BaseStationType.macro
        self.azimuth = 0
        self.elevation = 90
        self.numerology = 0
        self.technology = NetworkElementTechnology.LTE
        self.alwaysOn = True
        self.precoderAnalogType = PrecoderAnalogType.none
        self.rxNoiseFiguredB = 9


class Omnidirectional(AntennaParameters):
    """STUB: portar parameters.basestation.antennas.Omnidirectional"""


class ThreeSector(AntennaParameters):
    """STUB: portar parameters.basestation.antennas.ThreeSector"""


class AntennaArray(AntennaParameters):
    """STUB: portar parameters.basestation.antennas.AntennaArray"""

    def __init__(self) -> None:
        super().__init__()
        self.nH = 1
        self.nV = 1
        self.nPH = 1
        self.nPV = 1
        self.N1 = 1
        self.N2 = 1
        self.dH = 0.5
        self.dV = 0.5
        self.precoderAnalogType = PrecoderAnalogType.MIMO


# ---------------------------------------------------------------------------
# parameters.basestation
# ---------------------------------------------------------------------------
class BaseStationParameters:
    """STUB: portar parameters.basestation.Parameters"""

    def __init__(self) -> None:
        self.antenna: Any = Omnidirectional()
        self.nSectors = 1
        self.precoder = SimpleNamespace(DL=LteDL())
        self.indices: list = []


class BaseStationHexRing(BaseStationParameters):
    """STUB: portar parameters.basestation.HexRing"""

    def __init__(self) -> None:
        super().__init__()
        self.interBSdistance = 200
        self.nRing = 1


class BaseStationHexGrid(BaseStationParameters):
    """STUB: portar parameters.basestation.HexGrid"""

    def __init__(self) -> None:
        super().__init__()
        self.interBSdistance = 200


class BaseStationPoisson2D(BaseStationParameters):
    """STUB: portar parameters.basestation.Poisson2D"""

    def __init__(self) -> None:
        super().__init__()
        self.density = 0
        self.nElements = 0


class BaseStationPredefinedPositions(BaseStationParameters):
    """STUB: portar parameters.basestation.PredefinedPositions"""

    def __init__(self) -> None:
        super().__init__()
        self.positions = np.zeros((2, 0))


class BaseStationMacroOnBuildings(BaseStationParameters):
    """STUB: portar parameters.basestation.MacroOnBuildings"""

    def __init__(self) -> None:
        super().__init__()
        self.occupationProbability = 1
        self.margin = 0


# ---------------------------------------------------------------------------
# parameters.indoorDecision / parameters.losDecision
# ---------------------------------------------------------------------------
class IndoorDecisionGeometry:
    """STUB: portar parameters.indoorDecision.Geometry"""


class IndoorDecisionRandom:
    """STUB: portar parameters.indoorDecision.Random"""

    def __init__(self, indoorProbability: float = 0.5) -> None:
        self.indoorProbability = indoorProbability


class IndoorDecisionStatic:
    """STUB: portar parameters.indoorDecision.Static"""

    def __init__(self, isIndoor: Any = Indoor.outdoor) -> None:
        self.isIndoor = isIndoor == Indoor.indoor if isinstance(isIndoor, Indoor) else bool(isIndoor)


class LosDecisionGeometry:
    """STUB: portar parameters.losDecision.Geometry"""


class LosDecisionRandom:
    """STUB: portar parameters.losDecision.Random"""

    def __init__(self) -> None:
        self.losProbability = 0.5


class LosDecisionStatic:
    """STUB: portar parameters.losDecision.Static"""

    def __init__(self) -> None:
        self.isLos = False


class LosDecisionUrbanMacro5G:
    """STUB: portar parameters.losDecision.UrbanMacro5G"""


class LosDecisionStreetCanyon:
    """STUB: portar parameters.losDecision.StreetCanyon"""


# ---------------------------------------------------------------------------
# parameters.user.movement / parameters.user.trafficModel
# ---------------------------------------------------------------------------
class MovementStatic:
    """STUB: portar parameters.user.movement.Static"""


class MovementRandomWalk:
    """STUB: portar parameters.user.movement.RandomWalk"""

    def __init__(self) -> None:
        self.correlation = 0


class MovementRandomDirection:
    """STUB: portar parameters.user.movement.RandomDirection"""


class MovementPredefined:
    """STUB: portar parameters.user.movement.Predefined"""

    def __init__(self) -> None:
        self.positionList = np.zeros((3, 0))


class TrafficModel:
    """STUB: portar parameters.user.trafficModel.TrafficModel"""

    def __init__(self) -> None:
        self.type = TrafficModelType.FullBuffer
        self.size = 94
        self.numSlots = 2
        self.initialTime = 0
        self.delayConstraint = math.inf


# ---------------------------------------------------------------------------
# parameters.user
# ---------------------------------------------------------------------------
class UserParameters:
    """STUB: portar parameters.user.Parameters"""

    def __init__(self) -> None:
        self.nRX = 1
        self.nTX = 1
        self.speed = 0
        self.indoorDecision: Any = IndoorDecisionGeometry()
        self.losDecision: Any = LosDecisionGeometry()
        self.movement: Any = MovementStatic()
        self.transmitPower = 1
        self.rxNoiseFiguredB = 9
        self.channelModel = ChannelModel.AWGN
        self.numerology = 0
        self.technology = NetworkElementTechnology.LTE
        self.trafficModel: Any = TrafficModel()
        self.schedulingWeight = 1
        self.indices: list = []


class UserPoisson2D(UserParameters):
    """STUB: portar parameters.user.Poisson2D"""

    def __init__(self) -> None:
        super().__init__()
        self.density = 0
        self.nElements = 0
        self.height = 1.5


class UserInterferenceRegion(UserParameters):
    """STUB: portar parameters.user.InterferenceRegion"""

    def __init__(self) -> None:
        super().__init__()
        self.density = 0
        self.nElements = 0
        self.height = 1.5


class UserPredefinedPositions(UserParameters):
    """STUB: portar parameters.user.PredefinedPositions"""

    def __init__(self) -> None:
        super().__init__()
        self.positions = np.zeros((3, 0))


class UserPoissonStreets(UserParameters):
    """STUB: portar parameters.user.PoissonStreets"""

    def __init__(self) -> None:
        super().__init__()
        self.density = 0
        self.nElements = 0
        self.height = 1.5
        self.streetSystemName = ""


class UserUniformCluster(UserParameters):
    """STUB: portar parameters.user.UniformCluster"""

    def __init__(self) -> None:
        super().__init__()
        self.density = 0
        self.nElements = 0
        self.clusterCenters = np.zeros((2, 0))
        self.clusterRadius = 0
        self.clusterSize = 0
        self.clusterDensity = 0
        self.nClusterElements = 0
        self.height = 1.5
        self.withFemto = True
        self.femtoParameters: Any = BaseStationPredefinedPositions()
        self.femtoParameters.antenna = Omnidirectional()
        self.femtoParameters.antenna.baseStationType = BaseStationType.femto


# ---------------------------------------------------------------------------
# parameters.pathlossParameters
# ---------------------------------------------------------------------------
class PathlossParameters:
    """STUB: portar parameters.pathlossParameters.Parameters"""

    def __init__(self) -> None:
        self.isLos = True
        self.isIndoor = False


class UrbanMacro3D(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.UrbanMacro3D"""


class UrbanMacro5G(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.UrbanMacro5G"""


class FreeSpace(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.FreeSpace"""


class PathlossIndoor(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.Indoor"""


class StreetCanyonLOS(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.StreetCanyonLOS"""


class StreetCanyonNLOS(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.StreetCanyonNLOS"""


class RayTracing(PathlossParameters):
    """STUB: portar parameters.pathlossParameters.RayTracing"""

    def __init__(self) -> None:
        super().__init__()
        self.maxNumReflections = 0
        self.cityMap = ""


# ---------------------------------------------------------------------------
# parameters.blockages / parameters.city
# ---------------------------------------------------------------------------
class PredefinedWall:
    """STUB: portar parameters.blockages.PredefinedWall"""

    def __init__(self) -> None:
        self.cornerList = np.zeros((3, 0))
        self.loss = 0
        self.positions = np.zeros((3, 1))


class PredefinedBuilding:
    """STUB: portar parameters.blockages.PredefinedBuilding"""

    def __init__(self) -> None:
        self.floorPlan = np.zeros((2, 0))
        self.height = 0
        self.loss = 0
        self.positions = np.zeros((2, 1))


class CityParameters:
    """STUB: portar parameters.city.Parameters"""

    def __init__(self) -> None:
        self.streetWidth = 0
        self.minBuildingHeight = 0
        self.maxBuildingHeight = 0
        self.heightRandomSeed: Any = "shuffle"
        self.wallLossdB = 0
        self.saveFile = None
        self.loadFile = None
        self.makeStreets = False


class Manhattan(CityParameters):
    """STUB: portar parameters.city.Manhattan"""

    def __init__(self) -> None:
        super().__init__()
        self.xSize = 0
        self.ySize = 0


class OpenStreetMap(CityParameters):
    """STUB: portar parameters.city.OpenStreetMap"""

    def __init__(self) -> None:
        super().__init__()
        self.latitude = [0.0, 0.0]
        self.longitude = [0.0, 0.0]


# ---------------------------------------------------------------------------
# simulation.postprocessing
# ---------------------------------------------------------------------------
class PostProcessorSuperclass:
    """STUB: portar simulation.postprocessing.PostProcessorSuperclass"""

    def estimateResultSize(self, params) -> float:  # noqa: N802 (nome usado em Parameters)
        return 0.0

    def estimate_result_size(self, params) -> float:
        return 0.0


class FullPP(PostProcessorSuperclass):
    """STUB: portar simulation.postprocessing.FullPP"""


class LiteWithNetworkPP(PostProcessorSuperclass):
    """STUB: portar simulation.postprocessing.LiteWithNetworkPP"""


class LiteNoNetworkPP(PostProcessorSuperclass):
    """STUB: portar simulation.postprocessing.LiteNoNetworkPP"""


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
def check_toolbox(name: str) -> bool:
    """STUB: portar tools.checkToolbox

    No Python não há toolboxes do MATLAB; o Communications Toolbox (ray
    tracing) é considerado indisponível.
    """
    return False


# mapeamento (pacote Python, nome Vienna) -> stub
STUBS: dict[tuple[str, str], Any] = {
    ("parameters.precoders", "LteDL"): LteDL,
    ("parameters.precoders", "Precoder5G"): Precoder5G,
    ("parameters.precoders", "Kronecker"): Kronecker,
    ("parameters.precoders", "ZeroForcing"): ZeroForcing,
    ("parameters.precoders", "PrecoderOlsmDl"): PrecoderOlsmDl,
    ("parameters.precoders", "Technology"): Technology,
    ("parameters.basestation.antennas", "Omnidirectional"): Omnidirectional,
    ("parameters.basestation.antennas", "ThreeSector"): ThreeSector,
    ("parameters.basestation.antennas", "AntennaArray"): AntennaArray,
    ("parameters.basestation", "HexRing"): BaseStationHexRing,
    ("parameters.basestation", "HexGrid"): BaseStationHexGrid,
    ("parameters.basestation", "Poisson2D"): BaseStationPoisson2D,
    ("parameters.basestation", "PredefinedPositions"): BaseStationPredefinedPositions,
    ("parameters.basestation", "MacroOnBuildings"): BaseStationMacroOnBuildings,
    ("parameters.indoor_decision", "Geometry"): IndoorDecisionGeometry,
    ("parameters.indoor_decision", "Random"): IndoorDecisionRandom,
    ("parameters.indoor_decision", "Static"): IndoorDecisionStatic,
    ("parameters.los_decision", "Geometry"): LosDecisionGeometry,
    ("parameters.los_decision", "Random"): LosDecisionRandom,
    ("parameters.los_decision", "Static"): LosDecisionStatic,
    ("parameters.los_decision", "UrbanMacro5G"): LosDecisionUrbanMacro5G,
    ("parameters.los_decision", "StreetCanyon"): LosDecisionStreetCanyon,
    ("parameters.user.movement", "Static"): MovementStatic,
    ("parameters.user.movement", "RandomWalk"): MovementRandomWalk,
    ("parameters.user.movement", "RandomDirection"): MovementRandomDirection,
    ("parameters.user.movement", "Predefined"): MovementPredefined,
    ("parameters.user.traffic_model", "TrafficModel"): TrafficModel,
    ("parameters.user", "Poisson2D"): UserPoisson2D,
    ("parameters.user", "InterferenceRegion"): UserInterferenceRegion,
    ("parameters.user", "PredefinedPositions"): UserPredefinedPositions,
    ("parameters.user", "PoissonStreets"): UserPoissonStreets,
    ("parameters.user", "UniformCluster"): UserUniformCluster,
    ("parameters.pathloss_parameters", "UrbanMacro3D"): UrbanMacro3D,
    ("parameters.pathloss_parameters", "UrbanMacro5G"): UrbanMacro5G,
    ("parameters.pathloss_parameters", "FreeSpace"): FreeSpace,
    ("parameters.pathloss_parameters", "Indoor"): PathlossIndoor,
    ("parameters.pathloss_parameters", "StreetCanyonLOS"): StreetCanyonLOS,
    ("parameters.pathloss_parameters", "StreetCanyonNLOS"): StreetCanyonNLOS,
    ("parameters.pathloss_parameters", "RayTracing"): RayTracing,
    ("parameters.blockages", "PredefinedWall"): PredefinedWall,
    ("parameters.blockages", "PredefinedBuilding"): PredefinedBuilding,
    ("parameters.city", "Manhattan"): Manhattan,
    ("parameters.city", "OpenStreetMap"): OpenStreetMap,
    ("simulation.postprocessing", "FullPP"): FullPP,
    ("simulation.postprocessing", "LiteWithNetworkPP"): LiteWithNetworkPP,
    ("simulation.postprocessing", "LiteNoNetworkPP"): LiteNoNetworkPP,
    ("tools", "check_toolbox"): check_toolbox,
}
