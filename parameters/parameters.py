"""Equivalente a parameters.Parameters (Vienna 5G SL Simulator)."""
from __future__ import annotations
import urllib.request
import warnings
from typing import Any, Optional
import numpy as np

# --- Importações dos arquivos locais da pasta 'parameters' ---
from .carrier import Carrier
from .noma import Noma
from .pathloss_model_container import PathlossModelContainer
from .save_object import SaveObject
from .scheduler_parameters import SchedulerParameters
from .shadow_fading_parameters import ShadowFadingParameters
from .small_scale_parameters import SmallScaleParameters
from .time import Time

# --- Importações dos arquivos da pasta 'parameters/region_of_interest' ---
from .region_of_interest.region_of_interest import RegionOfInterest

# --- Importações dos Enums da pasta 'parameters/setting' ---
from .setting.cell_association_strategy import CellAssociationStrategy
from .setting.channel_model import ChannelModel
from .setting.cqi_parameter_type import CqiParameterType
from .setting.interference import Interference
from .setting.scheduler_type import SchedulerType
from .setting.spectrum_scheduler_type import SpectrumSchedulerType

# --- Importações do _stubs (o que ainda falta traduzir) ---
from ._stubs import (
    ChannelModelParameters,
    FullPP,
    OpenStreetMap,
    RayTracing,
)

# --- Importações da pasta 'parameters/transmission_parameters' ---
from .transmission_parameters.transmission_parameters import TransmissionParameters


class Parameters:
    """Classe principal onde todos os parâmetros são definidos."""

    def __init__(self) -> None:
        # 1. Classes anexadas (sub-objetos)
        self.time: Time = Time()
        self.regionOfInterest: RegionOfInterest = RegionOfInterest()
        self.noma: Noma = Noma()
        self.smallScaleParameters: SmallScaleParameters = SmallScaleParameters()
        self.shadowFading: ShadowFadingParameters = ShadowFadingParameters()
        self.schedulerParameters: SchedulerParameters = SchedulerParameters()
        self.pathlossModelContainer: PathlossModelContainer = PathlossModelContainer()
        self.channelModelParameters: ChannelModelParameters = ChannelModelParameters()
        self.save: SaveObject = SaveObject()

        # 2. Mapas (containers.Map do MATLAB → dict Python)
        self.userParameters: dict[str, Any] = {}
        self.baseStationParameters: dict[str, Any] = {}
        self.cityParameters: dict[str, Any] = {}
        self.buildingParameters: dict[str, Any] = {}
        self.wallParameters: dict[str, Any] = {}
        self.streetNameToIndexMapping: dict[str, int] = {}

        # 3. Modo de transmissão
        self.transmissionParameters: dict[str, TransmissionParameters] = {
            "DL": TransmissionParameters.get_downlink_transmission_parameters()
        }

        # 4. Portadoras
        self.carrierDL: Carrier = Carrier()
        self.carrierDL.carrierNo = 1

        # 5. Associação de célula
        self.cellAssociationStrategy: CellAssociationStrategy = CellAssociationStrategy.maxSINR
        
        # 6. Pós-processador
        self.postprocessor: Any = FullPP()

        # 7. Flags e defaults escalares
        self.fastAveraging: bool = True
        self.bernoulliExperiment: bool = True
        self.maximumCorrelationDistance: float = 1.0
        self.useFeedback: bool = True
        self.calculateIni: int = 0
        self.iniOversampling: int = 1
        self.useHARQ: bool = False
        self.maxProgressReportFrequency: float = 5.0

        # 8. Setados por set_dependent_parameters ou no construtor
        self.timeMatrix: Optional[np.ndarray] = None
        self.liteSimulation: bool = False
        self.rayTracingUsed: bool = False

    # ------------------------------------------------------------------
    # check_parameters
    # ------------------------------------------------------------------
    def check_parameters(self) -> None:
        """Verifica compatibilidade de parâmetros; warning para configurações
        incomuns, erro para impossíveis."""
        # estimativa de tamanho dos resultados
        estimated_mb = self.postprocessor.estimateResultSize(self) / 1024 / 1024
        if estimated_mb > 1000:
            print(f"Estimated result size: {estimated_mb:.2f} MB")
            warnings.warn(
                "The simulation will need a lot of storage space. "
                "Consider reducing the amount of saved results "
                "by selecting fewer additional results if this is not intended.",
                UserWarning,
            )

        # chama check_parameters das sub-classes
        self.time.check_parameters()
        self.smallScaleParameters.check_parameters(
            self.userParameters, self.baseStationParameters
        )
        self.regionOfInterest.check_parameters()
        self.carrierDL.check_parameters()
        self.pathlossModelContainer.check_parameters()
        self.noma.check_parameters(self)
        self.transmissionParameters["DL"].check_parameters()
        self.schedulerParameters.check_parameters(self)
        self.save.check_parameters(self)

        # outras verificações
        self._check_network_element_parameters()
        self._check_technology_parameters()

        if self.carrierDL.bandwidthHz != self.transmissionParameters["DL"].bandwidthHz:
            warnings.warn(
                "warn:Bandwidth - The bandwidth set is not consistent.",
                UserWarning,
            )

        # validação do resource grid (numerologias)
        self.transmissionParameters["DL"].resourceGrid.checkConfig(self)

        # HARQ só pode ser usada em cenários específicos
        if self.useHARQ and not self.liteSimulation:
            self._disable_harq_if_incompatible()

        # feedback de downlink escolhido
        if self.transmissionParameters["DL"].feedbackType is None:
            warnings.warn(
                "PARAMETERS:feedbackType - No downlink feedback has been chosen.",
                UserWarning,
            )

        # ray tracing + wraparound + shadow fading
        if self.rayTracingUsed:
            self._check_ray_tracing_conflicts()

    def _disable_harq_if_incompatible(self) -> None:
        reasons = []
        if self.time.feedbackDelay > 1:
            reasons.append("feedback delay > 1")
        if self.schedulerParameters.spectrumScheduler in (
            SpectrumSchedulerType.dynamicTraffic,
            SpectrumSchedulerType.dynamicUser,
        ):
            reasons.append("dynamic spectrum scheduler")
        if self.noma.mustIdx != 0:
            reasons.append("NOMA")
        if self.transmissionParameters["DL"].cqiParameterType != CqiParameterType.Cqi64QAM:
            reasons.append("modulation table != 64-QAM")
        if self.schedulerParameters.type == SchedulerType.qosAware:
            reasons.append("QoS aware scheduler")
        if reasons:
            warnings.warn(
                f"warn:HARQdisabled - HARQ cannot be used with: {', '.join(reasons)}.",
                UserWarning,
            )
            self.useHARQ = False

    def _check_ray_tracing_conflicts(self) -> None:
        if self.regionOfInterest.interference == Interference.wraparound:
            warnings.warn(
                "warn:wrapRay - The combination of wraparound and ray tracing "
                "might lead to unexpected behavior, since buildings are not wrapped.",
                UserWarning,
            )
        if self.shadowFading.on:
            warnings.warn(
                "warn:shadowRay - The combination of shadow fading and ray tracing "
                "might lead to excessive path loss values.",
                UserWarning,
            )
        for city in self.cityParameters.values():
            if getattr(city, "wallLossdB", 0) != 0:
                warnings.warn(
                    "warn:lossRay - A wall loss is defined in combination with "
                    "the ray tracing path loss model. This might lead to excessive "
                    "path loss values.",
                    UserWarning,
                )
                break

    # ------------------------------------------------------------------
    # set_dependent_parameters
    # ------------------------------------------------------------------
    def set_dependent_parameters(self) -> None:
        """Calcula parâmetros dependentes: matriz de tempo, região de
        interferência, parâmetros de transmissão DL, banda da portadora,
        flag lite, flag ray tracing, e download do OSM se necessário."""
        # matriz de tempo
        self.timeMatrix = self.time.generate_time_matrix()

        # região de interferência
        self.regionOfInterest.create_interference_region()

        # parâmetros dependentes de transmissão DL
        self.transmissionParameters["DL"].set_dependent_parameters(self)

        # propaga a banda da transmissão para a portadora
        self.carrierDL.bandwidthHz = self.transmissionParameters["DL"].bandwidthHz

        # lite vs full (depende do tipo de postprocessor)
        self.liteSimulation = not isinstance(self.postprocessor, FullPP)

        # detecção de ray tracing
        self.rayTracingUsed = any(
            isinstance(model, RayTracing)
            for model in self.pathlossModelContainer.modelMap.values()
        )

        if self.rayTracingUsed:
            self._setup_ray_tracing_osm()

    def _setup_ray_tracing_osm(self) -> None:
        ray_tracer_file = "dataFiles/blockages/OSM.osm"
        for city in self.cityParameters.values():
            if not isinstance(city, OpenStreetMap):
                continue
            lon_min, lon_max = city.longitude
            lat_min, lat_max = city.latitude
            url = (
                "http://api.openstreetmap.org/api/0.6/map"
                f"?bbox={lon_min:f},{lat_min:f},{lon_max:f},{lat_max:f}"
            )
            # ATENÇÃO: urlwrite do MATLAB está deprecated; usamos urllib
            urllib.request.urlretrieve(url, ray_tracer_file)

            for model in self.pathlossModelContainer.modelMap.values():
                if isinstance(model, RayTracing) and not model.cityMap:
                    model.cityMap = ray_tracer_file

    # ------------------------------------------------------------------
    # find_maximum_speed
    # ------------------------------------------------------------------
    def find_maximum_speed(self) -> float:
        """Retorna a velocidade máxima entre todos os usuários (m/s).
        Usado para gerar os traces de canal."""
        user_keys = list(self.userParameters.keys())
        if not user_keys:
            return 5.0 / 3.6
        speeds = np.array([self.userParameters[k].speed for k in user_keys])
        return float(speeds.max())

    # ------------------------------------------------------------------
    # métodos privados de verificação
    # ------------------------------------------------------------------
    def _check_technology_parameters(self) -> None:
        """Verifica se cada antena tem usuário compatível e vice-versa."""
        used_tech_ue: set = set()
        for user in self.userParameters.values():
            used_tech_ue.update(np.atleast_1d(user.technology))

        used_tech_ant: set = set()
        for bs in self.baseStationParameters.values():
            for ant in np.atleast_1d(bs.antenna):
                used_tech_ant.update(np.atleast_1d(ant.technology))

        if used_tech_ant != used_tech_ue:
            if len(used_tech_ant) > len(used_tech_ue):
                warnings.warn(
                    "TECHNOLOGY:Mapping - Some antennas have no users with "
                    "the same technology.",
                    UserWarning,
                )
            else:
                raise ValueError(
                    "TECHNOLOGY:Mapping - Some users have no antennas with "
                    "the same technology."
                )

    def _check_network_element_parameters(self) -> None:
        """Verifica cidades, usuários e estações base."""
        if len(self.cityParameters) > 1:
            warnings.warn(
                "warn:twocities - More than one city is defined, this could "
                "lead to unexpected behavior.",
                UserWarning,
            )
            if self.rayTracingUsed:
                warnings.warn(
                    "warn:twocities - The ray tracing path loss model can only "
                    "be used with one OSM city.",
                    UserWarning,
                )

        use_quadriga = False
        use_mult_antenna = False

        for user_param in self.userParameters.values():
            user_param.check_parameters(self)
            if user_param.channelModel == ChannelModel.Quadriga:
                use_quadriga = True

        for bs_param in self.baseStationParameters.values():
            bs_param.check_parameters(self)
            if len(np.atleast_1d(bs_param.antenna)) > 1:
                use_mult_antenna = True

        if use_quadriga and use_mult_antenna:
            warnings.warn(
                "warn:QuadDSS - The Quadriga channel model can only be used "
                "with single antennas at a base station.",
                UserWarning,
            )