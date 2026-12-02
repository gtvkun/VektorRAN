"""
Stubs para dependências do pacote simulation que ainda não foram portadas.

NÃO IMPLEMENTAM COMPORTAMENTO REAL (exceto utilidades triviais de tools,
indicadas abaixo). Existem apenas para permitir importar e estruturar o
pacote simulation enquanto os outros pacotes são portados.

Para cada stub está indicado o import real esperado (seguindo PORTING.md).
Os nomes de métodos já estão em snake_case, exatamente como são chamados
pelo código de simulation, para que a troca seja trivial.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _not_ported(what: str):
    raise NotImplementedError(f"STUB: portar {what}")


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
class MiesmAverager:
    """STUB: portar tools.MiesmAverager  (-> tools.miesm_averager.MiesmAverager)."""

    def __init__(self, cqi_parameters: Any = None, file_name: str = "", fast_averaging: bool = True) -> None:
        self.cqiParameters = cqi_parameters
        self.fileName = file_name
        self.fastAveraging = fast_averaging


class AntennaBsMapper:
    """STUB: portar tools.AntennaBsMapper  (-> tools.antenna_bs_mapper.AntennaBsMapper).

    Esperado: ``antennaBsMap`` [nAntennas x ...] com o índice (0-based) da BS
    na coluna 0, e ``get_global_antenna_indices(iBS)`` com índices 0-based.
    """

    def __init__(self, base_station_list: list) -> None:
        self.antennaBsMap = np.zeros((0, 2), dtype=int)

    def get_global_antenna_indices(self, i_bs: int):
        _not_ported("tools.AntennaBsMapper.getGlobalAntennaIndices")


def dBto(x):
    """STUB funcional de tools.dBto (-> tools.d_bto / tools.db_to): dB -> linear."""
    return 10.0 ** (np.asarray(x, dtype=float) / 10.0)


def todB(x):
    """STUB funcional de tools.todB (-> tools.to_db): linear -> dB."""
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(x)


def my_ecdf(data, *args, **kwargs):
    """STUB funcional de tools.myEcdf (-> tools.my_ecdf): plota a ECDF."""
    import matplotlib.pyplot as plt

    x = np.sort(np.asarray(data, dtype=float).ravel())
    x = x[~np.isnan(x)]
    if x.size == 0:
        return None
    y = np.arange(1, x.size + 1) / x.size
    return plt.step(x, y, where="post", *args, **kwargs)


class myColors:
    """STUB de tools.myColors (-> tools.my_colors.myColors)."""
    matlabBlue = np.array([0.0, 0.4470, 0.7410])
    matlabRed = np.array([0.8500, 0.3250, 0.0980])
    black = np.array([0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# networkElements
# ---------------------------------------------------------------------------
class NetworkElementWithPosition:
    """STUB: portar networkElements.NetworkElementWithPosition
    (-> network_elements.network_element_with_position.NetworkElementWithPosition)."""

    @staticmethod
    def get_noise_power_w(network_elements: list, resource_grid: Any) -> np.ndarray:
        _not_ported("networkElements.NetworkElementWithPosition.getNoisePowerW")


class CompositeBasestation:
    """STUB: portar networkElements.bs.CompositeBasestation
    (-> network_elements.bs.composite_basestation.CompositeBasestation)."""


class CompositeBsTech:
    """STUB: portar networkElements.bs.compositeBsTyps.CompositeBsTech
    (-> network_elements.bs.composite_bs_typs.composite_bs_tech.CompositeBsTech)."""


# ---------------------------------------------------------------------------
# smallScaleFading
# ---------------------------------------------------------------------------
class Container:
    """STUB: portar smallScaleFading.Container (-> small_scale_fading.container.Container).

    ``get_channel_dl(user, antenna_list, i_slot)`` deve retornar uma
    sequência de tamanho nAntennas cujos elementos têm o campo ``H``
    [nRX x nTX x 1 x nRBFreq] (atributo ou chave de dict).
    """

    def __init__(self, chunk_config: Any, antenna_list: list, users: list, path_loss_manager: Any) -> None:
        pass

    def get_channel_dl(self, user: Any, antenna_list: list, i_slot: int):
        _not_ported("smallScaleFading.Container.getChannelDL")


class PDPcontainer:
    """STUB: portar smallScaleFading.PDPcontainer (-> small_scale_fading.pdp_container.PDPcontainer)."""

    def set_pdp_container(self, params: Any, resource_grid: Any) -> None:
        _not_ported("smallScaleFading.PDPcontainer.setPDPcontainer")

    def generate_traces(self, antennas: list, users: list) -> None:
        _not_ported("smallScaleFading.PDPcontainer.generateTraces")


# ---------------------------------------------------------------------------
# cellManagement
# ---------------------------------------------------------------------------
class CellAssociation:
    """STUB: portar cellManagement.CellAssociation (-> cell_management.cell_association.CellAssociation).

    ``userToBSassignment`` [nUsers x nSegment] com índices de BS 0-based.
    """

    def __init__(self, chunk_config: Any) -> None:
        self.userToBSassignment = None
        self.userToSubBSassignment = None

    def set_cell_association_table(self, macroscopic_fading_w: np.ndarray, user_noise_powers_w: np.ndarray):
        _not_ported("cellManagement.CellAssociation.setCellAssociationTable")

    def update_users_attached_to_base_stations(self, i_segment: int) -> None:
        _not_ported("cellManagement.CellAssociation.updateUsersAttachedToBaseStations")


# ---------------------------------------------------------------------------
# precoders.analog
# ---------------------------------------------------------------------------
class AnalogPrecoderSuperclass:
    """STUB: portar precoders.analog.AnalogPrecoderSuperclass
    (-> precoders.analog.analog_precoder_superclass.AnalogPrecoderSuperclass)."""

    @staticmethod
    def calculate_analog_precoder(antenna_list: list) -> None:
        _not_ported("precoders.analog.AnalogPrecoderSuperclass.calculateAnalogPrecoder")

    @staticmethod
    def check_config_static(base_station_list: list) -> None:
        _not_ported("precoders.analog.AnalogPrecoderSuperclass.checkConfigStatic")


# ---------------------------------------------------------------------------
# linkQualityModel / linkPerformanceModel
# ---------------------------------------------------------------------------
class InterNumerologyInterference:
    """STUB: portar linkQualityModel.InterNumerologyInterference
    (-> link_quality_model.inter_numerology_interference.InterNumerologyInterference)."""

    def __init__(self, resource_grid: Any = None, numerologies: Any = None, oversampling: int = 1) -> None:
        pass


class ZeroForcing:
    """STUB: portar linkQualityModel.ZeroForcing (-> link_quality_model.zero_forcing.ZeroForcing)."""

    def __init__(self, params: Any, resource_grid: Any, antenna_bs_mapper: Any) -> None:
        self.interferer = None

    def set_link_parameters(self, antenna_list: list, user: Any, ini_cache: Any) -> None:
        _not_ported("linkQualityModel.LinkQualityModel.setLinkParameters")

    def update_macroscopic(self, macroscopic_fading_w: np.ndarray, desired: np.ndarray) -> None:
        _not_ported("linkQualityModel.LinkQualityModel.updateMacroscopic")

    def update_small_scale(self, effective_channel) -> None:
        _not_ported("linkQualityModel.LinkQualityModel.updateSmallScale")

    def get_post_eq_sinr(self) -> np.ndarray:
        _not_ported("linkQualityModel.LinkQualityModel.getPostEqSinr")


class LinkPerformanceModel:
    """STUB: portar linkPerformanceModel.LinkPerformanceModel
    (-> link_performance_model.link_performance_model.LinkPerformanceModel)."""

    def __init__(self, sinr_averager: Any, transmission_parameters: Any,
                 bernoulli_experiment: bool, use_feedback: bool) -> None:
        pass

    def calculate_throughput(self, user: Any, sinr_db: np.ndarray, i_slot: int, n_tx: int):
        """Deve retornar (throughput, throughputBestCQI, effectiveSinr, BLER)."""
        _not_ported("linkPerformanceModel.LinkPerformanceModel.calculateThroughput")


# ---------------------------------------------------------------------------
# macroscopicPathlossModel
# ---------------------------------------------------------------------------
class PathLossManagement:
    """STUB: portar macroscopicPathlossModel.PathLossManagement
    (-> macroscopic_pathloss_model.path_loss_management.PathLossManagement)."""

    def __init__(self, pathloss_model_container: Any, params: Any,
                 building_list: list, wall_blockage_list: list) -> None:
        self.blockageMapUserAntennas = None
        self.isLos = None
        self.isIndoor = None

    def get_pathloss_table(self, antenna_list: list, users: list, is_new_segment: np.ndarray) -> np.ndarray:
        _not_ported("macroscopicPathlossModel.PathLossManagement.getPathlossTable")


# ---------------------------------------------------------------------------
# scheduler
# ---------------------------------------------------------------------------
class Scheduler:
    """STUB: portar scheduler.Scheduler (-> scheduler.scheduler.Scheduler)."""

    @staticmethod
    def generate_scheduler(params: Any, base_station: Any, sinr_averager: Any) -> "Scheduler":
        _not_ported("scheduler.Scheduler.generateScheduler")

    def update_attached_users(self, attached_users: list) -> None:
        _not_ported("scheduler.Scheduler.updateAttachedUsers")

    def schedule_dl(self, i_slot: int, effective_channel, macro_fading_power, antenna_list, user_throughput) -> None:
        _not_ported("scheduler.Scheduler.scheduleDL")

    def schedule_dl_dummy(self) -> None:
        _not_ported("scheduler.Scheduler.scheduleDLDummy")


class QoSAwareScheduler(Scheduler):
    """STUB: portar scheduler.QoSAwareScheduler (-> scheduler.qo_s_aware_scheduler.QoSAwareScheduler)."""
    blerBuffer = None


class BaseStationScheduling:
    """STUB: portar scheduler.signaling.BaseStationScheduling
    (-> scheduler.signaling.base_station_scheduling.BaseStationScheduling)."""

    def __init__(self, n_rb_freq: int, n_rb_time: int, max_group_size: int, n_tx: int) -> None:
        pass


# ---------------------------------------------------------------------------
# blockages / shadowing
# ---------------------------------------------------------------------------
class Blockage:
    """STUB: portar blockages.Blockage (-> blockages.blockage.Blockage)."""

    @staticmethod
    def get_ordered_wall_list(building_list: list, wall_blockage_list: list) -> list:
        _not_ported("blockages.Blockage.getOrderedWallList")


class ShadowFadingMapLinearFiltering:
    """STUB: portar shadowing.ShadowFadingMapLinearFiltering
    (-> shadowing.shadow_fading_map_linear_filtering.ShadowFadingMapLinearFiltering)."""

    def __init__(self, size_x, size_y, n_antennas, resolution, map_corr, mean_sfv, std_dev_sfv, decorr_dist) -> None:
        pass

    def get_pathloss_point(self, x: np.ndarray, y: np.ndarray, i_antenna: int) -> np.ndarray:
        _not_ported("shadowing.ShadowFadingMapLinearFiltering.getPathlossPoint")
