"""Equivalente a simulation.postprocessing.LiteNoNetworkPP (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from .._utils import Struct
from ..results.results_lite import ResultsLite
from .postprocessor_superclass import PostprocessorSuperclass


class LiteNoNetworkPP(PostprocessorSuperclass):
    """Postprocessor para simulações lite sem salvar a rede."""

    @staticmethod
    def combine_results(chunk_result_list: list) -> ResultsLite:
        """Combina os resultados de todos os chunks num ResultsLite."""
        pp = PostprocessorSuperclass
        result = ResultsLite()
        result.params = chunk_result_list[0].params

        (result.liteSinrDLdB, result.liteSinrULdB,
         result.liteSnrDLdB, result.liteSnrULdB) = pp.extract_lite_sinr_and_snr(chunk_result_list)
        result.widebandSinrdB = pp.extract_wideband_sinr(chunk_result_list)
        result.isNewSegment = pp.extract_is_new_segment(chunk_result_list)
        result.userToBSassignment = pp.extract_user_to_bs_assignment(chunk_result_list)
        result.additional = pp.extract_additional_results(chunk_result_list)
        return result

    @staticmethod
    def collect_network_setup(simulation_object: Any) -> Struct:
        """Não salva elementos de rede, só a configuração de segmentos."""
        return Struct(isNewSegment=simulation_object.chunkConfig.isNewSegment)

    @staticmethod
    def estimate_result_size(params: Any) -> float:
        return ResultsLite.estimate_result_size(params)
