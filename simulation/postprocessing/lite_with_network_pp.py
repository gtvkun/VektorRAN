"""Equivalente a simulation.postprocessing.LiteWithNetworkPP (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from ..results.results_lite import ResultsLite
from ..results.results_network import ResultsNetwork
from .postprocessor_superclass import PostprocessorSuperclass


class LiteWithNetworkPP(PostprocessorSuperclass):
    """Postprocessor para simulação lite com a geometria de rede salva."""

    @staticmethod
    def combine_results(chunk_result_list: list) -> ResultsLite:
        """Combina os resultados de todos os chunks num ResultsLite (com rede)."""
        pp = PostprocessorSuperclass
        result = ResultsLite()
        result.params = chunk_result_list[0].params

        network_elements = pp.extract_network_elements(chunk_result_list)
        result.networkResults = ResultsNetwork(result.params, network_elements)

        (result.liteSinrDLdB, result.liteSinrULdB,
         result.liteSnrDLdB, result.liteSnrULdB) = pp.extract_lite_sinr_and_snr(chunk_result_list)
        result.widebandSinrdB = pp.extract_wideband_sinr(chunk_result_list)
        result.isNewSegment = pp.extract_is_new_segment(chunk_result_list)
        result.userToBSassignment = pp.extract_user_to_bs_assignment(chunk_result_list)
        result.additional = pp.extract_additional_results(chunk_result_list)
        return result

    @staticmethod
    def collect_network_setup(simulation_object: Any):
        return PostprocessorSuperclass._collect_full_network_setup(simulation_object)

    @staticmethod
    def estimate_result_size(params: Any) -> float:
        mem = ResultsLite.estimate_result_size(params)
        mem += ResultsNetwork.estimate_result_size(params)
        return mem
