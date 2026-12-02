"""Equivalente a simulation.postprocessing.FullPP (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from ..results.results_full import ResultsFull
from ..results.results_network import ResultsNetwork
from .postprocessor_superclass import PostprocessorSuperclass


class FullPP(PostprocessorSuperclass):
    """Postprocessor de resultados completos (gerais + adicionais do SaveObject)."""

    @staticmethod
    def combine_results(chunk_result_list: list) -> ResultsFull:
        """Combina os resultados de todos os chunks num ResultsFull."""
        pp = PostprocessorSuperclass
        result = ResultsFull()

        # parâmetros da simulação
        result.params = chunk_result_list[0].params

        # elementos de rede de todos os chunks
        network_elements = pp.extract_network_elements(chunk_result_list)
        result.networkResults = ResultsNetwork(result.params, network_elements)

        # SNR e SINR lite
        (result.liteSinrDLdB, result.liteSinrULdB,
         result.liteSnrDLdB, result.liteSnrULdB) = pp.extract_lite_sinr_and_snr(chunk_result_list)
        result.widebandSinrdB = pp.extract_wideband_sinr(chunk_result_list)
        result.isNewSegment = pp.extract_is_new_segment(chunk_result_list)
        result.userThroughputBit = pp.extract_user_throughput(chunk_result_list)
        result.effectiveSinr = pp.extract_effective_sinr(chunk_result_list)
        result.userToBSassignment = pp.extract_user_to_bs_assignment(chunk_result_list)
        result.additional = pp.extract_additional_results(chunk_result_list)
        result.BLER = pp.extract_bler(chunk_result_list)
        result.transmissionLatency = pp.extract_transmission_latency(chunk_result_list)
        return result

    @staticmethod
    def collect_network_setup(simulation_object: Any):
        """Coleta a geometria de rede completa do chunk."""
        return PostprocessorSuperclass._collect_full_network_setup(simulation_object)

    @staticmethod
    def estimate_result_size(params: Any) -> float:
        """Tamanho estimado (bytes) dos resultados."""
        mem = ResultsFull.estimate_result_size(params)
        mem += ResultsNetwork.estimate_result_size(params)
        return mem
