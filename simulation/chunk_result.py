"""Equivalente a simulation.ChunkResult (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ._utils import Struct

if TYPE_CHECKING:  # pragma: no cover
    from .chunk_simulation import ChunkSimulation


class ChunkResult:
    """Resultado de uma ChunkSimulation.

    Todos os resultados gerados pela ChunkSimulation são salvos nesta classe.
    """

    def __init__(self) -> None:
        # parameters.Parameters
        self.params: Any = None
        # [nSlots] bool indicador de novo segmento
        self.isNewSegment: Optional[np.ndarray] = None
        # número total de segmentos no chunk
        self.nSegment: int = 0
        # [nUserRoi x nSlots] SNR/SINR lite em dB
        self.liteSnrDLdB: Optional[np.ndarray] = None
        self.liteSnrULdB: Optional[np.ndarray] = None
        self.liteSinrDLdB: Optional[np.ndarray] = None
        self.liteSinrULdB: Optional[np.ndarray] = None
        # [nUsers x nSegment] SINR wideband em dB
        self.widebandSinrdB: Optional[np.ndarray] = None
        # [nSlotsPerChunk] lista de Structs com traces de cada slot
        self.trace: list = []
        # [nUser] lista com latências de transmissão ([nPackets] cada)
        self.transmissionLatency: list = []
        # Struct com a configuração de rede (ver PostprocessorSuperclass.collect_full_network_setup)
        self.networkSetup: Any = None
        # [nUsers x nSegment] índice (0-based) da BS associada a cada usuário
        self.userToBSassignment: Optional[np.ndarray] = None
        # resultados adicionais (ver parameters.SaveObject)
        self.addition: Struct = Struct()

    @property
    def nUser(self) -> int:
        """Número total de usuários."""
        return int(np.shape(self.widebandSinrdB)[0])

    @staticmethod
    def get_chunk_result(chunk_simulation: "ChunkSimulation") -> "ChunkResult":
        """Monta o ChunkResult a partir de uma ChunkSimulation já executada."""
        cs = chunk_simulation
        chunk_result = ChunkResult()
        is_roi = np.asarray(cs.isUserRoi, dtype=bool)

        # configuração básica
        chunk_result.liteSnrDLdB = cs.liteSnrDLdB[is_roi, :]
        chunk_result.liteSnrULdB = cs.liteSnrULdB[is_roi, :]
        chunk_result.liteSinrDLdB = cs.liteSinrDLdB[is_roi, :]
        chunk_result.liteSinrULdB = cs.liteSinrULdB[is_roi, :]
        chunk_result.trace = cs.trace
        chunk_result.networkSetup = cs.postprocessor.collect_network_setup(cs)
        chunk_result.params = cs.chunkConfig.params
        chunk_result.isNewSegment = cs.chunkConfig.isNewSegment
        chunk_result.nSegment = cs.nSegment
        chunk_result.userToBSassignment = cs.cellManager.userToBSassignment
        chunk_result.widebandSinrdB = cs.widebandSinrdB

        # latência para todos os usuários
        chunk_result.transmissionLatency = [
            cs.users[i_ue].trafficModel.get_transmission_latency()
            for i_ue in range(cs.nUsers)
        ]

        # resultados opcionais
        save = cs.chunkConfig.params.save
        if save.losMapUEAnt:
            chunk_result.addition.losMapUEAnt = cs.pathLossManager.isLos
        if save.isIndoor:
            chunk_result.addition.isIndoor = cs.pathLossManager.isIndoor
        if save.antennaBsMapper:
            chunk_result.addition.antennaBsMapper = cs.chunkConfig.antennaBsMapper
        if save.macroscopicFadingUEAnt:
            chunk_result.addition.macroscopicFadingUEAntdB = cs.macroscopicFadingdB
        if save.pathlossTableUEAnt:
            chunk_result.addition.pathlossTableUEAnt = cs.pathLossTableDLUEAnt
        if save.wallLoss:
            chunk_result.addition.wallLossdB = cs.wallLossdB
        if save.shadowFading:
            chunk_result.addition.shadowFadingdB = cs.shadowFadingdB
        if save.antennaGain:
            chunk_result.addition.antennaGaindB = cs.antennaGaindB
        if save.receivePower:
            chunk_result.addition.receivePowerdB = cs.receivePowerdB

        return chunk_result
