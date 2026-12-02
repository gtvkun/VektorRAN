"""Equivalente a trafficModels.DataPacket (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math
import warnings
from typing import Optional


class DataPacket:
    """Cria pacotes de dados a serem adicionados ao buffer de pacotes.

    Os pacotes são discriminados por suas propriedades.

    see also traffic_models.PacketProcessing
    """

    def __init__(self, packetSize: float, generationTime: float, id: int) -> None:
        """Construtor.

        input:
            packetSize:     tamanho do pacote em bits
            generationTime: slot de geração do pacote
            id:             número de identificação do pacote (1, 2, ...)
        """
        # tempo de geração do pacote em slots
        self.generationTime: float = generationTime
        # tempo de transmissão com sucesso em slots
        self.successTime: float = math.inf
        # tamanho do pacote em bits
        self.packetSize: float = packetSize
        # bits restantes do pacote após uma transmissão (MATLAB: [])
        self.remPacketSize: Optional[float] = None
        # número de identificação do pacote
        self.id: int = id

        # verifica parâmetros
        self.check_parameters_packet()

    def get_size(self) -> float:
        """Retorna o tamanho do pacote em bits."""
        return self.packetSize

    def get_generation_slot(self) -> float:
        """Retorna o slot de geração do pacote."""
        return self.generationTime

    def get_success_slot(self) -> float:
        """Retorna o slot de transmissão com sucesso do pacote."""
        return self.successTime

    def get_left_bits(self) -> Optional[float]:
        """Retorna o número de bits restantes do pacote."""
        return self.remPacketSize

    def set_left_bits(self, bits: float) -> None:
        """Define o número de bits restantes do pacote."""
        self.remPacketSize = bits

    def set_success_slot(self, time: float) -> None:
        """Define o slot de transmissão com sucesso do pacote."""
        self.successTime = time

    def check_parameters_packet(self) -> None:
        """Verifica compatibilidade dos parâmetros."""
        if self.packetSize <= 0:
            warnings.warn(
                "DATAPACKET:PacketSizeCompatibility - Packet size must be positive value"
            )

        if math.floor(self.generationTime) != self.generationTime or self.generationTime <= 0:
            warnings.warn(
                "DATAPACKET:GenerationTimeCompatibility - Generation time must be positive integer"
            )

        if math.floor(self.id) != self.id or self.id <= 0:
            warnings.warn(
                "DATAPACKET:IDCompatibility - Packet identification number must be positive integer"
            )

        if self.successTime != math.inf:
            warnings.warn(
                "DATAPACKET:SucessTimeCompatibility - Initial successful transmission time must be Infinite"
            )
