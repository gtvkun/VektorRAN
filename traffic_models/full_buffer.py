"""Equivalente a trafficModels.FullBuffer (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math
from typing import Any

from .packet_processing import PacketProcessing


class FullBuffer(PacketProcessing):
    """Simulações full buffer: usuários têm quantidade ilimitada de dados.

    see also traffic_models.PacketProcessing, network_elements.ue.User,
    parameters.user.traffic_model.TrafficModel
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()
        # tamanho do pacote em bits
        self.size: float = math.inf
        # número de slots necessários para gerar novo pacote
        self.numSlots: float = 0
        # instante inicial da geração de pacotes
        self.fullBufferStart: float = 1

        self.delayConstraint = trafficModelParams.delayConstraint

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        super().check_new_packet(self.size, self.numSlots, iSlot, self.fullBufferStart)
