"""Equivalente a trafficModels.ConstantRate (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from ._distributions import randi
from .packet_processing import PacketProcessing


class ConstantRate(PacketProcessing):
    """Geração de pacotes de tamanho e taxa de chegada fixos.

    see also traffic_models.PacketProcessing, network_elements.ue.User,
    parameters.user.traffic_model.TrafficModel
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()

        # tamanho do pacote em bits
        self.size = trafficModelParams.size
        # número de slots necessários para gerar novo pacote
        self.numSlots = trafficModelParams.numSlots
        # instante inicial aleatório para geração de pacotes
        if trafficModelParams.initialTime == 0:
            self.initialTime = randi(self.numSlots)
        else:
            self.initialTime = trafficModelParams.initialTime

        self.delayConstraint = trafficModelParams.delayConstraint

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        super().check_new_packet(self.size, self.numSlots, iSlot, self.initialTime)
