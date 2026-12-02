"""Equivalente a trafficModels.FTP (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math
from typing import Any

from ._distributions import exponential, lognormal, randi, truncated_random
from .packet_processing import PacketProcessing


class FTP(PacketProcessing):
    """Modelo de tráfego File Transfer Protocol.

    Uma sessão FTP é uma sequência de transferências de arquivos separadas
    por tempos de leitura.

    see also traffic_models.PacketProcessing, network_elements.ue.User
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()

        # tamanho máximo do arquivo em bytes (truncamento superior da lognormal)
        self.maxFileSize: float = 5e6
        # sigma da lognormal truncada
        self.sigma: float = 0.35
        # mu da lognormal truncada
        self.meanFileSize: float = 14.45
        # média da exponencial (tempo de leitura) em segundos
        self.meanReadingTime: float = 180
        # lambda da exponencial ('lambda' é palavra reservada em Python)
        self.lambda_: float = 0.006
        # tamanho do pacote em bits
        self.packetSize: float = 0
        # número de slots necessários para gerar novo pacote
        self.numSlots: float = 0
        # instante inicial aleatório
        self.initialTime: float = 0

        self.delayConstraint = trafficModelParams.delayConstraint

        # distribuição lognormal truncada do tamanho do arquivo
        distribution = lognormal(self.meanFileSize, self.sigma)
        self.packetSize = math.ceil(
            truncated_random(distribution, self.maxFileSize / 10000, self.maxFileSize) * 8
        )

        # distribuição exponencial truncada do tempo de leitura
        percentile = 1 / self.lambda_ + 1 / self.lambda_ * 10
        distribution = exponential(self.meanReadingTime)
        # tempo de leitura em ms = número de slots para geração de pacote
        self.numSlots = math.ceil(
            truncated_random(distribution, percentile / 10000, percentile) * 1e3
        )

        # instante inicial
        self.initialTime = randi(self.numSlots)

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        super().check_new_packet(self.packetSize, self.numSlots, iSlot, self.initialTime)
