"""Equivalente a trafficModels.Gaming (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._distributions import uniform
from .packet_processing import PacketProcessing


class Gaming(PacketProcessing):
    """Modelo de tráfego de jogos.

    Tráfego em tempo real gerado por usuários em jogos interativos via
    Internet. Os pacotes têm cabeçalho UDP após compressão de cabeçalho.

    see also traffic_models.PacketProcessing, network_elements.ue.User
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()

        # parâmetros A e B da uniforme do instante do pacote inicial (s)
        self.initialPacketA: float = 0
        self.initialPacketB: float = 40e-3
        # parâmetros (Gumbel/GEV) do tempo entre chegadas (s)
        self.MuArrival: float = 55e-3
        self.sigmaArrival: float = 6e-3
        # parâmetros (Gumbel/GEV) do tamanho do pacote (bytes)
        self.MuSize: float = 120
        self.sigmaSize: float = 36
        # overhead do cabeçalho UDP em bytes
        self.UDPHeader: float = 2
        # instante de geração do pacote inicial
        self.initialPacketTime: float = 0
        # número de slots para gerar novo pacote
        self.packetArrival: float = 0
        # tamanho do pacote em bits
        self.packetSize: float = 0

        self.delayConstraint = trafficModelParams.delayConstraint

        # distribuição uniforme do instante do pacote inicial
        distribution = uniform(self.initialPacketA, self.initialPacketB)

        # instante do pacote inicial em ms (= número de slots)
        self.initialPacketTime = math.ceil(float(distribution.ppf(np.random.rand())) * 1e3)
        if self.initialPacketTime == 0:
            self.initialPacketTime = 1

        # tempo entre chegadas de pacotes
        self.packetArrival = math.floor(
            (self.MuArrival - (self.sigmaArrival * math.log(-math.log(np.random.rand())))) * 1e3
        )

        # tamanho do pacote
        self.packetSize = math.floor(
            (self.MuSize - (self.sigmaSize * math.log(-math.log(np.random.rand())))
             + self.UDPHeader) * 8
        )

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        # gera pacote inicial
        no_slots = 0
        super().check_new_packet(self.packetSize, no_slots, iSlot, self.initialPacketTime)

        # gera próximos pacotes
        if iSlot > self.initialPacketTime:
            next_packet_time = self.initialPacketTime + self.packetArrival
            super().check_new_packet(self.packetSize, self.packetArrival, iSlot,
                                     next_packet_time)
