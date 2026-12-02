"""Equivalente a trafficModels.VideoStreaming (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._distributions import generalized_pareto, randi, truncated_random
from .packet_processing import PacketProcessing


class VideoStreaming(PacketProcessing):
    """Simulação de tráfego de streaming de vídeo.

    Cada quadro de vídeo chega em intervalos regulares e é decomposto em
    fatias (pacotes). O codificador introduz tempos entre chegadas das
    fatias de um quadro.

    see also traffic_models.PacketProcessing, network_elements.ue.User
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()

        # tamanho da fatia (bytes) - Pareto truncada
        self.maxSlice: float = 250
        self.minSlice: float = 20
        self.alpha_Slice: float = 1.2
        # tamanho da fatia em bits
        self.sliceSize: float = 0
        # tempo entre chegadas de fatias (s) - Pareto truncada
        self.maxArrivalTime: float = 12.5e-3
        self.minArrivalTime: float = 2.5e-3
        self.alpha_ArrivalTime: float = 1.2
        # tempo entre chegadas de fatias em ms
        self.interArrivalTime: float = 0
        # tempo entre início de quadros em ms
        self.timeBetweenFrames: float = 100
        # instante inicial da primeira fatia
        self.initialTime: float = 0
        # número de fatias por quadro
        self.nSlices: int = 8

        self.delayConstraint = trafficModelParams.delayConstraint

        # tamanho da fatia
        distribution = generalized_pareto(1 / self.alpha_Slice,
                                          self.minSlice / self.alpha_Slice,
                                          self.minSlice)
        self.sliceSize = math.ceil(
            truncated_random(distribution, self.minSlice, self.maxSlice) * 8
        )

        # tempo entre chegadas de fatias de um quadro
        distribution = generalized_pareto(1 / self.alpha_ArrivalTime,
                                          self.minArrivalTime / self.alpha_ArrivalTime,
                                          self.minArrivalTime)
        self.interArrivalTime = math.ceil(
            truncated_random(distribution, self.minArrivalTime, self.maxArrivalTime) * 1e3
        )

        # instante inicial
        self.initialTime = randi(self.timeBetweenFrames)

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        # primeira fatia do quadro
        super().check_new_packet(self.sliceSize, self.timeBetweenFrames, iSlot,
                                 self.initialTime)

        # instantes iniciais das demais fatias
        next_slice_time = np.zeros(self.nSlices - 1)
        for ii in range(1, self.nSlices):
            next_slice_time[ii - 1] = self.initialTime + (self.interArrivalTime * ii)

        # demais fatias do quadro (o Vienna chama explicitamente
        # nextSliceTime(1) ... nextSliceTime(7))
        for ii in range(7):
            super().check_new_packet(self.sliceSize, self.timeBetweenFrames, iSlot,
                                     next_slice_time[ii])
