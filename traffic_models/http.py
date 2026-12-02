"""Equivalente a trafficModels.HTTP (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math
from typing import Any

from ._distributions import (
    exponential,
    generalized_pareto,
    lognormal,
    matlab_mod,
    randi,
    truncated_random,
)
from .packet_processing import PacketProcessing


class HTTP(PacketProcessing):
    """Web-browsing usando Hypertext Transfer Protocol.

    Uma página web consiste de um objeto principal e objetos embutidos. O
    tempo que o usuário passa lendo a página antes de ir para outra é o
    tempo de leitura.

    see also traffic_models.PacketProcessing, network_elements.ue.User
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()

        # arquivo principal (bytes) - lognormal truncada
        self.maxMainFile: float = 2e6
        self.minMainFile: float = 100
        self.sigmaMainFile: float = 1.37
        self.meanMainFile: float = 8.37
        # arquivo embutido (bytes) - lognormal truncada
        self.maxEmbFile: float = 2e6
        self.minEmbFile: float = 50
        self.sigmaEmbFile: float = 2.36
        self.meanEmbFile: float = 6.17
        # tempo de leitura (s) - exponencial
        self.meanReadingTime: float = 30
        self.lambda_: float = 0.033  # 'lambda' é palavra reservada em Python
        # número de arquivos embutidos - Pareto truncada
        self.k: float = 2
        self.alpha: float = 1.1
        self.m: float = 55
        # tamanhos de pacote em bits
        self.mainPacketSize: float = 0
        self.embPacketSize: float = 0
        # número de arquivos embutidos por página (contínuo, como no Vienna)
        self.nEmbFiles: float = 0
        # número de slots para gerar novo pacote principal
        self.mainNoSlots: float = 0
        # instante inicial do arquivo principal
        self.mainInitialTime: float = 0

        self.delayConstraint = trafficModelParams.delayConstraint

        # tamanho do arquivo principal
        distribution = lognormal(self.meanMainFile, self.sigmaMainFile)
        self.mainPacketSize = math.ceil(
            truncated_random(distribution, self.minMainFile, self.maxMainFile) * 8
        )

        # tamanho do arquivo embutido
        distribution = lognormal(self.meanEmbFile, self.sigmaEmbFile)
        self.embPacketSize = math.ceil(
            truncated_random(distribution, self.minEmbFile, self.maxEmbFile) * 8
        )

        # número de arquivos embutidos por página
        distribution = generalized_pareto(1 / self.alpha, self.k / self.alpha, self.k)
        self.nEmbFiles = truncated_random(distribution, self.k, self.m)

        # tempo de leitura
        percentile = 1 / self.lambda_ + 1 / self.lambda_ * 10
        distribution = exponential(self.meanReadingTime)
        self.mainNoSlots = math.ceil(
            truncated_random(distribution, percentile / 10000, percentile) * 1e3
        )

        # instante inicial
        self.mainInitialTime = randi(self.mainNoSlots)

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        # gera pacote principal
        super().check_new_packet(self.mainPacketSize, self.mainNoSlots, iSlot,
                                 self.mainInitialTime)

        emb_no_slots = 0
        emb_initial_time = iSlot

        # gera pacotes embutidos
        if iSlot == self.mainInitialTime or not matlab_mod(iSlot - self.mainInitialTime,
                                                           self.mainNoSlots):
            if self.nEmbFiles > 0:
                # MATLAB: for ii = 1:nEmbFiles (nEmbFiles não inteiro -> floor)
                for _ in range(int(math.floor(self.nEmbFiles))):
                    super().check_new_packet(self.embPacketSize, emb_no_slots, iSlot,
                                             emb_initial_time)
