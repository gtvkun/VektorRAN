"""Equivalente a trafficModels.VoIP (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ._distributions import matlab_mod, randi
from .packet_processing import PacketProcessing


class VoIP(PacketProcessing):
    """Simulação de tráfego de voz sobre IP.

    A atividade de voz é modelada por uma cadeia de Markov de dois estados.
    Usa-se o codec AMR. Pacotes VoIP são gerados no período de atividade e
    pacotes SID (Silence Insertion Descriptor) no período de silêncio.

    see also traffic_models.PacketProcessing, network_elements.ue.User
    """

    def __init__(self, trafficModelParams: Any) -> None:
        """input: trafficModelParams: parameters.user.trafficModel.TrafficModel"""
        super().__init__()

        # probabilidade de transição inativo -> ativo
        self.c: float = 0.01
        # probabilidade de permanecer ativo
        self.d: float = 0.99
        # comprimento do quadro do codificador em s
        self.encoderFrameLength: float = 20e-3
        # tempo entre pacotes SID no silêncio em s
        self.silenceDuration: float = 160e-3
        # tamanho do pacote VoIP em bits
        self.voicePayload: float = 40 * 8
        # tamanho do pacote SID em bits
        self.SIDPayload: float = 15 * 8
        # estado de atividade de voz
        self.state: bool = True
        # instante do pacote VoIP inicial
        self.initialTime: float = 0
        # instante do pacote SID inicial (atualizado durante a simulação)
        self.initialTimeSID: float = 0
        # contador para atualizar o instante dos pacotes SID
        self.counter: int = 1

        self.delayConstraint = trafficModelParams.delayConstraint

        # instante inicial em ms (= número de slots)
        self.initialTime = randi(self.encoderFrameLength * 1e3)

        # instante inicial dos pacotes SID
        self.initialTimeSID = self.initialTime

    def check_new_packet(self, iSlot: float) -> None:  # type: ignore[override]
        """Verifica se um novo pacote deve ser gerado no slot atual."""
        voice_payload_arrival = self.encoderFrameLength * 1e3
        sid_payload_arrival = self.silenceDuration * 1e3

        # atualiza estado de atividade de voz
        if not matlab_mod(iSlot - self.initialTime, voice_payload_arrival):
            random_check = np.random.rand()
            if self.state:
                self.state = bool(random_check < self.d)
            else:
                self.state = bool(random_check < self.c)

            if self.state:
                # gera pacotes VoIP
                super().check_new_packet(self.voicePayload, voice_payload_arrival, iSlot,
                                         self.initialTime)
                self.initialTimeSID = self.initialTimeSID + (voice_payload_arrival * self.counter)
                self.counter = 1
            else:
                # gera pacotes SID
                super().check_new_packet(self.SIDPayload, sid_payload_arrival, iSlot,
                                         self.initialTimeSID)
                self.counter = self.counter + 1
