"""Equivalente a simulation.results.TemporaryResult (Vienna 5G SL Simulator).

No MATLAB é uma *value class*; aqui um objeto novo é criado a cada slot
pela ChunkSimulation, então não há aliasing entre slots.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import Struct, dl, size2


class TemporaryResult:
    """Resultados temporários de um slot (filtrados depois pelo postprocessor)."""

    def __init__(self, chunk_simulation_object: Any) -> None:
        cs = chunk_simulation_object
        n_users = cs.nUsers
        save = cs.chunkConfig.params.save

        # resultados adicionais (0 = não salvo, como no Vienna)
        self.feedback: Any = 0
        self.userScheduling: Any = 0
        self.postEqualizationSinr: Any = 0
        self.postEqualizationPowerPerRb: Any = 0
        self.postEqualizationNoisePowerPerRb: Any = 0
        self.iniPowerPerRb: Any = 0
        self.interferencePowerPerRb: Any = 0
        self.sicPowerPerRb: Any = 0
        self.interLayerInterfererencePowerPerRb: Any = 0

        # inicializa propriedades
        self.BLER = Struct(DL=np.full(n_users, np.nan))
        self.throughputUser = Struct(DL=np.full(n_users, np.nan), DLBestCQI=np.full(n_users, np.nan))

        # número máximo de codewords de um usuário
        max_used_n_codeword = 0
        for user in cs.users:
            max_used_n_codeword = max(max_used_n_codeword, size2(dl(user.scheduling).CQI))

        self.effectiveSinr = Struct(DL=np.full((n_users, max_used_n_codeword), np.nan))

        # resultados do LQM
        if save.postEqSinr:
            self.postEqualizationSinr = [None] * n_users
        if save.postEqSignal:
            self.postEqualizationPowerPerRb = [None] * n_users
        if save.postEqNoise:
            self.postEqualizationNoisePowerPerRb = [None] * n_users
        if save.postEqIni:
            self.iniPowerPerRb = [None] * n_users
        if save.postEqInterference:
            self.interferencePowerPerRb = [None] * n_users
        if save.postEqSicPower:
            self.sicPowerPerRb = [None] * n_users
        if save.postEqInterLayerInterference:
            self.interLayerInterfererencePowerPerRb = [None] * n_users

        # feedback
        if save.feedback:
            self.feedback = Struct(DL=[None] * n_users)

        # sinalização do scheduler
        if save.userScheduling:
            self.userScheduling = Struct(DL=[None] * n_users)

    def to_struct(self) -> Struct:
        """Escreve o resultado temporário num struct."""
        return Struct(
            throughputUser=self.throughputUser,
            effectiveSinr=self.effectiveSinr,
            BLER=self.BLER,
            feedback=self.feedback,
            userScheduling=self.userScheduling,
            postEqualizationSinr=self.postEqualizationSinr,
            postEqualizationPowerPerRb=self.postEqualizationPowerPerRb,
            postEqualizationNoisePowerPerRb=self.postEqualizationNoisePowerPerRb,
            iniPowerPerRb=self.iniPowerPerRb,
            interferencePowerPerRb=self.interferencePowerPerRb,
            sicPowerPerRb=self.sicPowerPerRb,
            interLayerInterfererencePowerPerRb=self.interLayerInterfererencePowerPerRb,
        )

    def set_temporary_slot_result(self, chunk_simulation_object: Any) -> "TemporaryResult":
        """Copia os resultados deste slot da ChunkSimulation para o resultado temporário."""
        cs = chunk_simulation_object
        save = cs.chunkConfig.params.save

        for i_ue in range(cs.nUsers):
            lqm = cs.LQM.DL[i_ue]
            # resultados do LQM
            if save.postEqSinr:
                self.postEqualizationSinr[i_ue] = lqm.posteqSinr
            if save.postEqSignal:
                self.postEqualizationPowerPerRb[i_ue] = lqm.signal
            if save.postEqNoise:
                self.postEqualizationNoisePowerPerRb[i_ue] = lqm.postEqNoise
            if save.postEqIni:
                self.iniPowerPerRb[i_ue] = lqm.postEqIniPower
            if save.postEqInterference:
                self.interferencePowerPerRb[i_ue] = lqm.interference
            if save.postEqSicPower:
                self.sicPowerPerRb[i_ue] = lqm.sicInterference
            if save.postEqInterLayerInterference:
                self.interLayerInterfererencePowerPerRb[i_ue] = lqm.interLayerInterference

            # feedback (resultado adicional)
            if save.feedback:
                self.feedback.DL[i_ue] = dl(cs.users[i_ue].userFeedback).get_data().to_struct()

            # userScheduling (resultado adicional)
            if save.userScheduling:
                self.userScheduling.DL[i_ue] = dl(cs.users[i_ue].scheduling).to_struct()

        return self
