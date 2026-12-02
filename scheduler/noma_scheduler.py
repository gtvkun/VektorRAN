"""Equivalente a scheduler.NomaScheduler (Vienna 5G SL Simulator).

Escalonamento de usuários NOMA (MUST). ``schedule_noma`` escalona o usuário
near e o far de cada par NOMA em todos os recursos atribuídos a qualquer um
dos dois. ``scheduling_noma_common`` define a sinalização dependente dos
usuários near e a sinalização NOMA de ambos, escolhendo o fator de divisão de
potência conforme os CQIs e ajustando o CQI do usuário far.

NOMA: Non-Orthogonal Multiple Access; SIC: Successive Interference Cancellation.

Convenção: ``attachedBS.nomaPairs`` [2 x nNOMA] contém índices 0-based em
``attachedBS.attachedUsers`` (linha 0: far, linha 1: near).
"""
from __future__ import annotations

import numpy as np

from ._utils import call_or_attr, find_f, lin_set


class NomaScheduler:
    """Escalonamento NOMA."""

    def __init__(self, params, sinrAverager):
        # parâmetros de transmissão DL
        self.transmissionParameters = params.transmissionParameters.DL
        self.feedbackDelay = params.time.feedbackDelay
        self.mustIdx = params.noma.mustIdx
        self.abortLowCqi = params.noma.abortLowCqi
        self.sinrAverager = sinrAverager
        # fatores de divisão de potência (3GPP TS 36.211 Tab. 6.3.3-1)
        # [MUSTIdx x ModulationType] (linha 0 = MUSTIdx Idx01)
        self.powerShareTable = np.array([
            [8 / 10, 32 / 42, 128 / 170],
            [50 / 58, 144.5 / 167, 40.5 / 51],
            [264.5 / 289, 128 / 138, 288 / 330]])

    def _power_share(self, iColumn1Based):
        # MATLAB: powerShareTable(mustIdx, col) com índices 1-based
        return self.powerShareTable[int(self.mustIdx) - 1, int(iColumn1Based) - 1]

    def schedule_noma(self, attachedBS):
        """Define a alocação de usuários NOMA (near e far em todos os RBs do par)."""
        from .scheduler import Scheduler  # import tardio (evita ciclo)

        nomaPairs = np.asarray(getattr(attachedBS, 'nomaPairs', np.zeros((2, 0))))
        nNomaPair = nomaPairs.shape[1] if nomaPairs.ndim == 2 else 0
        if not nNomaPair:
            return

        for iNomaPair in range(nNomaPair):
            farUser = attachedBS.attachedUsers[int(nomaPairs[0, iNomaPair])]
            nearUser = attachedBS.attachedUsers[int(nomaPairs[1, iNomaPair])]
            farUserID = farUser.id
            nearUserID = nearUser.id

            if call_or_attr(farUser, 'is_active', 'isActive') and call_or_attr(nearUser, 'is_active', 'isActive'):
                ua = attachedBS.antennaList[0].baseStationScheduling.userAllocation
                farAllocation = find_f(ua == farUserID)
                nearAllocation = find_f(ua == nearUserID)
                nomaResources = np.concatenate([nearAllocation, farAllocation])

                if nomaResources.size == 0:
                    continue

                # cancela NOMA se o CQI do far user for baixo demais
                if self.abortLowCqi:
                    farFeedback = farUser.userFeedback.DL.get_data()
                    if farFeedback.isValid:
                        farCQI = Scheduler.get_optimum_cqi(
                            farFeedback.estimatedCQI, nomaResources,
                            self.transmissionParameters, self.sinrAverager,
                            farUser.scheduling.DL.harqCodewordRV)
                        # MATLAB: if vetor < 6 -> verdadeiro só se todos < 6
                        if np.all(np.asarray(farCQI) < 6):
                            continue

                for iAntenna in attachedBS.antennaList:
                    bss = iAntenna.baseStationScheduling
                    # near user como usuário NOMA
                    lin_set(bss.nomaNearUserAllocation, nomaResources, nearUserID)
                    # far user no escalonamento "normal"
                    lin_set(bss.userAllocation, nomaResources, farUserID)

    def scheduling_noma_common(self, attachedBS):
        """Define CQI, nCodewords e power share dos usuários NOMA."""
        from .scheduler import Scheduler  # import tardio (evita ciclo)

        nomaPairs = np.asarray(getattr(attachedBS, 'nomaPairs', np.zeros((2, 0))))
        nNomaPair = nomaPairs.shape[1] if nomaPairs.ndim == 2 else 0
        if not nNomaPair:
            return

        for iNomaPair in range(nNomaPair):
            farUser = attachedBS.attachedUsers[int(nomaPairs[0, iNomaPair])]
            nearUser = attachedBS.attachedUsers[int(nomaPairs[1, iNomaPair])]

            # RBs deste par NOMA (-1 em caso de cancelamento)
            nomaRBs = find_f(attachedBS.antennaList[0].baseStationScheduling.nomaNearUserAllocation == nearUser.id)
            nNomaRB = nomaRBs.shape[0]

            if nNomaRB:
                nLayer = int(farUser.scheduling.DL.nLayer)
                nCodewords = int(farUser.scheduling.DL.nCodeword)
                # padrões
                nearCQI = np.ones(self.transmissionParameters.layerMapping.maxNCodewords, dtype=int)
                alpha = self._power_share(1)

                nearFeedback = nearUser.userFeedback.DL.get_data()
                if nearFeedback.isValid:
                    nearCQI = Scheduler.get_optimum_cqi(
                        nearFeedback.estimatedCQI, nomaRBs, self.transmissionParameters,
                        self.sinrAverager, nearUser.scheduling.DL.harqCodewordRV)

                    # fator de potência por camada conforme a modulação
                    alpha = np.zeros((nLayer, 1))
                    nearModulationType = np.atleast_1d(
                        self.transmissionParameters.cqiParameters.getModulationType(np.asarray(nearCQI, dtype=int)))
                    mapping = self.transmissionParameters.layerMapping.get_mapping(nCodewords, nLayer)
                    for iCodeword in range(nCodewords):
                        # get_mapping devolve camadas 1-based (igual ao Vienna)
                        layers0 = np.asarray(mapping[iCodeword], dtype=int) - 1
                        alpha[layers0, 0] = self._power_share(max(1, int(nearModulationType[iCodeword]) - 1))

                # escalonamento do near user (copiado do far user)
                nearUser.scheduling.DL.iRBFreq = farUser.scheduling.DL.iRBFreq
                nearUser.scheduling.DL.iRBTime = farUser.scheduling.DL.iRBTime
                nearUser.scheduling.DL.assignedRBs = farUser.scheduling.DL.assignedRBs
                nearUser.scheduling.DL.nRBscheduled = farUser.scheduling.DL.nRBscheduled
                nearUser.scheduling.DL.nCodeword = farUser.scheduling.DL.nCodeword
                nearUser.scheduling.DL.nLayer = farUser.scheduling.DL.nLayer
                nearUser.scheduling.DL.precoder = farUser.scheduling.DL.precoder
                nearUser.scheduling.DL.CQI = np.asarray(nearCQI).reshape(-1)
                nearUser.scheduling.DL.nomaPowerShare = 1 - alpha

                # novo CQI e power share no far user
                farUser.scheduling.DL.nomaPowerShare = alpha
                farUser.scheduling.DL.CQI = np.full_like(np.asarray(farUser.scheduling.DL.CQI), 6)
