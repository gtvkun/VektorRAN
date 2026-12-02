"""Equivalente a scheduler.spectrumScheduler.Super (Vienna 5G SL Simulator).

Superclasse dos spectrum schedulers (usados com composite base stations):
define a interface com os sub-escalonadores (um por tecnologia) e com os
modelos de tráfego.
"""
from __future__ import annotations

from abc import abstractmethod

import numpy as np

from ..scheduler import Scheduler


class Super(Scheduler):
    """Superclasse dos tipos de spectrum scheduler."""

    def __init__(self, params, attachedBS, sinrAverager):
        nRBFreq = params.transmissionParameters.DL.resourceGrid.nRBFreq
        nRBTime = params.transmissionParameters.DL.resourceGrid.nRBTime

        super().__init__(params, attachedBS, sinrAverager, 1)

        # escalonador de cada sub-BS (uma tecnologia cada)
        self.subScheduler = []
        # [nRBFreq x nRBTime x nSub] máscara de RBs DL acessíveis por sub-escalonador
        self.rbGridMaskDL = np.zeros((nRBFreq, nRBTime, 0), dtype=bool)
        # [nSub] pesos dos sub-escalonadores
        self.weights = np.zeros(0)

        # parâmetro para dividir usuários entre sub-escalonadores (protected)
        # MATLAB unique(...) -> ordenado e sem repetição
        self.schedulerSplitter = sorted(set(self.attachedBS.get_network_element_splitter(self.attachedBS.antennaList)))

        for subBS in attachedBS.subBaseStationList:
            newSub = Scheduler.generate_scheduler(params, subBS, sinrAverager)
            self.subScheduler.append(newSub)
            self.rbGridMaskDL = np.concatenate(
                [self.rbGridMaskDL, np.ones((nRBFreq, nRBTime, 1), dtype=bool)], axis=2)

        self.set_weights(params.schedulerParameters.spectrumWeigths)

    @abstractmethod
    def update_rb_grid_mask_dl(self):
        """Atualiza a separação do resource grid entre os sub-escalonadores."""

    def update_sub_rb_grids(self):
        """Atualiza rbGridMaskDL e repassa a máscara aos sub-escalonadores."""
        self.update_rb_grid_mask_dl()
        self._forward_masks()

    def _forward_masks(self):
        for iSub, sub in enumerate(self.subScheduler):
            for iAntenna in sub.attachedBS.antennaList:
                iAntenna.baseStationScheduling.rbGridMask = self.rbGridMaskDL[:, :, iSub].copy()

    def schedule_dl(self, iSlot, channelContainer, macroscopicChannel, antennaList, userThroughput):
        """Gerencia o escalonamento DL de todos os sub-escalonadores."""
        self.update_sub_rb_grids()
        for sub in self.subScheduler:
            sub.schedule_dl(iSlot, channelContainer, macroscopicChannel, antennaList, userThroughput)

    def update_attached_users(self, newUserList):
        """Atualiza attachedUsers em todos os sub-escalonadores."""
        newUserList = list(newUserList) if newUserList is not None else []
        if len(newUserList) > 0:
            userSplitters = list(self.attachedBS.get_network_element_splitter(newUserList))
            for iSub, sub in enumerate(self.subScheduler):
                sub.update_attached_users(
                    [u for u, s in zip(newUserList, userSplitters) if s == self.schedulerSplitter[iSub]])
        else:
            for sub in self.subScheduler:
                sub.update_attached_users([])

        # usuários associados ao super escalonador
        self.attachedUsers = [u for sub in self.subScheduler for u in sub.attachedUsers]

    def plot_sub_rb_grid_masks(self):
        """Mostra o estado das máscaras dos sub-escalonadores."""
        import matplotlib.pyplot as plt

        nSubPlots = len(self.subScheduler)
        for iSubPlot in range(nSubPlots):
            plt.subplot(2, nSubPlots, iSubPlot + 1)
            # NOTA: o Vienna usa 'attachedBs' (erro de digitação que falharia no MATLAB)
            plt.imshow(self.subScheduler[iSubPlot].attachedBS.antennaList[0].baseStationScheduling.rbGridMask,
                       cmap='gray')
            name = getattr(self.schedulerSplitter[0], 'name', str(self.schedulerSplitter[0]))
            plt.title(name.replace('_', 'DL'))

    def print(self):
        """Imprime informação de depuração sobre a estrutura do escalonador."""
        print('Spectrum Scheduler : ')
        for iSub, sub in enumerate(self.subScheduler):
            print(f'-----Sub Scheduler {iSub + 1} : ')
            sub.print()

    # --------------------------------------------------------------- protected
    def get_n_users_per_sub_dl(self):
        """Número de usuários DL associados a cada sub-BS [nSub]."""
        return np.array([len(sub.attachedUsers) for sub in self.subScheduler], dtype=float)

    def set_weights(self, weightMap):
        """Extrai os pesos do mapa de configuração (dict splitter -> peso)."""
        nSub = len(self.subScheduler)
        newWeights = np.ones(nSub)
        weightMap = weightMap or {}
        for iSplitter in range(nSub):
            splitter = self.schedulerSplitter[iSplitter]
            matches = [v for k, v in weightMap.items()
                       if k == splitter or str(k) == getattr(splitter, 'name', None)]
            if len(matches) == 1:
                newWeights[iSplitter] = matches[0]
        # normaliza
        self.weights = newWeights / np.sum(newWeights)
