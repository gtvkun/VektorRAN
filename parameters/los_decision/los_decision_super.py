"""Equivalente a parameters.losDecision.losDecisionSuper (Vienna 5G SL Simulator)."""
from abc import ABC, abstractmethod

import numpy as np


class losDecisionSuper(ABC):
    """Superclasse: propriedade LOS/NLOS decidida conforme o modelo definido.

    initial author: Agnes Fastenbauer
    """

    @abstractmethod
    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap, distance, userHeight):
        """Retorna o parâmetro LOS de cada enlace.

        input:
            nLinks:      [1x1]integer número de enlaces
            nUser:       [1x1]integer número de usuários
            nAntenna:    [1x1]integer número de antenas
            nSegment:    [1x1]integer número de segmentos
            blockageMap: [nAntennas x nUsers x nWalls x nSegment]logical enlaces bloqueados por paredes
            distance:    [1 x nLinks]double distância 2D entre usuário e antena em metros
            userHeight:  [1 x nLinks]double altura do equipamento do usuário

        output:
            isLos: [nUsers x nAntennas x nSegments]logical estado LOS de cada enlace
        """

    # --- utilitários (não existem no MATLAB; reproduzem reshape/vetores linha) ---
    @staticmethod
    def _as_link_vector(x):
        """Converte [1 x nLinks] (ou similar) em vetor 1D, ordem coluna do MATLAB."""
        return np.asarray(x, dtype=float).ravel(order='F')

    @staticmethod
    def _reshape_links(isLos, nUser, nAntenna, nSegment):
        """reshape(isLos, [nUser, nAntenna, nSegment]) com semântica coluna do MATLAB."""
        return np.reshape(isLos, (nUser, nAntenna, nSegment), order='F')
