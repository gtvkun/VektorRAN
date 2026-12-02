"""Equivalente a parameters.precoders.LteDL (Vienna 5G SL Simulator)."""
import warnings

import numpy as np

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_lte_dl import PrecoderLTEDL

from .parameters import Parameters


class LteDL(Parameters):
    """Precoder LTE downlink segundo TS36.211 Tabelas 6.3.4.2.3-1 e 6.3.4.2.3-2.

    Suporta até 4 cadeias de transmissão e 4 camadas. Baseado em codebook,
    usa o PMI do feedback LTE.

    initial author: Alexander Bokor

    see also precoders.PrecoderLTEDL, feedback.FeedbackLTE
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """Gera o objeto precoder."""
        return PrecoderLTEDL()

    def check_config(self, transmissionParameters, schedulerParameters, baseStations):
        """Verifica se os parâmetros são válidos para este precoder."""
        # inicializa a saída
        isValid = False

        # este precoder só é compatível com feedback clsm
        if transmissionParameters.feedbackType != FeedbackType.clsm:
            warnings.warn("Only CLSM feedback is compatible with the LTE DL precoder.")
            return isValid

        antennaList = self._antenna_list(baseStations)

        # extrai nTX únicos
        nTX = np.unique([a.nTX for a in antennaList])

        # verifica se nTX é compatível
        if np.all((nTX == 1) | (nTX == 2) | (nTX == 4)):
            isValid = True
        return isValid
