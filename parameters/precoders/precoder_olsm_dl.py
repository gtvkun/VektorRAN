"""Equivalente a parameters.precoders.PrecoderOlsmDl (Vienna 5G SL Simulator)."""
import warnings

import numpy as np

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_olsm_dl import PrecoderOlsmDl as _PrecoderOlsmDlObject

from .parameters import Parameters


class PrecoderOlsmDl(Parameters):
    """Precoder OLSM downlink segundo 3GPP TS 36.211.

    initial author: Philip Schwarzinger
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """Gera o objeto precoder (precoders.PrecoderOlsmDl)."""
        return _PrecoderOlsmDlObject()

    def check_config(self, transmissionParameters, schedulerParameters, baseStationList):
        """Verifica se os parâmetros são válidos para este precoder."""
        # inicializa a saída
        isValid = True

        # precoder OLSM só é compatível com feedback olsm
        if transmissionParameters.feedbackType != FeedbackType.olsm:
            warnings.warn("Only OLSM feedback is compatible with the OLSM DL precoder.")
            isValid = False
            return isValid

        antennaList = self._antenna_list(baseStationList)

        # extrai nTX únicos
        nTx = np.unique([a.nTX for a in antennaList])

        # NOTE: fiel ao MATLAB, só invalida se *todos* os nTX forem não suportados
        if np.all((nTx != 1) & (nTx != 2) & (nTx != 4)):
            warnings.warn('configuration with given number of transmit antennas not supported for OLSM precoding')
            isValid = False
        return isValid
