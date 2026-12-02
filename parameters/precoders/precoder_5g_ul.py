"""Equivalente a parameters.precoders.Precoder5GUL (Vienna 5G SL Simulator)."""
import warnings

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_5g_ul import Precoder5GUL as _Precoder5GULObject

from .parameters import Parameters


class Precoder5GUL(Parameters):
    """Precoder 5G uplink segundo 3GPP TS 38.211 (Tabelas 6.3.1.5-1, 6.3.1.5-3 a 6.3.1.5-7).

    Usa o PMI do feedback LTE para escolher uma entrada do codebook.

    initial author: Philip Schwarzinger
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """Gera o objeto precoder (precoders.Precoder5GUL)."""
        return _Precoder5GULObject()

    def check_config(self, transmissionParameters, schedulerParameters, userList):
        """Verifica se os parâmetros são válidos para este precoder.

        input:
            userList: [1 x nUser]networkElements.ue.User
        """
        isValid = True

        # este precoder só é compatível com feedback clsm
        if transmissionParameters.feedbackType != FeedbackType.clsm:
            warnings.warn("Only clsm feedback is compatible with the OLSM DL precoder.")
            isValid = False
            return isValid

        # número de antenas de transmissão suportado (3GPP TS 38.211)
        supportedNAntenna = [1, 2, 4]

        for user in self._as_list(userList):
            if user.nTX not in supportedNAntenna:
                warnings.warn('configuration with given number of transmit antennas not supported in 3GPP TS38.211')
                isValid = False
                return isValid
        return isValid
