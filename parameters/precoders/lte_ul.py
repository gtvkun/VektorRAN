"""Equivalente a parameters.precoders.LteUL (Vienna 5G SL Simulator)."""
import warnings

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_lte_ul import PrecoderLTEUL

from .parameters import Parameters


class LteUL(Parameters):
    """Precoder LTE uplink, TS 36.211 (V17.2.0) tabelas 5.3.3A.2-1 a 5.3.3A.2-5.

    initial author: Alexander Bokor

    see also precoders.PrecoderLTEUL
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """Gera o objeto precoder."""
        return PrecoderLTEUL()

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

        # número de antenas de transmissão suportado (3GPP TS 36.211)
        supportedNAntenna = [1, 2, 4]

        for user in self._as_list(userList):
            if user.nTX not in supportedNAntenna:
                warnings.warn('configuration with given number of receive antennas not supported in 3GPP TS36.211')
                isValid = False
                return isValid
        return isValid
