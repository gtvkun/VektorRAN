"""Equivalente a parameters.precoders.Kronecker (Vienna 5G SL Simulator)."""
import warnings

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_kronecker import PrecoderKronecker

from .parameters import Parameters
from ._stubs import NoAnalogPrecoding, AntennaArray


class Kronecker(Parameters):
    """Precoder baseado em produto de Kronecker.

    O número de precoders e camadas pode ser ajustado. Usa o PMI do feedback
    LTE para escolher uma entrada do codebook.

    initial author: Alexander Bokor

    see also precoders.PrecoderKronecker, feedback.LTEDLFeedback
    """

    def __init__(self):
        # beta ajusta o downtilt vertical; reduz a área coberta pelos feixes
        self.beta = 1
        # número máximo de camadas geradas
        self.maxLayer = 8
        # fatores de oversampling: maiores -> mais precoders e mais resolução
        # oversampling horizontal
        self.horizontalOversampling = 4
        # oversampling vertical
        self.verticalOversampling = 4

    def generate_precoder(self, transmissionParameters, baseStations):
        """Gera o objeto precoder para os parâmetros dados."""
        return PrecoderKronecker(self.beta, self.maxLayer, self.horizontalOversampling,
                                 self.verticalOversampling, baseStations)

    def check_config(self, transmissionParameters, schedulerParameters, baseStations):
        """Verifica se os parâmetros são válidos para este precoder."""
        # inicializa a saída
        isValid = False

        # este precoder só é compatível com feedback clsm
        if transmissionParameters.feedbackType != FeedbackType.clsm:
            warnings.warn("Only clsm feedback is compatible with the OLSM DL precoder.")
            return isValid

        antennaList = self._antenna_list(baseStations)

        if not all(isinstance(a.precoderAnalog, NoAnalogPrecoding) for a in antennaList):
            warnings.warn("This digitial precoder is not tested for compatibility with the analog precoder. "
                          "You may want to disable the analog precorder or select a different digital precoder.")
            return isValid

        if not all(isinstance(a, AntennaArray) for a in antennaList):
            warnings.warn("This precoder is only compatible with antenna arrays.")
            return isValid

        if not all(a.nPV == 1 and a.nPH == 1 for a in antennaList):
            warnings.warn("This precoder is only compatible with single panel antenna arrays")
            return isValid

        isValid = True
        return isValid
