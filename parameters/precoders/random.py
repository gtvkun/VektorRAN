"""Equivalente a parameters.precoders.Random (Vienna 5G SL Simulator)."""
import warnings

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_random import PrecoderRandom

from .parameters import Parameters


class Random(Parameters):
    """Precoders aleatórios.

    Cria uma matriz de precoding aleatória, sem usar valores de feedback. É o
    único precoder compatível com o feedback mínimo.

    initial author: Alexander Bokor

    see also precoders.PrecoderRandom, feedback.MinimumFeedback
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """Gera o objeto precoder."""
        return PrecoderRandom()

    def check_config(self, transmissionParameters, schedulerParameters=None, baseStations=None):
        """Verifica se os parâmetros são válidos para este precoder."""
        # este precoder só é compatível com feedback mínimo
        if transmissionParameters.feedbackType != FeedbackType.minimum:
            warnings.warn("Only minimum feedback is compatible with the random precoder.")
            return False
        return True
