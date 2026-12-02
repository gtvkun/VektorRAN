"""Equivalente a parameters.precoders.Precoder5G (Vienna 5G SL Simulator)."""
import warnings

from parameters.setting.feedback_type import FeedbackType
from precoders.precoder_5g_dl import Precoder5GDL

from .parameters import Parameters
from ._stubs import NoAnalogPrecoding, AntennaArray, precoder_5g_dl_supported_configs


class Precoder5G(Parameters):
    """Adaptado de TS 38.214 para codebooks 5G single panel (codebookMode=1).

    Compatível com feedback LTE DL até 6 cadeias de transmissão e 4 camadas.
    Usa o PMI do feedback LTE para escolher uma entrada do codebook.

    initial author: Alexander Bokor

    see also precoders.Precoder5GDL, feedback.LTEDLFeedback
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """Gera o objeto precoder (precoders.Precoder5GDL)."""
        return Precoder5GDL()

    def check_config(self, transmissionParameters, schedulerParameters, baseStations):
        """Verifica se os parâmetros são válidos para este precoder."""
        isValid = True

        # este precoder só é compatível com feedback clsm
        if transmissionParameters.feedbackType != FeedbackType.clsm:
            warnings.warn("Only clsm feedback is compatible with the OLSM DL precoder.")
            isValid = False
            return isValid

        baseStations = self._as_list(baseStations)
        antennaList = self._antenna_list(baseStations)

        for bs in baseStations:
            if len(self._as_list(bs.antennaList)) > 1:
                # este precoder não foi projetado para múltiplas configurações de antena
                warnings.warn('The precoder Precoder5GDL might not work as intended with distributed antenna systems '
                              'if this is not intended select a different precoder or Antenna')
                isValid = False

        if not all(isinstance(a.precoderAnalog, NoAnalogPrecoding) for a in antennaList):
            warnings.warn("This digitial precoder is not tested for compatibility with the analog precoder. "
                          "You may want to disable the analog precorder or select a different digital precoder.")
            isValid = False
            return isValid

        if not all(isinstance(a, AntennaArray) for a in antennaList):
            warnings.warn("This precoder is only compatible with antenna arrays.")
            isValid = False
            return isValid

        if not all(a.nPV == 1 and a.nPH == 1 for a in antennaList):
            warnings.warn("This precoder is not compatible with multi panel antenna arrays")
            isValid = False
            return isValid

        # verifica se a configuração é suportada
        supportedConfigs = precoder_5g_dl_supported_configs()
        for antenna in antennaList:
            config = [antenna.nH, antenna.nV]
            supported = False
            for supportedConfig in supportedConfigs:
                if list(supportedConfig) == config:
                    supported = True
                    break

            if not supported:
                warnings.warn("This number of horizontal and vertical antennas is not supported")
                isValid = False
        return isValid
