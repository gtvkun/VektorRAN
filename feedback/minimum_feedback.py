"""Equivalente a feedback.MinimumFeedback (Vienna 5G SL Simulator)."""
import numpy as np

from .feedback import Feedback, _as_list, _desired_mask, _select


class MinimumFeedback(Feedback):
    """Feedback mínimo para precoding aleatório (ex.: PrecoderRandom)."""

    def __init__(self, transmissionParameters, delay):
        super().__init__(transmissionParameters, delay)

    def calculate_feedback(self, iRBFreq, iSlot, sinr):
        """Calcula o feedback a partir do SINR do LQM.

        input:
            iRBFreq, iSlot: não usados
            sinr: [nLayer x nRBFreq x nRBTime]double SINR pós-equalização
        output:
            feedbackObject: FeedbackData
        """
        feedbackObject = self.fifoBuffer[self.fifoIndex]
        self.fifoIndex = (self.fifoIndex + 1) % self.delay

        # determina o rank
        nRX = self.lqm.receiver.nRX
        transmitters = _as_list(self.lqm.transmitter)
        desired = _desired_mask(self.lqm.desired, len(transmitters))
        nTX = sum(t.nTX for t in _select(transmitters, desired))
        maxRank = min(nRX, nTX)

        # SINR comum para todas as camadas: shiftdim(min(sinr,[],1),1)
        SinrValues = np.min(np.asarray(sinr, dtype=float), axis=0)

        newTransmissionRV = 0
        feedbackObject.rankIndicator = maxRank
        feedbackObject.estimatedCQI = self.transmissionParameters.cqiParameters.sinrToCqi(SinrValues, newTransmissionRV)
        feedbackObject.isValid = True
        return feedbackObject
