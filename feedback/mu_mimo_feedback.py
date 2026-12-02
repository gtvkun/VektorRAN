"""Equivalente a feedback.MuMIMOFeedback (Vienna 5G SL Simulator)."""
import numpy as np

from .feedback import Feedback, _as_list, _desired_mask, _select


class MuMIMOFeedback(Feedback):
    """Feedback usado para precoding e escalonamento Multi-User MIMO."""

    def __init__(self, transmissionParameters, delay):
        super().__init__(transmissionParameters, delay)

    def calculate_feedback(self, iRBFreq, iSlot, sinr):
        """
        input:
            sinr: [nLayer x nRBFreq x nRBTime]double SINR pós-equalização usado para o CQI
        output:
            feedbackData: FeedbackData
        """
        feedbackData = self.fifoBuffer[self.fifoIndex]
        self.fifoIndex = (self.fifoIndex + 1) % self.delay

        nRX = self.lqm.receiver.nRX
        transmitters = _as_list(self.lqm.transmitter)
        desired = _desired_mask(self.lqm.desired, len(transmitters))
        nTX = sum(t.nTX for t in _select(transmitters, desired))

        sinrPerRb = np.min(np.asarray(sinr, dtype=float), axis=0)

        # NOTE: MU-MIMO não está implementado para mais de uma camada por usuário
        feedbackData.rankIndicator = min(nRX, nTX)
        feedbackData.estimatedCQI = self.transmissionParameters.cqiParameters.sinrToCqi(sinrPerRb, 0)
        feedbackData.isValid = True
        return feedbackData
