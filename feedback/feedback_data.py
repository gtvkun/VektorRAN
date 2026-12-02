"""Equivalente a feedback.FeedbackData (Vienna 5G SL Simulator)."""
from tools.hidden_handle import HiddenHandle


class FeedbackData(HiddenHandle):
    """Contêiner genérico para os dados de feedback.

    Propriedades:
        rankIndicator: [1x1]int rank de transmissão (RI)
        estimatedCQI:  [nRBFreq x nRBTime x nCodewords]int CQI estimado {1...15}
        PMI:           [nRBFreq x nRBTime]int Precoding Matrix Indicator
        isValid:       [1x1]bool indica se o feedback é válido
        ack:           [nCodeword]bool flags ACK/NACK
    """

    def __init__(self):
        self.rankIndicator = None
        self.estimatedCQI = None
        self.PMI = None
        self.isValid = False
        self.ack = None

    def to_struct(self):
        """Escreve as propriedades em um dict (struct)."""
        return {
            'rankIndicator': self.rankIndicator,
            'estimatedCQI': self.estimatedCQI,
            'PMI': self.PMI,
            'isValid': self.isValid,
            'ack': self.ack,
        }
