"""Equivalente a feedback.Feedback (Vienna 5G SL Simulator).

Superclasse de todos os tipos de feedback. Os valores calculados são guardados
em objetos ``FeedbackData`` num buffer FIFO para modelar o atraso de reporte.

NOTE: ``fifoIndex`` é 0-based (o Vienna usa 1..delay).
"""
from abc import abstractmethod

import numpy as np

from tools.hidden_handle import HiddenHandle
from parameters.setting.feedback_type import FeedbackType
from .feedback_data import FeedbackData


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray):
        return list(x.reshape(-1))
    return [x]


def _desired_mask(desired, n):
    """Converte ``lqm.desired`` (máscara lógica ou índices 0-based) em máscara bool de tamanho n."""
    d = np.asarray(desired)
    if d.dtype == bool:
        mask = np.zeros(n, dtype=bool)
        flat = d.reshape(-1)
        mask[:len(flat)] = flat[:n]
        return mask
    mask = np.zeros(n, dtype=bool)
    mask[d.reshape(-1).astype(int)] = True
    return mask


def _select(lst, mask):
    """lst(mask) do MATLAB para listas de objetos."""
    return [item for item, m in zip(lst, mask) if m]


class Feedback(HiddenHandle):
    """Superclasse abstrata de feedback.

    Propriedades:
        fifoBuffer:             list[FeedbackData] buffer FIFO (comprimento = delay)
        fifoIndex:              int índice (0-based) do buffer
        transmissionParameters: parameters.transmission_parameters.TransmissionParameters
        sinrAverager:           tools.MiesmAverager
        receiver:               networkElements (receptor)
        transmitter:            networkElements (transmissor; lista de antenas)
        precoder:               precoders.Precoder
        lqm:                    linkQualityModel.LinkQualityModel
        delay:                  int atraso de feedback em slots (somente leitura)
    """

    def __init__(self, transmissionParameters, delay):
        """
        input:
            transmissionParameters: parameters.transmission_parameters.TransmissionParameters
            delay:                  [1x1]int atraso de feedback em slots
        """
        self.sinrAverager = None
        self.receiver = None
        self.transmitter = None
        self.precoder = None
        self.lqm = None

        self.transmissionParameters = transmissionParameters
        self._delay = int(delay)
        # NOTE: no MATLAB, ``fifoBuffer(delay) = FeedbackData`` pode fazer os elementos
        # 1..delay-1 compartilharem o mesmo handle default; aqui cada slot é um objeto próprio.
        self.fifoBuffer = [FeedbackData() for _ in range(self._delay)]
        self.fifoIndex = 0
        self.reset()

    @property
    def delay(self):
        """Atraso de feedback em slots (= comprimento do buffer FIFO)."""
        return self._delay

    def copy_private(self, old):
        """Copia propriedades com SetAccess privado (usado por HiddenHandle.copy)."""
        self._delay = old._delay

    @abstractmethod
    def calculate_feedback(self, iRBFreq, iSlot, sinr):
        """Calcula o feedback e guarda no buffer FIFO.

        input:
            iRBFreq: [nRBFreq]int índices (0-based) dos recursos em frequência
            iSlot:   [1x1]int índice do slot
            sinr:    SINR pós-equalização
        output:
            feedbackData: FeedbackData referência ao dado recém-calculado (no buffer)
        """

    def clone(self):
        """Clona o objeto de feedback (novo objeto do mesmo tipo, mesmo buffer)."""
        obj = Feedback.generate_feedback(self.transmissionParameters, self.delay)
        # como no Vienna: o novo objeto referencia os mesmos FeedbackData
        obj.fifoBuffer = list(self.fifoBuffer)
        return obj

    def calculate_simplified_feedback(self, sinr):
        """Feedback simplificado: CQI estimado a partir do SINR e PMI = 0.

        input:
            sinr: [nLayer x nRBFreq x nRBTime]double SINR pós-equalização
        output:
            feedbackData: FeedbackData
        """
        sinr = np.asarray(sinr, dtype=float)
        feedbackData = self.fifoBuffer[self.fifoIndex]
        self.fifoIndex = (self.fifoIndex + 1) % self.delay

        feedbackData.rankIndicator = 1
        feedbackData.estimatedCQI = self.transmissionParameters.cqiParameters.sinrToCqi(
            np.squeeze(np.max(sinr, axis=0)), 0)
        shape = sinr.shape
        nRBFreq = shape[1] if len(shape) > 1 else 1
        nRBTime = shape[2] if len(shape) > 2 else 1
        feedbackData.PMI = np.zeros((nRBFreq, nRBTime))
        feedbackData.isValid = True
        return feedbackData

    def acknowledge(self, ack):
        """Confirma (ACK) o feedback mais recente.

        input:
            ack: [nCodeword]bool flags de ACK dos codewords
        """
        self.fifoBuffer[(self.fifoIndex - 1) % self.delay].ack = ack

    def get_data(self):
        """Retorna o valor de feedback atrasado (FeedbackData)."""
        return self.fifoBuffer[self.fifoIndex]

    def reset(self):
        """Reinicia o buffer com dados de feedback padrão (mas inválidos)."""
        tp = self.transmissionParameters
        for data in self.fifoBuffer:
            data.rankIndicator = 1
            data.isValid = False
            data.ack = np.zeros(tp.layerMapping.maxNCodewords, dtype=bool)
            data.estimatedCQI = np.ones((tp.resourceGrid.nRBFreq, tp.resourceGrid.nRBTime,
                                         tp.layerMapping.maxNCodewords))
            data.PMI = np.zeros((tp.resourceGrid.nRBFreq, tp.resourceGrid.nRBTime))
        self.fifoIndex = 0

    @staticmethod
    def generate_feedback(transmissionParameters, delay):
        """Cria um objeto de feedback conforme ``transmissionParameters.feedbackType``."""
        from .clsm_feedback import ClsmFeedback
        from .olsm_feedback import OlsmFeedback
        from .mu_mimo_feedback import MuMIMOFeedback
        from .minimum_feedback import MinimumFeedback

        ft = transmissionParameters.feedbackType
        if ft == FeedbackType.clsm:
            return ClsmFeedback(transmissionParameters, delay)
        if ft == FeedbackType.olsm:
            return OlsmFeedback(transmissionParameters, delay)
        if ft == FeedbackType.muMIMO:
            return MuMIMOFeedback(transmissionParameters, delay)
        if ft == FeedbackType.minimum:
            return MinimumFeedback(transmissionParameters, delay)
        raise ValueError('FEEDBACK:unknown - Unknown Feedback Type: %s. '
                         'See parameters.setting.FeedbackType for valid options.' % (ft,))
