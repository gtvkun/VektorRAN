"""Equivalente a networkElements.ue.User (Vienna 5G SL Simulator).

Usuário: receptor no downlink e transmissor no uplink.

Convenções do porte:
    - ``positionList``: [3 x nTimes].
    - ``wrapIndicator``: [nAnt x nSegments]integer, **0-based** (0..8, 0 = região
      central; no Vienna era 1..9).
    - ``scheduling`` e ``userFeedback`` são structs -> ``SimpleNamespace`` com campo ``DL``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from parameters.setting.traffic_model_type import TrafficModelType

from ..network_element_with_position import NetworkElementWithPosition
from .._stubs import (get_dl_transmission_parameters, get_feedback_class,
                      get_traffic_model_class, get_user_scheduling_class)


# TrafficModelType -> nome da classe em trafficModels
_TRAFFIC_MODEL_CLASSES = {
    TrafficModelType.ConstantRate: "ConstantRate",
    TrafficModelType.FullBuffer: "FullBuffer",
    TrafficModelType.FTP: "FTP",
    TrafficModelType.HTTP: "HTTP",
    TrafficModelType.Video: "VideoStreaming",
    TrafficModelType.Gaming: "Gaming",
    TrafficModelType.VoIP: "VoIP",
}


class User(NetworkElementWithPosition):
    """Usuário (UE)."""

    # propriedade com SetAccess = protected (copiada em copy_private)
    _protectedProperties = ("trafficModel",)

    def __init__(self):
        super().__init__()
        # [1x1]enum parameters.setting.ChannelModel
        self.channelModel = None
        # [1x1]double velocidade do usuário
        self.speed = None
        # [nAnt x nSegments]integer índice (0-based) da cópia de wraparound de cada antena
        self.wrapIndicator = None
        # struct: scheduling.DL -> scheduler.signaling.UserScheduling
        self.scheduling = SimpleNamespace()
        # [1x1]integer recursos recebidos no Round Robin
        self.schedulingWeight = None
        # struct: userFeedback.DL -> feedback.Feedback
        self.userFeedback = SimpleNamespace()
        # [1x1]integer número de antenas de recepção
        self.nRX = None
        # [1x1]handleObject trafficModels.PacketProcessing (SetAccess = protected)
        self.trafficModel = None

    def copy_private(self, old):
        """Copia as propriedades protegidas (copyPrivate)."""
        self.transmitPower = old.transmitPower
        self.userFeedback = SimpleNamespace(**vars(self.userFeedback))
        self.userFeedback.DL = old.userFeedback.DL.clone()
        self.numerology = old.numerology
        self.trafficModel = old.trafficModel
        self.scheduling = SimpleNamespace(**vars(self.scheduling))
        self.scheduling.DL = old.scheduling.DL.copy()

    # ------------------------------------------------------------------
    def plot(self, timeIndex, color, ax=None):
        """Plota o usuário em 3D no instante timeIndex (0-based)."""
        import matplotlib.pyplot as plt
        if ax is None:
            fig = plt.gcf()
            ax = fig.gca() if fig.axes and getattr(fig.gca(), "name", "") == "3d" else fig.add_subplot(projection="3d")
        p = self.positionList[:, timeIndex]
        return ax.scatter(p[0], p[1], p[2], s=10, c=[color] if not isinstance(color, str) else color)

    def plot_2d(self, timeIndex, color, ax=None):
        """Plota o usuário em 2D no instante timeIndex (0-based)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        p = self.positionList[:, timeIndex]
        return ax.scatter(p[0], p[1], s=10, c=[color] if not isinstance(color, str) else color)

    # ------------------------------------------------------------------
    def set_generic_parameters(self, userParameters, params):
        """Copia os parâmetros de usuário (parameters.user.Parameters) para o objeto.

        input:
            userParameters: parameters.user.Parameters
            params:         parameters.Parameters
        """
        dl = get_dl_transmission_parameters(params)

        self.nRX = userParameters.nRX
        self.nTX = userParameters.nTX
        self.channelModel = userParameters.channelModel
        self.speed = userParameters.speed
        self.transmitPower = userParameters.transmitPower
        self.numerology = userParameters.numerology
        self.technology = userParameters.technology
        self.rxNoiseFiguredB = userParameters.rxNoiseFiguredB
        self.set_thermal_noise_power(dl.resourceGrid.sizeRbFreqHz)

        self.set_model(userParameters.trafficModel)

        self.scheduling.DL = get_user_scheduling_class()()
        self.schedulingWeight = userParameters.schedulingWeight

        self.check_region_of_interest(params.regionOfInterest)

        Feedback = get_feedback_class()
        self.userFeedback.DL = Feedback.generate_feedback(dl, params.time.feedbackDelay)

    def set_model(self, trafficModelParams):
        """Constrói o modelo de tráfego do usuário.

        input:
            trafficModelParams: parameters.user.trafficModel.TrafficModel
        """
        name = _TRAFFIC_MODEL_CLASSES.get(trafficModelParams.type)
        if name is not None:
            self.trafficModel = get_traffic_model_class(name)(trafficModelParams)

    def is_active(self):
        """[1x1]logical indica se o usuário tem dados a transmitir."""
        bufferedPackets, _, _ = self.trafficModel.get_buffer_state()
        bp = np.asarray(bufferedPackets)
        # ``if bufferedPackets`` em MATLAB: não vazio e todos não nulos
        return bool(bp.size > 0 and np.all(bp))
