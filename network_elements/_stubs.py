"""Stubs/implementações mínimas de dependências ainda não portadas usadas por network_elements.

Cada item indica qual classe/função do Vienna deve substituí-lo. Quando o
pacote real existir, os helpers ``_try_import`` abaixo já tentam usá-lo
primeiro (só caem no stub se o import falhar).

Também é reutilizado por ``link_quality_model`` e ``link_performance_model``
(pacotes do mesmo porte) para as funções de ``tools``.
"""
from __future__ import annotations

import copy as _copy
import enum
import importlib
from types import SimpleNamespace

import numpy as np


def _try_import(module: str, name: str):
    """Tenta importar ``module.name``; retorna None se não existir (ainda)."""
    try:
        mod = importlib.import_module(module)
        return getattr(mod, name)
    except (ImportError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# tools.*
# ---------------------------------------------------------------------------

def _copy_value(value):
    """Copia um valor de propriedade seguindo a semântica de tools.HiddenHandle.copy."""
    if value is None or isinstance(value, (enum.Enum, str, bytes, int, float, complex, bool)):
        return value
    if isinstance(value, np.ndarray):
        # arrays MATLAB têm semântica de valor
        return value.copy()
    if isinstance(value, list):
        return [_copy_value(v) if _is_copyable_object(v) else v for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_value(v) if _is_copyable_object(v) else v for v in value)
    if isinstance(value, dict):
        # struct: cópia rasa (handles internos continuam compartilhados)
        return dict(value)
    if isinstance(value, SimpleNamespace):
        return SimpleNamespace(**vars(value))
    if _is_copyable_object(value):
        return value.copy()
    return value


def _is_copyable_object(value) -> bool:
    return (not isinstance(value, (np.ndarray, list, tuple, dict, SimpleNamespace, enum.Enum, str, bytes))
            and callable(getattr(value, "copy", None)))


class HiddenHandle:
    """STUB: portar tools.HiddenHandle.

    Implementa apenas ``copy()`` com a mesma semântica do Vienna: cria um
    novo objeto da mesma classe e copia todas as propriedades; objetos com
    método ``copy`` são copiados recursivamente, enums por referência. Se a
    classe declarar propriedades com SetAccess=protected (em
    ``_protectedProperties``), essas são puladas e ``copy_private(old)`` é
    chamado (equivalente a ``copyPrivate``).
    """

    _protectedProperties: tuple = ()

    def copy(self):
        cls = type(self)
        new = cls.__new__(cls)
        protected = set(self._protectedProperties)
        for name, value in vars(self).items():
            if name in protected:
                continue
            new.__dict__[name] = _copy_value(value)
        if protected:
            new.copy_private(self)
        return new


def todB(x):
    """STUB: portar tools.todB  (10*log10(x), -inf para 0 sem warnings)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(x)


def dBto(dB):
    """STUB: portar tools.dBto  (10^(dB/10))."""
    return 10 ** (np.asarray(dB, dtype=float) / 10)


def wrapAngleTo180(angle_degree):
    """STUB: portar tools.wrapAngleTo180."""
    return np.mod(np.asarray(angle_degree, dtype=float) + 180, 360) - 180


def getAngle3D(baseStationPosition, userPosition, azimuth, elevation):
    """STUB: portar tools.getAngle3D.

    Retorna (phi, theta) em graus, -180..180, relativos ao azimute e à
    elevação (definição 3GPP TR 38.901 7.1.1). Posições: [3 x nElements].
    """
    bs = np.asarray(baseStationPosition, dtype=float).reshape(3, -1)
    ue = np.asarray(userPosition, dtype=float).reshape(3, -1)
    c = ue[0:3, :] - bs[0:3, :]
    # cart2sph
    ue_phi = np.arctan2(c[1], c[0])
    ue_theta = np.arctan2(c[2], np.hypot(c[0], c[1]))
    phi_degree = np.rad2deg(ue_phi)
    theta_degree = 90 - np.rad2deg(ue_theta)
    phi = wrapAngleTo180(phi_degree - azimuth)
    theta = wrapAngleTo180(theta_degree - elevation)
    return phi, theta


# ---------------------------------------------------------------------------
# precoders.analog.AnalogPrecoderSuperclass
# ---------------------------------------------------------------------------

class _AnalogPrecoderSuperclassStub:
    """STUB: portar precoders.analog.AnalogPrecoderSuperclass."""

    @staticmethod
    def generate_analog_precoder(antennaParameters):
        return SimpleNamespace(precoderAnalogType=getattr(antennaParameters, "precoderAnalogType", None),
                               _stub="precoders.analog.AnalogPrecoderSuperclass")


AnalogPrecoderSuperclass = (_try_import("precoders.analog.analog_precoder_superclass", "AnalogPrecoderSuperclass")
                            or _AnalogPrecoderSuperclassStub)


# ---------------------------------------------------------------------------
# scheduler.signaling.UserScheduling
# ---------------------------------------------------------------------------

class _UserSchedulingStub(HiddenHandle):
    """STUB: portar scheduler.signaling.UserScheduling (apenas os campos)."""

    def __init__(self):
        self.assignedRBs = np.zeros(0, dtype=int)
        self.assignedRBsBuffer = []
        self.iRBFreq = np.zeros(0, dtype=int)
        self.iRBTime = np.zeros(0, dtype=int)
        self.nRBscheduled = 0
        self.nCodeword = 0
        self.nLayer = 0
        self.precoder = SimpleNamespace(W=0)
        self.CQI = np.zeros(0, dtype=int)
        self.CQIBuffer = []
        self.nomaPowerShare = np.ones(1)
        self.harqCodewordRV = np.zeros(0, dtype=int)


def get_user_scheduling_class():
    return _try_import("scheduler.signaling.user_scheduling", "UserScheduling") or _UserSchedulingStub


# ---------------------------------------------------------------------------
# feedback.Feedback
# ---------------------------------------------------------------------------

class _FeedbackStub:
    """STUB: portar feedback.Feedback (objeto retornado por generateFeedback)."""

    def __init__(self, transmissionParameters=None, feedbackDelay=None):
        self.transmissionParameters = transmissionParameters
        self.delay = feedbackDelay
        self.sinrAverager = None
        self.lastAck = None

    @staticmethod
    def generate_feedback(transmissionParameters, feedbackDelay):
        return _FeedbackStub(transmissionParameters, feedbackDelay)

    def clone(self):
        return _copy.copy(self)

    def acknowledge(self, ack):
        self.lastAck = ack


def get_feedback_class():
    return _try_import("feedback.feedback", "Feedback") or _FeedbackStub


# ---------------------------------------------------------------------------
# trafficModels.*
# ---------------------------------------------------------------------------

class _TrafficModelStub:
    """STUB: portar trafficModels.<Modelo> (ConstantRate, FullBuffer, FTP, HTTP, VideoStreaming, Gaming, VoIP)."""

    modelName = "TrafficModel"

    def __init__(self, trafficModelParams=None):
        self.trafficModelParams = trafficModelParams

    def get_buffer_state(self):
        raise NotImplementedError(f"STUB: portar trafficModels.{self.modelName}.getBufferState")

    def update_after_transmit(self, throughput, iSlot):
        raise NotImplementedError(f"STUB: portar trafficModels.{self.modelName}.updateAfterTransmit")


# nome Vienna -> candidatos de módulo Python
_TRAFFIC_MODULES = {
    "ConstantRate": ("constant_rate",),
    "FullBuffer": ("full_buffer",),
    "FTP": ("ftp",),
    "HTTP": ("http",),
    "VideoStreaming": ("video_streaming",),
    "Gaming": ("gaming",),
    "VoIP": ("vo_ip", "voip"),
}


def get_traffic_model_class(name: str):
    """Retorna traffic_models.<mod>.<name> se já portado, senão um stub."""
    for mod in _TRAFFIC_MODULES.get(name, ()):
        cls = _try_import(f"traffic_models.{mod}", name)
        if cls is not None:
            return cls
    return type(name + "Stub", (_TrafficModelStub,), {"modelName": name})


def get_dl_transmission_parameters(params):
    """params.transmissionParameters.DL — aceita dict {'DL': ...} (porte atual) ou atributo."""
    tp = params.transmissionParameters
    if isinstance(tp, dict):
        return tp["DL"]
    return tp.DL
