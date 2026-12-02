"""Equivalente a parameters.user.trafficModel.TrafficModel (Vienna 5G SL Simulator).

Contém todos os parâmetros do modelo de tráfego.
Ver também parameters.setting.TrafficModelType, parameters.user.Parameters,
networkElements.ue.User.
"""
import math
import warnings

import numpy as np

from parameters.setting.traffic_model_type import TrafficModelType


def _not_integer(x):
    """floor(x) ~= x do MATLAB (Inf é considerado inteiro)."""
    return np.floor(x) != x


class TrafficModel:
    """Parâmetros do modelo de tráfego."""

    def __init__(self):
        # tipo do modelo de tráfego deste usuário
        # [1x1]enum parameters.setting.TrafficModelType
        self.type = TrafficModelType.FullBuffer

        # tamanho do pacote em bits (modelo Constant Rate)
        # padrão = bits de um RB LTE com CQI 6
        self.size = 94

        # número de slots necessários para gerar um novo pacote (Constant Rate)
        self.numSlots = 2

        # slot do primeiro pacote (constant rate e full buffer)
        # se 0, a transmissão inicial ocorre num slot aleatório entre 1 e numSlots
        self.initialTime = 0

        # restrição de atraso para o escalonador QoS aware
        # inteiro positivo -> tráfego tempo real; Inf -> não tempo real
        self.delayConstraint = math.inf

    def check_parameters(self):
        """Verifica a compatibilidade dos parâmetros do modelo de tráfego."""
        if _not_integer(self.size) or self.size <= 0:
            warnings.warn("CONSTANTRATE:PacketSizeCompatibility - Packet size must be positive integer.")

        if _not_integer(self.numSlots) or self.numSlots <= 0:
            warnings.warn("CONSTANTRATE:NumOfSlotsCompatibility - Number of slots that are necessary for packet "
                          "generation must be positive integer.")

        if _not_integer(self.initialTime) or self.initialTime < 0:
            warnings.warn("CONSTANTRATE:InitialTimeCompatibility - Initial packet generation time must be positive "
                          "integer or zero.")

        if _not_integer(self.delayConstraint) or self.delayConstraint <= 0:
            warnings.warn("CONSTANTRATE:ConstraintCompatibility - Delay constraint must be positive integer.")

        if self.type == TrafficModelType.Video and self.delayConstraint == math.inf:
            warnings.warn("VIDEO:TypeCompatibility - Video model implementation is not intended for non real time traffic.")

        if self.type == TrafficModelType.FullBuffer and self.delayConstraint < math.inf:
            warnings.warn("FULLBUFFER:TypeCompatibility - Full buffer traffic model should not have a delay constraint.")

        if self.type == TrafficModelType.VoIP and self.delayConstraint == math.inf:
            warnings.warn("VoIP:TypeCompatibility - VoIP model implementation is not intended for non real time traffic.")

        if self.type == TrafficModelType.HTTP and self.delayConstraint < math.inf:
            warnings.warn("HTTP:TypeCompatibility - HTTP model implementation is not intended for real time traffic.")

        if self.type == TrafficModelType.Gaming and self.delayConstraint == math.inf:
            warnings.warn("Gaming:TypeCompatibility - Gaming model implementation is not intended for non real time traffic.")

        if self.type == TrafficModelType.FTP and self.delayConstraint < math.inf:
            warnings.warn("FTP:TypeCompatibility - FTP model implementation is not intended for real time traffic.")
