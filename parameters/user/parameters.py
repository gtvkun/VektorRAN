"""Equivalente a parameters.user.Parameters (Vienna 5G SL Simulator).

Superclasse de todos os parâmetros de cenário de usuários. Adicionar
subclasses destes parâmetros a parameters.Parameters.userParameters cria
usuários com as propriedades indicadas na simulação.
"""
import abc
import warnings

import numpy as np

from parameters.indoor_decision.geometry import Geometry as IndoorGeometry
from parameters.indoor_decision.random import Random as IndoorRandom
from parameters.indoor_decision.static import Static as IndoorStatic
from parameters.setting.channel_model import ChannelModel
from parameters.setting.network_element_technology import NetworkElementTechnology
from parameters.setting.scheduler_type import SchedulerType

from .movement.static import Static as MovementStatic
from .traffic_model.traffic_model import TrafficModel
from ._stubs import LosDecisionGeometry, LosDecisionSuper


class Parameters(abc.ABC):
    """Superclasse dos parâmetros de usuários (tools.HiddenHandle & Heterogeneous)."""

    # (Abstract, SetAccess = protected) função que gera os usuários
    # networkElements.ue.User; definida nas subclasses como atributo de instância
    createUsersFunction = None

    def __init__(self):
        # número de antenas de recepção
        self.nRX = 1

        # número de antenas de transmissão
        self.nTX = 1

        # velocidade em m/s
        self.speed = 0

        # como decidir indoor/outdoor (parameters.indoorDecision)
        # NOTA: no MATLAB o valor padrão é um objeto handle compartilhado por
        # todas as instâncias; aqui cada instância recebe o seu.
        self.indoorDecision = IndoorGeometry()

        # como decidir LOS/NLOS (parameters.losDecision)
        self.losDecision = LosDecisionGeometry()

        # parâmetros de movimento (parameters.user.movement.Parameters)
        self.movement = MovementStatic()

        # potência de transmissão em W
        self.transmitPower = 1

        # figura de ruído do receptor em dB (padrão para UEs: 9 dB)
        self.rxNoiseFiguredB = 9

        # modelo de canal (parameters.setting.ChannelModel)
        self.channelModel = ChannelModel.AWGN

        # numerologia suportada (0 ... 5)
        self.numerology = 0

        # tecnologia (parameters.setting.NetworkElementTechnology)
        self.technology = NetworkElementTechnology.LTE

        # parâmetros do modelo de tráfego
        self.trafficModel = TrafficModel()

        # número de recursos que o usuário recebe com Round Robin
        self.schedulingWeight = 1

        # índices dos usuários criados com este conjunto de parâmetros
        self.indices = None

    @abc.abstractmethod
    def get_estimated_user_count(self, params):
        """Estima a quantidade de usuários que serão gerados.

        input:  parameters.Parameters
        output: número estimado de usuários
        """

    def set_indices(self, firstIndex, lastIndex):
        """Define os índices das realizações de usuários (firstIndex:1:lastIndex, inclusivo).

        Os índices são guardados como recebidos (o chamador deve passá-los 0-based).
        """
        self.indices = np.arange(firstIndex, lastIndex + 1)

    def copy_private(self, old):
        """Copia índices e handle da função de criação de usuários."""
        self.createUsersFunction = old.createUsersFunction
        self.indices = None if old.indices is None else np.array(old.indices, copy=True)

    def check_parameters(self, params):
        """Verifica parâmetros dos usuários.

        input:
            params: parameters.Parameters
        """
        self.trafficModel.check_parameters()
        self.movement.check_parameters(params)

        if not isinstance(self.losDecision, LosDecisionSuper):
            warnings.warn("warn:losDecision - Unknown LOS decision function is set. "
                          "See +parameters.losDecision for available options.")

        if not isinstance(self.indoorDecision, (IndoorGeometry, IndoorRandom, IndoorStatic)):
            warnings.warn("warn:indoorDecision - Unknown indoor decision is set. "
                          "See +parameters.indoorDecision for available options.")

        if self.nRX != 1 and params.schedulerParameters.type == SchedulerType.qosAware:
            warnings.warn("warn:QoSMIMO - The QoS-aware scheduler only supports one receive antenna (nRX = 1).")
