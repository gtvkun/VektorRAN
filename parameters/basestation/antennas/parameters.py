"""Equivalente a parameters.basestation.antennas.Parameters (Vienna 5G SL Simulator).

Superclasse para criação de objetos de antena. As antenas ligadas a uma
estação base são criadas junto com a estação base e suas configurações vêm
desta classe.
"""
import abc
import warnings

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.network_element_technology import NetworkElementTechnology
from parameters.setting.precoder_analog_type import PrecoderAnalogType
from parameters.setting.scheduler_type import SchedulerType


class Parameters(abc.ABC):
    """Superclasse dos parâmetros de antena (tools.HiddenHandle & Heterogeneous)."""

    def __init__(self):
        # número de cadeias RF de transmissão
        # [1x1]integer
        self.nTX = 1

        # número de antenas de recepção
        # [1x1]integer
        self.nRX = 1

        # tipo da estação base
        # [1x1]enum parameters.setting.BaseStationType
        self.baseStationType = BaseStationType.macro

        # tipo de precoder analógico
        # [1x1]enum parameters.setting.PrecoderAnalogType
        self.precoderAnalogType = PrecoderAnalogType.none

        # altura da antena em metros
        # NOTA: para parameters.basestation.MacroOnBuildings é a altura
        # acima do telhado do prédio
        self.height = 30

        # potência de transmissão em W
        # definida conforme o tipo de BS se não for configurada (nan)
        self.transmitPower = float("nan")

        # indica se a antena transmite mesmo sem usuários agendados
        self.alwaysOn = True

        # figura de ruído do receptor em dB
        self.rxNoiseFiguredB = 5

        # numerologia usada nesta antena (0 ... 5)
        self.numerology = 0

        # tecnologia deste elemento de rede
        # [1x1]enum parameters.setting.NetworkElementTechnology
        self.technology = NetworkElementTechnology.LTE

        # ângulo de azimute de ganho máximo em graus
        self.azimuth = 0

        # ângulo de elevação de ganho máximo em graus
        #   0 -> céu (+z), 90 -> paralelo ao chão, 180 -> chão (-z)
        self.elevation = 90

    @staticmethod
    @abc.abstractmethod
    def create_antenna(antennaParameters, positionList, BS, params):
        """Cria elementos de rede de antena a partir de antennaParameters e
        os anexa à estação base BS.

        input:
            antennaParameters: parameters.basestation.antennas.Parameters
            positionList:      [3 x nSlot] posição da antena em cada slot
            BS:                networkElements.bs.BaseStation
            params:            parameters.Parameters
        """

    def check_parameters(self, params):
        """Verifica parâmetros gerais da antena.

        input:
            params: parameters.Parameters
        """
        # verifica altura da estação base
        if self.height < 0:
            warnings.warn("antennaHeight:low - The base station height is set to a value below 0.")

        if self.nTX != 1 and params.schedulerParameters.type == SchedulerType.qosAware:
            warnings.warn("warn:QoSMIMO - The QoS-aware scheduler only supports one transmit antenna (nTX = 1).")

        if self.nTX <= 0:
            warnings.warn("warn:nTX - The number of RF chains at each antenna has to be a positive interger.")
