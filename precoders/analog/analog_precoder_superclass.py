"""Equivalente a precoders.analog.AnalogPrecoderSuperclass (Vienna 5G SL Simulator).

O precoder analógico mapeia as nTX cadeias de RF (portas de antena) para os
nTXelements elementos de antena (TXRU virtualization nos documentos 3GPP).
É o elo entre o modelo de canal e o precoder em banda base.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from parameters.setting.precoder_analog_type import PrecoderAnalogType


class AnalogPrecoderSuperclass(ABC):
    """Superclasse dos precoders analógicos."""

    @staticmethod
    @abstractmethod
    def calculate_precoder(Antenna):
        """Retorna a matriz de precoding analógico W_a [nTXelements x nTX]."""

    @staticmethod
    @abstractmethod
    def check_config(antenna):
        """Verifica se a configuração da antena é válida para este precoder (protected no Vienna)."""

    @staticmethod
    def generate_analog_precoder(antennaParameters):
        """Cria um precoder analógico do tipo definido nos parâmetros da antena."""
        from .mimo import MIMO
        from .no_analog_precoding import NoAnalogPrecoding

        t = antennaParameters.precoderAnalogType
        if t == PrecoderAnalogType.MIMO:
            return MIMO()
        elif t == PrecoderAnalogType.none:
            return NoAnalogPrecoding()
        raise ValueError('PRECODERS:notDefined - Unknown PrecoderAnalogType, '
                         'see parameters.setting.PrecoderAnalogType for options.')

    @staticmethod
    def check_config_static(baseStationList):
        """Verifica, para todas as antenas de todas as BSs, a compatibilidade com o precoder."""
        for iBS in baseStationList:
            for iAnt in iBS.antennaList:
                iAnt.precoderAnalog.check_config(iAnt)

    @staticmethod
    def calculate_analog_precoder(antennaList):
        """Calcula e define o precoder analógico (W_a) de cada antena."""
        for iAntenna in antennaList:
            iAntenna.W_a = iAntenna.precoderAnalog.calculate_precoder(iAntenna)
