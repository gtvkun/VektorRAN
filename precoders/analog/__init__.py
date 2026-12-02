"""Equivalente ao pacote precoders.analog (Vienna 5G SL Simulator).

Precoder analógico de banda larga: mapeia as nTX cadeias de RF para os
nTXelements elementos de antena. Para MIMO, o beamforming é feito aqui.

Arquivos:
    AnalogPrecoderSuperclass - mapeia antenas de transmissão para portas de antena
    NoAnalogPrecoding        - sem precoder analógico (identidade)
    MIMO                     - precoder analógico para full-dimension MIMO
"""
from .analog_precoder_superclass import AnalogPrecoderSuperclass
from .mimo import MIMO
from .no_analog_precoding import NoAnalogPrecoding

__all__ = ['AnalogPrecoderSuperclass', 'MIMO', 'NoAnalogPrecoding']
