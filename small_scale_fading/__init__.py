"""Equivalente a smallScaleFading (Vienna 5G SL Simulator).

Desvanecimento de pequena escala: traces PDP (PedA, PedB, VehA, ..., Rayleigh,
AWGN), modelo 3GPP TR 38.901 e interface Quadriga.

Arquivos:
  Container           - abstração sobre os tipos de trace de canal
  PDPchannelFactory   - gera um trace de canal baseado em PDP
  PDPcontainer        - gerencia os traces PDP de todos os enlaces
  QuadrigaContainer   - canal com o modelo Quadriga (depende de biblioteca externa)
  TR38901Container    - canal com o modelo 3GPP TR 38.901
  TraceConfiguration  - parâmetros de um par usuário-antena
  example_pdp         - plota o PDP do PedB
  spatial_consistency - consistência espacial para o TR 38.901

Traces PDP são salvos/lidos em ``dataFiles/channelTraces/`` (relativo à raiz
do VektorRAN, que deve ser o diretório de trabalho).
"""
from .trace_configuration import TraceConfiguration
from .pdp_channel_factory import PDPchannelFactory
from .pdp_container import PDPcontainer
from .quadriga_container import QuadrigaContainer
from .tr38901_container import TR38901Container
from .container import Container
from .example_pdp import example_pdp

__all__ = ['Container', 'PDPchannelFactory', 'PDPcontainer', 'QuadrigaContainer',
           'TR38901Container', 'TraceConfiguration', 'example_pdp']
