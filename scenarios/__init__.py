"""Equivalente ao pacote +scenarios (Vienna 5G SL Simulator).

Este pacote define diferentes cenários de exemplo. Cada cenário é uma
função que recebe um ``parameters.parameters.Parameters``, configura-o e o
retorna. Defina seu próprio cenário com um arquivo neste pacote;
``basic_scenario`` pode ser usado como modelo.

see also launcher_files

Arquivos:
    cell_association    - cenário de exemplo para associação de células
    example_timeline    - simulação lite com usuário em movimento (unidades de tempo)
    basic_scenario      - BS por processo de Poisson e usuários móveis
    basic_lite_scenario - cenário simples em modo lite
    open_street_map     - ruas e bloqueios a partir do OpenStreetMap
    het_net             - cenário heterogêneo (macro/pico/femto)
    manhattan_quadriga  - grade Manhattan com canal Quadriga
    manhattan_tr38901   - grade Manhattan com canal TR 38.901
    multiuser           - transmissões multiusuário
    olsm_scenario       - open loop spatial multiplexing (OLSM)
    simulation_time     - influência de parâmetros na duração da simulação

(``example.m`` não foi portado, conforme PORTING.md.)
"""
from .basic_lite_scenario import basic_lite_scenario
from .basic_scenario import basic_scenario
from .cell_association import cell_association
from .example_timeline import example_timeline
from .het_net import het_net
from .manhattan_quadriga import manhattan_quadriga
from .manhattan_tr38901 import manhattan_tr38901
from .multiuser import multiuser
from .olsm_scenario import olsm_scenario
from .open_street_map import open_street_map
from .simulation_time import simulation_time

__all__ = [
    "basic_lite_scenario",
    "basic_scenario",
    "cell_association",
    "example_timeline",
    "het_net",
    "manhattan_quadriga",
    "manhattan_tr38901",
    "multiuser",
    "olsm_scenario",
    "open_street_map",
    "simulation_time",
]
