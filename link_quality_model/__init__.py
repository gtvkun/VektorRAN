"""Equivalente ao pacote +linkQualityModel (Vienna 5G SL Simulator).

Calcula a SINR pós-equalização por camada e RB.

Files:
    LinkQualityModel            - superclasse do modelo de qualidade de enlace
    ZeroForcing                 - LQM com receptor zero forcing
    ReceiveFilter               - superclasse de filtros de recepção
    ZeroForcingFilter           - filtro ZF (pagewise)
    InterNumerologyInterference - fatores de INI pré-calculados
    example_ini                 - exemplo do cálculo de INI (exampleINI.m)
"""
