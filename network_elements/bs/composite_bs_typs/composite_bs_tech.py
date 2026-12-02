"""Equivalente a networkElements.bs.compositeBsTyps.CompositeBsTech (Vienna 5G SL Simulator).

BS especial que permite o uso de spectrum schedulers ligando várias
tecnologias numa BS (split por "tecnologia:numerologia").
"""
from __future__ import annotations

import enum

from ..composite_basestation import CompositeBasestation


class CompositeBsTech(CompositeBasestation):
    """BS composta dividida por tecnologia e numerologia."""

    def __init__(self, originalBaseStation=None):
        super().__init__(originalBaseStation)

    def get_network_element_splitter(self, networkelement):
        """Retorna strings ``'<TECNOLOGIA>:<numerologia>'`` para cada elemento.

        Equivalente a ``strcat(string([ne.technology])', ':', int2str([ne.numerology]'))``.
        NOTE: int2str em MATLAB alinha números de larguras diferentes com
        espaços à esquerda; aqui não há esse preenchimento.
        """
        if networkelement is None or len(networkelement) == 0:
            return []
        out = []
        for ne in networkelement:
            tech = ne.technology.name if isinstance(ne.technology, enum.Enum) else str(ne.technology)
            out.append(f"{tech}:{int(round(ne.numerology))}")
        return out
