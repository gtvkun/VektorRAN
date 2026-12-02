"""Equivalente a scheduler.signaling.BaseStationScheduling (Vienna 5G SL Simulator).

Contém a informação de escalonamento de uma estação base (por antena), para
cada resource block.

Convenções do porte:
    - ``userAllocation``: [nRBFreq x nRBTime x nAllowedMultiUsers] int, ID
      (0-based) do usuário escalonado; ``-1`` = nenhum usuário.
    - ``precoder``: array numpy de objetos [nRBFreq x nRBTime], cada
      elemento é um dict ``{'W': ndarray [nTX x nLayers]}`` (struct do MATLAB).
    - Índices lineares em RBs: 0-based, ordem Fortran (ver scheduler._utils).
"""
from __future__ import annotations

import copy as _copy

import numpy as np

from .._utils import obj_full


class BaseStationScheduling:
    """Informação de escalonamento de uma estação base (por antena)."""

    def __init__(self, nRBFreq, nRBTime, nAllowedMultiUsers, nTX):
        """Inicializa com valores padrão de "nenhum recurso alocado".

        input:
            nRBFreq:            número de RBs em frequência
            nRBTime:            número de RBs no tempo
            nAllowedMultiUsers: número máximo de usuários por RB
            nTX:                número de portas de transmissão da antena
        """
        nRBFreq = int(nRBFreq)
        nRBTime = int(nRBTime)
        nTX = int(nTX)
        # ids dos usuários escalonados em cada RB (-1 = ninguém)
        self.userAllocation = -1 * np.ones((nRBFreq, nRBTime, int(nAllowedMultiUsers)), dtype=int)
        # índice do usuário NOMA "near" (-1 = ninguém)
        self.nomaNearUserAllocation = -1 * np.ones((nRBFreq, nRBTime), dtype=int)
        # potência alocada em W por RB
        self.powerAllocation = np.zeros((nRBFreq, nRBTime))
        # precoders [nRBFreq x nRBTime] de dicts {'W': ...}
        self.precoder = obj_full((nRBFreq, nRBTime), lambda: {'W': np.ones((nTX, 1)) / np.sqrt(nTX)})
        # máscara de RBs acessíveis por este escalonador (spectrum scheduler)
        self.rbGridMask = np.ones((nRBFreq, nRBTime), dtype=bool)
        # número de usuários (multi-user) escalonados em cada RB
        self.userCount = np.ones((nRBFreq, nRBTime), dtype=int)

    def reset(self, nTX):
        """Restaura os valores padrão (nenhum recurso escalonado)."""
        nTX = int(nTX)
        self.userAllocation[...] = -1
        self.nomaNearUserAllocation[...] = -1
        self.powerAllocation[...] = 0
        self.precoder = obj_full(self.precoder.shape, lambda: {'W': np.ones((nTX, 1)) / np.sqrt(nTX)})
        self.userCount[...] = 1

    @property
    def hasUsers(self) -> bool:
        """True se há pelo menos um usuário escalonado (MATLAB: any(userAllocation > 0))."""
        # IDs 0-based: "> 0" do MATLAB vira ">= 0" (sentinela -1)
        return bool(np.any(self.userAllocation >= 0))

    def copy(self):
        """Cópia (necessária para copiar objetos de antena da BS)."""
        new = BaseStationScheduling.__new__(BaseStationScheduling)
        new.userAllocation = self.userAllocation.copy()
        new.powerAllocation = self.powerAllocation.copy()
        new.precoder = _copy.deepcopy(self.precoder)
        new.rbGridMask = self.rbGridMask.copy()
        new.nomaNearUserAllocation = self.nomaNearUserAllocation.copy()
        new.userCount = self.userCount.copy()
        return new
