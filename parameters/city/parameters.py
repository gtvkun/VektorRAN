"""Equivalente a parameters.city.Parameters (Vienna 5G SL Simulator).

Superclasse de todos os parâmetros de cidade. Cidades são criadas na
simulação adicionando estes parâmetros a parameters.Parameters.cityParameters.
"""
import abc

import numpy as np


class Parameters(abc.ABC):
    """Superclasse dos parâmetros de cidade."""

    # (Abstract, SetAccess = protected) função que cria a cidade; definida nas subclasses
    createCityFunction = None

    def __init__(self):
        # semente do gerador aleatório de alturas dos prédios
        # [1x1] inteiro positivo | "shuffle" (ver RandStream)
        self.heightRandomSeed = "shuffle"

        # flag para gerar ruas no modelo de cidade
        # ver também parameters.user.PoissonStreets
        self.makeStreets = False

        # salvar cidade em arquivo JSON (vazio -> não salva)
        self.saveFile = None

        # carregar cidade de arquivo JSON (vazio -> não carrega)
        self.loadFile = None

        # perda de parede em dB
        self.wallLossdB = 20

        # (SetAccess = protected) índices dos prédios realizados
        self.indicesBuildings = None

    @abc.abstractmethod
    def get_estimated_building_count(self, params):
        """Estima o número de prédios da cidade.

        input:  parameters.Parameters
        output: número estimado de prédios
        """

    def set_indices(self, firstIndex, lastIndex):
        """Define os índices dos prédios (firstIndex:1:lastIndex, inclusivo).

        Os índices são guardados como recebidos (o chamador deve passá-los 0-based).
        """
        self.indicesBuildings = np.arange(firstIndex, lastIndex + 1)

    def copy_private(self, old):
        """Copia o objeto old para este objeto."""
        self.createCityFunction = old.createCityFunction
        self.indicesBuildings = None if old.indicesBuildings is None else np.array(old.indicesBuildings, copy=True)
