"""Equivalente a parameters.indoorDecision.Random (Vienna 5G SL Simulator).

A propriedade indoor/outdoor é decidida aleatoriamente com uma probabilidade
definida. Ver também simulation.ChunkSimulation.setIsIndoor.
"""


class Random:
    """Decisão indoor/outdoor aleatória."""

    def __init__(self, indoorProbability=None):
        """Define indoorProbability se for passado ao construtor.

        input:
            indoorProbability: [1x1]double probabilidade de um usuário estar indoor
        """
        # probabilidade de um usuário estar indoor
        self.indoorProbability = 0.5

        if indoorProbability is not None:
            self.indoorProbability = indoorProbability
