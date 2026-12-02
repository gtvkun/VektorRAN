"""Stubs para dependências de parameters.blockages ainda não portadas.

NÃO IMPLEMENTAM COMPORTAMENTO REAL.
"""


class Building:
    """STUB: portar blockages.Building."""

    @staticmethod
    def generate_predefined_positions(buildingParameters, params, *args):
        raise NotImplementedError("Portar blockages.Building.generatePredefinedPositions.")


class WallBlockage:
    """STUB: portar blockages.WallBlockage."""

    @staticmethod
    def generate_predefined_positions(wallParameters, params, *args):
        raise NotImplementedError("Portar blockages.WallBlockage.generatePredefinedPositions.")
