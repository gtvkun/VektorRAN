"""Stubs para dependências de parameters.user ainda não portadas.

NÃO IMPLEMENTAM COMPORTAMENTO REAL.
"""
# stubs de networkGeometry compartilhados com parameters.basestation
from parameters.basestation._stubs import (  # noqa: F401
    InterferenceRegionUniform,
    PredefinedPositionsGeometry,
    UniformDistribution,
    _NodeDistributionStub,
)


# ---------------------------------------------------------------------------
# networkElements.ue
# ---------------------------------------------------------------------------
class User:
    """STUB: portar networkElements.ue.User."""

    def __init__(self):
        self.positionList = None


# ---------------------------------------------------------------------------
# networkGeometry
# ---------------------------------------------------------------------------
class GaussClusterGeometry(_NodeDistributionStub):
    """STUB: portar networkGeometry.GaussCluster."""


class UniformClusterGeometry(_NodeDistributionStub):
    """STUB: portar networkGeometry.UniformCluster."""


class MovementFunctions:
    """STUB: portar networkGeometry.MovementFunctions."""

    @staticmethod
    def set_movement_static(*args, **kwargs):
        raise NotImplementedError("Portar networkGeometry.MovementFunctions.setMovementStatic.")

    @staticmethod
    def set_movement_random_walk(*args, **kwargs):
        raise NotImplementedError("Portar networkGeometry.MovementFunctions.setMovementRandomWalk.")

    @staticmethod
    def set_movement_random_direction(*args, **kwargs):
        raise NotImplementedError("Portar networkGeometry.MovementFunctions.setMovementRandomDirection.")

    @staticmethod
    def set_movement_predefined(*args, **kwargs):
        raise NotImplementedError("Portar networkGeometry.MovementFunctions.setMovementPredefined.")


# ---------------------------------------------------------------------------
# parameters.losDecision
# ---------------------------------------------------------------------------
class LosDecisionSuper:
    """STUB: portar parameters.losDecision.losDecisionSuper."""


class LosDecisionGeometry(LosDecisionSuper):
    """STUB: portar parameters.losDecision.Geometry."""
