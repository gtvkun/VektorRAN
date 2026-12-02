"""Equivalente a parameters.user.movement.Parameters (Vienna 5G SL Simulator).

Superclasse dos parâmetros de movimento de usuários.
"""


class Parameters:
    """Superclasse dos modelos de movimento (tools.HiddenHandle & Heterogeneous).

    Propriedade abstrata:
        movementFunction: handle da função de movimento (networkGeometry.MovementFunctions)
    """

    # (Abstract) definido nas subclasses
    movementFunction = None

    def check_parameters(self, _params=None):
        """Verifica parâmetros (nada a verificar na superclasse)."""
        pass
