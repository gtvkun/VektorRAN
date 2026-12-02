"""Equivalente a parameters.indoorDecision.Static (Vienna 5G SL Simulator).

Todos os usuários do grupo são indoor ou outdoor, conforme a configuração.
Ver também simulation.ChunkSimulation.setIsIndoor, parameters.setting.Indoor.
"""
from parameters.setting.indoor import Indoor


class Static:
    """Decisão indoor/outdoor estática."""

    def __init__(self, isIndoor=None):
        """Define isIndoor a partir de parameters.setting.Indoor.

        input:
            isIndoor: [1x1]enum parameters.setting.Indoor
        """
        # indica se os usuários estão indoor
        # [1x1]logical
        self.isIndoor = None

        if isIndoor is not None:
            if isIndoor == Indoor.indoor:
                self.isIndoor = True
            elif isIndoor == Indoor.outdoor:
                self.isIndoor = False
            else:
                raise ValueError('indoorDecision.Static needs to be "indoor" or "outdoor"')
        else:
            raise ValueError("noSetting:IndoorOrOutdoor - Static indoor/outdoor decision requires the "
                             "parameters.setting.Indoor input for decision.")
