"""Equivalente a parameters.PathlossModelContainer (Vienna 5G SL Simulator)."""
import warnings
from .setting.base_station_type import BaseStationType
from .setting.indoor import Indoor
from .setting.los import Los
from ._stubs import FreeSpace

class PathlossModelContainer:
    def __init__(self):
        self.minimumCouplingLossdB = {
            BaseStationType.macro: 70.0,
            BaseStationType.pico: 53.0,
            BaseStationType.femto: 45.0
        }
        self.cellAssociationBiasdB = {
            BaseStationType.macro: 0.0,
            BaseStationType.pico: 0.0,
            BaseStationType.femto: 0.0
        }
        self.maximumWallLossdB = float('inf')

        self.modelMap = {}
        for bs in BaseStationType:
            for ind in Indoor:
                for los_type in Los:
                    self.modelMap[(bs, ind, los_type)] = FreeSpace()

    def check_parameters(self) -> None:
        if len(self.cellAssociationBiasdB) < len(BaseStationType):
            warnings.warn('warn:noFemto - Not all base station types have a minimum coupling loss defined.', UserWarning)
        if len(self.cellAssociationBiasdB) < len(BaseStationType):
            warnings.warn('warn:noFemto - Not all base station types have a cell association bias defined.', UserWarning)