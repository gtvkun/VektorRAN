"""Equivalente a parameters.precoders.ZeroForcing (Vienna 5G SL Simulator)."""
import warnings

from parameters.setting.scheduler_type import SchedulerType

from .parameters import Parameters


class ZeroForcing(Parameters):
    """Precoding zero-forcing para MIMO multiusuário.

    initial author: Alexander Bokor

    see also parameters.setting.SchedulerType.multiUser,
    parameters.setting.FeedbackType.muMIMO
    """

    def generate_precoder(self, transmissionParameters=None, baseStations=None):
        """O precoding é feito pelo scheduler; retorna apenas uma string (como no MATLAB)."""
        return "Precoding handled by scheduler."

    def check_config(self, transmissionParameters, schedulerParameters, baseStations=None):
        """Verifica se os parâmetros são válidos para este precoder."""
        if schedulerParameters.type != SchedulerType.multiUser:
            warnings.warn("Zero-Forcing Precoding is only compatible with multi-user scheduling. "
                          "Select a multi-user scheduler in the scenario file.")
            return False
        return True
