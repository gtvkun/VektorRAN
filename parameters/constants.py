"""Equivalente a parameters.Constants (Vienna 5G SL Simulator)."""
import math

class Constants:
    @staticmethod
    def SPEED_OF_LIGHT() -> float:
        return 299792458.0

    @staticmethod
    def NOISE_FLOOR() -> float:
        return 10 * math.log10(290 * 1.38064852e-23)

    @staticmethod
    def RAD_EARTH() -> float:
        return 6371000.0