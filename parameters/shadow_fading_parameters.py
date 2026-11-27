"""Equivalente a parameters.ShadowFadingParameters (Vienna 5G SL Simulator)."""
import math

class ShadowFadingParameters:
    def __init__(self):
        self.on = False
        self.resolution = 5.0
        self.mapCorr = 0.5
        self.meanSFV = 0.0
        self.stdDevSFV = 1.0
        self.decorrDist = math.log(2) * 20