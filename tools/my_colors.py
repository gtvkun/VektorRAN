"""Equivalente a tools.myColors (Vienna 5G SL Simulator)."""
import numpy as np


class myColors:
    """Define valores RGB para várias cores."""

    @staticmethod
    def matlab_blue():
        return np.array([0, 0.4470, 0.7410])

    @staticmethod
    def matlab_orange():
        return np.array([0.8500, 0.3250, 0.0980])

    @staticmethod
    def matlab_yellow():
        return np.array([0.9290, 0.6940, 0.1250])

    @staticmethod
    def matlab_purple():
        return np.array([0.4940, 0.1840, 0.5560])

    @staticmethod
    def matlab_green():
        return np.array([0.4660, 0.6740, 0.1880])

    @staticmethod
    def dark_green():
        return np.array([0, 0.5430, 0])

    @staticmethod
    def matlab_light_blue():
        return np.array([0.3010, 0.7450, 0.9330])

    @staticmethod
    def matlab_red():
        return np.array([0.6350, 0.0780, 0.1840])

    @staticmethod
    def white():
        return np.array([1.0, 1.0, 1.0])

    @staticmethod
    def black():
        return np.array([0.0, 0.0, 0.0])

    @staticmethod
    def gray():
        return np.array([0.5, 0.5, 0.5])

    @staticmethod
    def light_gray():
        return np.array([0.75, 0.75, 0.75])

    @staticmethod
    def dark_gray():
        return np.array([0.25, 0.25, 0.25])


# alias em CamelCase
MyColors = myColors
