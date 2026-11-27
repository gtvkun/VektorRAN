"""Equivalente a parameters.setting.FeedbackType."""
import enum

class FeedbackType(enum.IntEnum):
    clsm = 1
    olsm = 2
    muMIMO = 3
    minimum = 4