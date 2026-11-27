"""Equivalente a parameters.setting.TrafficModelType."""
import enum

class TrafficModelType(enum.IntEnum):
    FullBuffer = 1
    ConstantRate = 2
    FTP = 3
    HTTP = 4
    Video = 5
    Gaming = 6
    VoIP = 7