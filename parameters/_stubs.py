"""Stubs para dependências de parameters ainda não portadas."""

class FreeSpace:
    pass

class ChannelModelParameters:
    pass

class OpenStreetMap:
    longitude = (0.0, 0.0)
    latitude = (0.0, 0.0)

class RayTracing:
    cityMap = ""

class TransmissionParameters:
    bandwidthHz = 0.0
    feedbackType = None
    from .setting.cqi_parameter_type import CqiParameterType
    cqiParameterType = CqiParameterType.Cqi64QAM
    resourceGrid = None
    @classmethod
    def get_downlink_transmission_parameters(cls): return cls()
    def set_dependent_parameters(self, params): raise NotImplementedError()
    def check_parameters(self): raise NotImplementedError()

class FullPP:
    def estimateResultSize(self, params) -> float: return 0.0
    def combineResults(self, chunk_results): raise NotImplementedError()