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

class FullPP:
    def estimateResultSize(self, params) -> float: return 0.0
    def combineResults(self, chunk_results): raise NotImplementedError()