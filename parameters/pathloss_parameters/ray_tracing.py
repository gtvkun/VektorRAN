"""Equivalente a parameters.pathlossParameters.RayTracing (Vienna 5G SL Simulator)."""
import math

from .parameters import Parameters
from ._stubs import RayTracing as _RayTracingModel


class RayTracing(Parameters):
    """Modelo de ray tracing - requer o ray tracer do MATLAB.

    initial author: Le Hao
    """

    def __init__(self):
        # tipo de modelo de propagação: 'freespace','rain','gas','fog',
        # 'close-in', 'longley-rice', 'tirem', 'raytracing'
        self.propModel = "raytracing"

        # método de ray tracing: "sbr" ou "image"
        self.RTmethod = "sbr"

        # separação angular média entre raios lançados:
        # "medium", "high", "low" ou escalar em graus em [0.05, 10]
        self.angularSeparation = "medium"

        # número máximo de reflexões, inteiro em [0, 10]
        self.maxNumReflections = 2

        # número máximo de difrações de borda, inteiro em [0, 2]
        # (suportado a partir do R2023a, mas muito lento)
        self.maxNumDiffractions = 0

        # material das construções: "concrete", "perfect-reflector", "brick",
        # "wood", "glass", "metal" ou "custom"
        self.buildingMaterial = "concrete"

        # permissividade relativa das construções (material "custom")
        # 5.31 corresponde a concreto em 1.9 GHz
        self.buildingPermittivity = 5.31

        # condutividade das construções (material "custom")
        # 0.0548 corresponde a concreto em 1.9 GHz
        self.buildingConductivity = 0.0548

        # material do terreno: "concrete", "perfect-reflector", "brick",
        # "water", "vegetation", "loam", "custom"
        self.terrainMaterial = "concrete"

        # permissividade relativa do terreno (material "custom")
        self.terrainPermittivity = 5.31

        # condutividade do terreno (material "custom")
        self.terrainConductivity = 0.0548

        # sistema de coordenadas do mapa e dos sites: "geographic" ou "cartesian"
        self.coordinateSystem = "geographic"

        # nome do arquivo do mapa da cidade usado no ray tracing
        # (vazio se uma cidade OpenStreetMap for usada; o download é feito
        # automaticamente em "dataFiles/blockages/OSM.osm")
        # see also parameters.city.OpenStreetMap, parameters.Parameters.setDependentParameters
        self.cityMap = "dataFiles/blockages/OSMWien.osm"

        # path loss absoluto máximo em dB (Inf: não descarta caminhos)
        self.maxAbsolutePathlossdB = math.inf

        # path loss relativo máximo em dB em relação ao raio mais forte
        self.maxRelativePathlossdB = 40

        # path loss em dB atribuído a usuários em outage (não alcançados
        # pelo transmissor no ray tracing)
        self.outageUserLossdB = 200

    def create_path_loss_model(self, params):
        """Cria o objeto que calcula o path loss.

        input:
            params: [1x1]parameters.Parameters
        """
        # MATLAB: params.cityParameters.values (containers.Map -> cell array)
        city = params.cityParameters
        city_values = list(city.values()) if isinstance(city, dict) else city
        return _RayTracingModel(self, city_values)
