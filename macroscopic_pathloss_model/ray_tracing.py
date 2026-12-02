"""Equivalente a macroscopicPathlossModel.RayTracing (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.constants import Constants
from .pathloss_model import PathlossModel


class RayTracing(PathlossModel):
    """Path loss via ray tracer do MATLAB (Antenna/RF Propagation Toolbox).

    NOTE: o cálculo depende de propagationModel/siteviewer/txsite/rxsite/
    raytrace/sigstrength (toolboxes MATLAB), sem equivalente direto em Python.
    A conversão de coordenadas é portada; o ray tracing levanta
    NotImplementedError.
    """

    def __init__(self, rayTracingParams, city):
        """
        input:
            rayTracingParams: parameters.pathlossParameters.RayTracing
            city:             lista (cell no MATLAB) cujo 1º elemento tem latitude/longitude
        """
        self.propModel = rayTracingParams.propModel
        self.RTmethod = rayTracingParams.RTmethod
        self.angularSeparation = rayTracingParams.angularSeparation
        self.maxNumReflections = rayTracingParams.maxNumReflections
        self.maxNumDiffractions = rayTracingParams.maxNumDiffractions
        self.buildingMaterial = rayTracingParams.buildingMaterial
        self.buildingPermittivity = rayTracingParams.buildingPermittivity
        self.buildingConductivity = rayTracingParams.buildingConductivity
        self.terrainMaterial = rayTracingParams.terrainMaterial
        self.terrainPermittivity = rayTracingParams.terrainPermittivity
        self.terrainConductivity = rayTracingParams.terrainConductivity
        self.coordinateSystem = rayTracingParams.coordinateSystem
        self.cityMap = rayTracingParams.cityMap
        self.outageUserLossdB = rayTracingParams.outageUserLossdB
        self.latitude = city[0].latitude
        self.longitude = city[0].longitude
        self.maxAbsolutePathlossdB = rayTracingParams.maxAbsolutePathlossdB
        self.maxRelativePathlossdB = rayTracingParams.maxRelativePathlossdB

    @staticmethod
    def _concat_position_lists(elements):
        """Equivalente a `[elements.positionList]` seguido de indexação (linha, coluna).

        No MATLAB, concatenação horizontal de arrays [3 x nSlot x nWrap] junta no
        eixo 2 e a indexação com 2 subscritos colapsa as dimensões finais em
        ordem column-major.
        """
        pos = [np.asarray(e.positionList, dtype=float) for e in elements]
        pos = [p.reshape(3, p.shape[1], -1) if p.ndim >= 2 else p.reshape(3, 1, 1) for p in pos]
        cat = np.concatenate(pos, axis=1)
        return cat.reshape(3, -1, order='F')

    def get_geographic_coordinates(self, antennas, users, nSlots):
        """Converte coordenadas cartesianas locais em geográficas (parte inicial de getPathloss)."""
        lat = self.latitude
        lon = self.longitude
        R = Constants.RAD_EARTH()
        avgLatCorr = np.cos((lat[0] + (lat[1] - lat[0]) * 1 / 2) * np.pi / 180)

        coordAnt = self._concat_position_lists(antennas)
        xCoordAnt = coordAnt[0, ::nSlots]
        yCoordAnt = coordAnt[1, ::nSlots]
        zCoordAnt = coordAnt[2, ::nSlots]
        coordsAntLat = yCoordAnt / R / np.pi * 180
        coordsAntLon = xCoordAnt / R / np.pi * 180 / avgLatCorr
        coordsAntLatitude = coordsAntLat + lat[1] - (lat[1] - lat[0]) * 1 / 2
        coordsAntLongitude = coordsAntLon + lon[1] - (lon[1] - lon[0]) * 1 / 2

        coordUser = self._concat_position_lists(users)
        xCoordUser = coordUser[0, ::nSlots]
        yCoordUser = coordUser[1, ::nSlots]
        zCoordUser = coordUser[2, ::nSlots]
        coordsUserLat = yCoordUser / R / np.pi * 180
        coordsUserLon = xCoordUser / R / np.pi * 180 / avgLatCorr
        coordsUserLatitude = coordsUserLat + lat[1] - (lat[1] - lat[0]) * 1 / 2
        coordsUserLongitude = coordsUserLon + lon[1] - (lon[1] - lon[0]) * 1 / 2

        return (coordsAntLatitude, coordsAntLongitude, zCoordAnt,
                coordsUserLatitude, coordsUserLongitude, zCoordUser)

    def get_pathloss(self, antennas, users, nSlots, *args):
        """Executa o ray tracing para obter o path loss de todos os links.

        NOTE: assinatura diferente dos demais modelos (como no Vienna):
        (antennas, users, nSlots).
        """
        coords = self.get_geographic_coordinates(antennas, users, nSlots)  # noqa: F841

        # potência de transmissão irrelevante para o path loss (> 0)
        txpower = 10  # noqa: F841
        usedCCs = antennas[0].usedCCs
        firstCC = usedCCs[0] if isinstance(usedCCs, (list, tuple, np.ndarray)) else usedCCs
        txFreq = firstCC.centerFrequencyGHz * 1e9  # noqa: F841

        # No MATLAB:
        #   pm = propagationModel(propModel, "Method", RTmethod, ...)
        #   viewer = siteviewer("Buildings", cityMap, "Basemap", "topographic")
        #   ant = txsite(...); ue = rxsite(...)
        #   RayAntUE = raytrace(ant, ue, pm)
        #   ssAntUE = sigstrength(ue, ant, pm) - 30      % dBm -> dB
        #   pathLossdB = todB(txpower) - ssAntUE
        #   pathLossdB = min(pathLossdB, outageUserLossdB)
        #   show(ant); show(ue); plot(...); close(viewer)
        raise NotImplementedError(
            'RayTracing depende das toolboxes de propagação do MATLAB '
            '(propagationModel/siteviewer/raytrace/sigstrength) e não foi portado.')
