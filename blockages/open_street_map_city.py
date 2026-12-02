"""Equivalente a blockages.OpenStreetMapCity (Vienna 5G SL Simulator).

Layout de cidade a partir de dados OpenStreetMap (Overpass API) usando
latitude/longitude.

NOTA: a requisição HTTP usa ``urllib`` (stdlib) no lugar de
``matlab.net.http``. As tags do OSM vêm com ':' (ex.: 'addr:street'); o
jsondecode do MATLAB as transformava em 'addr_street' — ambos são aceitos.
"""
import json
import math
import urllib.parse
import urllib.request
import warnings
from types import SimpleNamespace

import numpy as np

from parameters.constants import Constants

from .building import Building
from .city import City, _get, _is_empty
from .street_system import StreetSystem


def _rad_earth():
    r = Constants.RAD_EARTH
    return r() if callable(r) else r


class OpenStreetMapCity(City):
    """Cidade baseada em OpenStreetMap."""

    def __init__(self, cityParameter, interferenceRegion):
        super().__init__(cityParameter, interferenceRegion)

        self.streetWidth = _get(cityParameter, 'streetWidth')
        self.minBuildingHeight = _get(cityParameter, 'minBuildingHeight')
        self.maxBuildingHeight = _get(cityParameter, 'maxBuildingHeight')
        self.longitude = np.asarray(_get(cityParameter, 'longitude'), dtype=float).ravel()
        self.latitude = np.asarray(_get(cityParameter, 'latitude'), dtype=float).ravel()
        self.wallLoss = _get(cityParameter, 'wallLossdB')

        if not _is_empty(self.loadFile):
            self.load_city_from_file()
        else:
            osmDataList = self._get_open_street_map_data()
            self._save_osm_building_list2_obj([d for d in osmDataList if d.isBuilding])
            self._save_osm_street_list2_obj([d for d in osmDataList if d.isStreet])

        if not _is_empty(self.saveFile):
            self.save_city_to_file()

    @staticmethod
    def get_city(cityParameter, params):
        """Gera a cidade na região de interferência."""
        return OpenStreetMapCity(cityParameter, params.regionOfInterest.interferenceRegion)

    # --- métodos privados ---
    def _conv_arc2_meter(self, coordsArc):
        """Converte lat/lon (graus) em metros."""
        avgLatCorr = math.cos((self.latitude[0] + (self.latitude[1] - self.latitude[0]) * 0.5) * math.pi / 180)
        R = _rad_earth()
        return SimpleNamespace(
            y=np.asarray(coordsArc.lat) * math.pi / 180 * R,
            x=np.asarray(coordsArc.lon) * avgLatCorr * math.pi / 180 * R,
        )

    def _re_center_lat_lon(self, coordsArc):
        """Recentra lat/lon de forma que o centro da área fique em (0,0).

        coordsArc pode ser um elemento ou lista de elementos (concatena).
        """
        if isinstance(coordsArc, (list, tuple)):
            lon = np.concatenate([np.atleast_1d(c.lon) for c in coordsArc])
            lat = np.concatenate([np.atleast_1d(c.lat) for c in coordsArc])
        else:
            lon = np.atleast_1d(coordsArc.lon)
            lat = np.atleast_1d(coordsArc.lat)
        return SimpleNamespace(
            lon=lon - self.longitude[1] + (self.longitude[1] - self.longitude[0]) * 0.5,
            lat=lat - self.latitude[1] + (self.latitude[1] - self.latitude[0]) * 0.5,
        )

    @staticmethod
    def _result2_struct(res):
        """Converte um elemento OSM em (isBuilding, isStreet, name, lat, lon)."""
        name = ""
        tags = res.get('tags')
        if tags is None:
            isStreet = False
            isBuilding = True
        elif 'highway' in tags:
            isStreet = True
            isBuilding = False
            if 'name' in tags:
                name = tags['name']
        else:
            isStreet = False
            isBuilding = True
            street = tags.get('addr:street', tags.get('addr_street'))
            number = tags.get('addr:housenumber', tags.get('addr_housenumber'))
            if street is not None and number is not None:
                name = f"{street} {number}"
        geometry = res.get('geometry', [])
        return SimpleNamespace(
            isBuilding=isBuilding, isStreet=isStreet, name=name,
            lat=np.array([g['lat'] for g in geometry], dtype=float),
            lon=np.array([g['lon'] for g in geometry], dtype=float),
        )

    def _get_open_street_map_data(self):
        """Extrai prédios e ruas da área via Overpass API."""
        lonMin, lonMax = self.longitude[0], self.longitude[1]
        latMin, latMax = self.latitude[0], self.latitude[1]

        bBox = '%f,%f,%f,%f' % (latMin, lonMin, latMax, lonMax)
        outFormat = '[out:json][maxsize:5242880][timeout:180][bbox:%s]' % bBox
        elements = 'rel[building]->.a;(way(r.a:"outer");way[building];way[highway];)'
        resType = 'out geom'
        query = '%s;%s;%s;' % (outFormat, elements, resType)

        uri = 'https://overpass-api.de/api/interpreter?' + urllib.parse.urlencode({'data': query})
        try:
            with urllib.request.urlopen(uri, timeout=200) as resp:
                status = resp.status
                body = resp.read()
        except Exception as e:
            raise RuntimeError(f'Error in OSM HTTP query msg : {e}') from e
        if status != 200:
            raise RuntimeError(f'Error in OSM HTTP query msg : {status}')

        data = json.loads(body.decode('utf-8'))
        return [self._result2_struct(el) for el in data.get('elements', [])]

    def _save_osm_building_list2_obj(self, osmBuildingsList):
        """Converte a lista de prédios OSM em Building com altura aleatória."""
        if len(osmBuildingsList) == 0:
            warnings.warn('No Building in OpenStreetMap found')
            return
        for b in osmBuildingsList:
            reCentered = self._re_center_lat_lon(b)
            coords = self._conv_arc2_meter(reCentered)
            buildingpath = np.vstack((coords.x, coords.y)) + self.origin2D.reshape(2, 1)

            height = (self.randomHeightStream.random_sample()
                      * (self.maxBuildingHeight - self.minBuildingHeight) + self.minBuildingHeight)
            self.buildings.append(Building(buildingpath, height, self.wallLoss, b.name))

    def _save_osm_street_list2_obj(self, osmStreetList):
        """Converte a lista de ruas OSM num StreetSystem."""
        if len(osmStreetList) == 0:
            warnings.warn('No Street in OpenStreetMap found')
            return
        nStreetNodes = sum(len(s.lat) for s in osmStreetList)

        reCentered = self._re_center_lat_lon(osmStreetList)
        coords = self._conv_arc2_meter(reCentered)

        # cada nó conecta ao sucessor: diag(ones(n-1,1),-1)
        connectionMatrix = np.diag(np.ones(nStreetNodes - 1), -1)
        locationMatrix = np.vstack((coords.x, coords.y)) + self.origin2D.reshape(2, 1)
        labels = np.arange(nStreetNodes)  # 0-based

        # remove conexão após o fim de cada rua (MATLAB (k+1,k) -> [k, k-1])
        k = len(osmStreetList[0].lat)
        for s in osmStreetList[1:]:
            connectionMatrix[k, k - 1] = 0
            k = k + len(s.lat)

        if self.makeStreets:
            self.streetSystem = StreetSystem(locationMatrix, connectionMatrix, labels, self.streetWidth)
