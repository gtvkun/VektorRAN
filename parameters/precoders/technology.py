"""Equivalente a parameters.precoders.Technology (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.setting.network_element_technology import NetworkElementTechnology
from precoders.precoder_technology import PrecoderTechnology

from .parameters import Parameters
from .lte_dl import LteDL
from .precoder_5g import Precoder5G
from ._stubs import CompositeBasestation


class Technology(Parameters):
    """Precoder especial para compartilhamento de espectro.

    Se antenas de tecnologias diferentes estão conectadas a uma BS, cada
    tecnologia pode receber um precoder individual.

    initial author: Alexander Bokor
    """

    def __init__(self):
        # MATLAB: cell indexado pelo valor do enum NetworkElementTechnology;
        # aqui dict {NetworkElementTechnology: parameters.precoders.Parameters}
        # (propriedade privada no MATLAB)
        self._tech2PrecoderParams = {}
        # valores padrão: precoders LTE e 5G
        self.set_tech_precoder(NetworkElementTechnology.LTE, LteDL())
        self.set_tech_precoder(NetworkElementTechnology.NRMN_5G, Precoder5G())

    def set_tech_precoder(self, technology, precoder):
        """Define os parâmetros de precoder para a tecnologia.

        input:
            technology: [1x1]enum parameters.setting.NetworkElementTechnology
            precoder:   [1x1]parameters.precoders.Parameters
        """
        self._tech2PrecoderParams[NetworkElementTechnology(technology)] = precoder

    def get_tech_precoder(self, technology):
        """Retorna os parâmetros de precoder da tecnologia."""
        return self._tech2PrecoderParams[NetworkElementTechnology(technology)]

    def generate_precoder(self, transmissionParameters, baseStations):
        """Gera o objeto precoder (precoders.PrecoderTechnology).

        O mapeamento passado ao PrecoderTechnology é um dict
        {tecnologia: precoders.Precoder} (cell indexado por tecnologia no MATLAB).
        """
        tech2Precoder = {}
        for technology, precoderParams in self._tech2PrecoderParams.items():
            if precoderParams is not None:
                tech2Precoder[technology] = precoderParams.generate_precoder(transmissionParameters, baseStations)
        return PrecoderTechnology(tech2Precoder)

    def check_config(self, transmissionParameters, schedulerParameters, baseStations):
        """Verifica se os parâmetros são válidos para este precoder."""
        # se BSs compostas estão em uso, pega as sub-BSs; apenas elas
        # interessam aos precoders
        baseStations = self._as_list(baseStations)
        if baseStations and all(isinstance(bs, CompositeBasestation) for bs in baseStations):
            baseStationList = []
            for bs in baseStations:
                baseStationList.extend(self._as_list(bs.subBaseStationList))
        else:
            baseStationList = baseStations

        bsTech = np.zeros(len(baseStationList), dtype=int)
        # verifica se todas as antenas de cada BS são da mesma tecnologia
        for iBs, bs in enumerate(baseStationList):
            bsAntennas = self._as_list(bs.antennaList)
            if any(a.technology != bsAntennas[0].technology for a in bsAntennas):
                raise RuntimeError("Something wrong happened in the composite base station creations.")
            bsTech[iBs] = bsAntennas[0].technology

        antennaList = self._antenna_list(baseStationList)
        usedTechs = np.unique([a.technology for a in antennaList])

        isValid = True
        for tech in usedTechs:
            precoderParameter = self._tech2PrecoderParams[NetworkElementTechnology(int(tech))]
            techBs = [bs for bs, t in zip(baseStationList, bsTech) if t == tech]
            # NOTE: fiel ao MATLAB (isValid | ...): como isValid começa True,
            # o resultado é sempre True; check_config é chamado pelos warnings.
            isValid = isValid | bool(precoderParameter.check_config(transmissionParameters, schedulerParameters, techBs))
        return isValid
