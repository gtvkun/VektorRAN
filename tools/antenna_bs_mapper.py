"""Equivalente a tools.AntennaBsMapper (Vienna 5G SL Simulator).

Mapeia índices globais de antenas para índices locais.

Exemplo (índices 0-based no Python; o Vienna usa 1-based):
Para duas BSs compostas com duas sub-BSs cada, com 1 ou 2 antenas:
  BS  Ant subBS  Ant iSubBS
  0   0   0      0   0
  0   1   1      0   1
  0   2   1      1   1
  1   0   2      0   0
  1   1   2      1   0
  1   2   3      0   1
"""
import numpy as np

from .hidden_handle import HiddenHandle


def _is_composite_basestation(bs) -> bool:
    """isa(bs, 'networkElements.bs.CompositeBasestation') sem importar o pacote
    (ainda não portado): verifica o nome das classes na MRO."""
    return any(klass.__name__ == 'CompositeBasestation' for klass in type(bs).__mro__)


class AntennaBsMapper(HiddenHandle):
    """Tabela de consulta antena global -> (BS, antena local, sub-BS, ...).

    Propriedade:
        antennaBsMap: [nAntenna x 5]int (todos os índices 0-based)
            [:, 0] índice da BS à qual a antena pertence
            [:, 1] índice local da antena na sua BS
            [:, 2] índice global da sub-BS à qual a antena pertence
            [:, 3] índice local da antena na sua sub-BS
            [:, 4] índice local da sub-BS na sua BS
    """

    def __init__(self, baseStationList):
        baseStationList = list(baseStationList)
        nAntennas = sum(len(bs.antennaList) for bs in baseStationList)
        self.antennaBsMap = np.zeros((nAntennas, 5), dtype=int)

        iAntTot = 0   # contador global de antenas
        iSubBsTot = 0  # contador global de (sub)-BSs

        for iBS, bs in enumerate(baseStationList):
            if _is_composite_basestation(bs):
                # BS composta: laço adicional pelas sub-BSs
                iAntSuper = 0
                for iSubBS, subBs in enumerate(bs.subBaseStationList):
                    for iAnt in range(len(subBs.antennaList)):
                        self.antennaBsMap[iAntTot, :] = [iBS, iAntSuper, iSubBsTot, iAnt, iSubBS]
                        iAntTot += 1
                        iAntSuper += 1
                    iSubBsTot += 1
            else:
                for iAnt in range(len(bs.antennaList)):
                    self.antennaBsMap[iAntTot, :] = [iBS, iAnt, iSubBsTot, iAnt, 0]
                    iAntTot += 1
                iSubBsTot += 1

    def _lookup(self, column, globalAntennaIndex):
        idx = np.asarray(globalAntennaIndex)
        values = self.antennaBsMap[:, column]
        flat = idx.reshape(-1).astype(int)
        # índice negativo (-1) = "nenhuma antena" (o Vienna usa 0 para isso)
        out = np.where(flat >= 0, values[np.clip(flat, 0, None)] if len(values) else -1, -1)
        if idx.ndim == 0:
            return int(out[0])
        return out.reshape(idx.shape)

    def get_b_sindex(self, globalAntennaIndex):
        """Índice da BS a partir do índice global da antena (mesmo formato da entrada)."""
        return self._lookup(0, globalAntennaIndex)

    def get_sub_b_sindex(self, globalAntennaIndex):
        """Índice local da sub-BS (na BS composta) a partir do índice global da antena."""
        return self._lookup(4, globalAntennaIndex)

    def get_global_antenna_indices(self, bsIndex):
        """Índices globais das antenas que pertencem à BS ``bsIndex``."""
        return np.flatnonzero(self.antennaBsMap[:, 0] == bsIndex)

    # nomes snake_case mais legíveis
    get_bs_index = get_b_sindex
    get_sub_bs_index = get_sub_b_sindex
