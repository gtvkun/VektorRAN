"""Equivalente a macroscopicPathlossModel.Cost231WI (Vienna 5G SL Simulator)."""
import numpy as np

from .pathloss_model import PathlossModel


class Cost231WI(PathlossModel):
    """(Abstract) Path loss COST231 Walfisch-Ikegami — COST 231 Cap. 4 p. 136."""

    def __init__(self, streetOrientation, buildingSeperationM, streetWidthM, buildingHeightM, isUrban):
        self.streetOrientation = streetOrientation
        self.streetWidthM = streetWidthM
        self.buildingSeperationM = buildingSeperationM
        self.buildingHeightM = buildingHeightM
        self.isUrban = isUrban

    def los_wi_pathloss(self, distances2Dm, frequencyArrayMHz):
        """Path loss LOS (losWIPathloss) — Eq. 4.4.5."""
        distances2DKm = np.asarray(distances2Dm, dtype=float) / 1e3
        return 42.6 + 26 * np.log10(distances2DKm) + 20 * np.log10(np.asarray(frequencyArrayMHz, dtype=float))

    def nlos_wi_pathloss(self, distances2Dm, frequencyArrayMHz, antHeightsM, ueHeightsM):
        """Path loss NLOS (nlosWIPathloss)."""
        distances2Dm = np.atleast_1d(np.asarray(distances2Dm, dtype=float))
        frequencyArrayMHz = np.asarray(frequencyArrayMHz, dtype=float)
        nLinks = distances2Dm.shape[-1]
        antHeightsM = np.broadcast_to(np.asarray(antHeightsM, dtype=float), (nLinks,))
        ueHeightsM = np.asarray(ueHeightsM, dtype=float)

        dUe = self.buildingHeightM - ueHeightsM
        dAnt = antHeightsM - self.buildingHeightM
        distances2DKm = distances2Dm / 1e3

        # perda por orientação da rua (inclui componente LOS)
        so = self.streetOrientation
        if 0 <= so < 35:
            LOri = -10 + 0.354 * so
        elif 35 <= so < 55:
            LOri = 2.5 + 0.075 * (so - 33)
        elif 55 <= so < 90:
            LOri = 4 + 0.114 * (so - 55)
        else:
            # no MATLAB, LOri ficaria indefinido -> erro
            raise ValueError('streetOrientation fora de [0, 90): LOri indefinido.')

        # ka: aumento do path loss para antenas abaixo do telhado;
        # kd, kf: dependência da difração multi-tela com distância e frequência
        isAntBelow = antHeightsM <= self.buildingHeightM
        is500M = distances2DKm > 0.5

        kd = 18 * np.ones(nLinks)
        ka = 54 * np.ones(nLinks)
        kf = -4 * np.ones(nLinks)
        Lbsh = np.zeros(nLinks)

        if np.any(isAntBelow):
            # NOTE: no Vienna, dAnt não é indexado (só funciona se todas as
            # antenas estiverem abaixo do telhado); aqui indexado por isAntBelow.
            kd[isAntBelow] = kd[isAntBelow] - 15 * dAnt[isAntBelow] / self.buildingHeightM
            ka[isAntBelow] = ka[isAntBelow] - 0.8 * dAnt[isAntBelow]
        elif np.any(isAntBelow & is500M):
            # NOTE: ramo inalcançável no Vienna (só é avaliado quando nenhum
            # isAntBelow é verdadeiro) e com referências inválidas
            # (obj.distances2Dkm). Mantido com a semântica aparente.
            m = isAntBelow & is500M
            ka[m] = ka[m] * distances2DKm[m] / 0.5
        if np.any(~isAntBelow):
            Lbsh[~isAntBelow] = -18 * np.log10(1 + dAnt[~isAntBelow])
        kf = kf + (0.7 + self.isUrban * 0.8) * (frequencyArrayMHz / 925 - 1)

        Lmsd = (Lbsh + ka + kd * np.log10(distances2DKm) + kf * np.log10(frequencyArrayMHz)
                - 9 * np.log10(self.buildingSeperationM))

        Lrts = (-16.9 - 10 * np.log10(self.streetWidthM) + 10 * np.log10(frequencyArrayMHz)
                + 20 * np.log10(dUe) + LOri)

        LA = Lrts + Lmsd
        # propagação de espaço livre para links NLOS
        L0 = 32.4 + 20 * np.log10(distances2DKm) + 20 * np.log10(frequencyArrayMHz)

        return L0 + LA
