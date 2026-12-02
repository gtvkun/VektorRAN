"""Equivalente a smallScaleFading.spatialConsistency.filtering2D (Vienna 5G SL Simulator)."""
from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter

from .._utils import getf, mrandn


def filtering_2d(bsPositions, uePositions, scenParams):
    """Cria valores N(0,1) espacialmente consistentes para todos os pares BS/UE.

    Gera uma grade 2D de valores N(0,1), aplica um filtro exponencial 2D e
    extrai os valores nas posições dos usuários.

    input:
        bsPositions: [3 x nBS] posições das estações base
        uePositions: [3 x nUE] posições dos usuários
        scenParams:  lista de 3 structs (LOS, NLOS, O2I) com lambdaSF, lambdaK,
                     lambdaDS, lambdaASD, lambdaASA, lambdaZSD, lambdaZSA

    output:
        LSP: struct com LOS [nBS x nUE x 7], NLOS [nBS x nUE x 6], O2I [nBS x nUE x 6]
    """
    bsPositions = np.asarray(bsPositions, dtype=float)
    uePositions = np.asarray(uePositions, dtype=float)
    nBS = bsPositions.shape[1]
    nUE = uePositions.shape[1]

    LSP = SimpleNamespace()
    LSP.LOS = np.zeros((nBS, nUE, 7))
    LSP.NLOS = np.zeros((nBS, nUE, 6))
    LSP.O2I = np.zeros((nBS, nUE, 6))

    # região ocupada pelos usuários
    x_min = np.min(uePositions[0, :])
    x_max = np.max(uePositions[0, :])
    y_min = np.min(uePositions[1, :])
    y_max = np.max(uePositions[1, :])

    # número de pixels de extensão do mapa em cada borda
    extPixels = 5

    # distâncias de decorrelação [3 x 7]: SF, K, DS, ASD, ASA, ZSD, ZSA
    lam = np.zeros((3, 7))
    for k in range(3):
        sp = scenParams[k]
        lam[k, :] = [getf(sp, 'lambdaSF'),
                     getf(sp, 'lambdaK') if k == 0 else np.nan,
                     getf(sp, 'lambdaDS'), getf(sp, 'lambdaASD'),
                     getf(sp, 'lambdaASA'), getf(sp, 'lambdaZSD'),
                     getf(sp, 'lambdaZSA')]

    targets = [LSP.LOS, LSP.NLOS, LSP.O2I]

    for iLinkType in range(3):
        for bb in range(nBS):
            # amostras por metro: usa a menor distância de decorrelação
            # (min do MATLAB ignora NaN -> nanmin)
            samples = 4 / np.nanmin(lam[iLinkType, :])

            lambda_pixel = lam[iLinkType, :] * samples

            nPixelsX = int(np.floor((x_max - x_min) * samples)) + 1 + 2 * extPixels
            nPixelsY = int(np.floor((y_max - y_min) * samples)) + 1 + 2 * extPixels

            quantOffsetX = (x_max - x_min) - np.floor(x_max - x_min)
            quantOffsetY = (y_max - y_min) - np.floor(y_max - y_min)

            for ll in range(7):
                if np.isnan(lambda_pixel[ll]):  # sem fator K para NLOS e O2I
                    continue

                # filtro, comprimento limitado
                d_offset = int(min(np.ceil(lambda_pixel[ll] * 4), 500))
                d = np.arange(0, d_offset + 1)
                h = np.exp(-1 * d / lambda_pixel[ll]) / np.sqrt(lambda_pixel[ll])

                nPixelsX_ext = nPixelsX + 2 * d_offset
                nPixelsY_ext = nPixelsY + d_offset

                # índices (0-based) da parte central
                centerIndX = np.arange(d_offset, d_offset + nPixelsX)
                centerIndY = np.arange(d_offset, d_offset + nPixelsY)

                # precisão simples como no MATLAB
                mapa = mrandn(nPixelsY_ext, nPixelsX_ext, dtype=np.float32)
                mapa = lfilter(h.astype(np.float32), np.float32(1), mapa, axis=0)  # direção x (dim 1 MATLAB)
                mapa = lfilter(h.astype(np.float32), np.float32(1), mapa, axis=1)  # direção y (dim 2 MATLAB)

                # inverte direção Y (indexação do MATLAB)
                mapa = mapa[::-1, :]

                # remove extensão
                mapa = mapa[np.ix_(centerIndY, centerIndX)]

                # renormaliza (std do MATLAB usa N-1)
                mu = np.mean(mapa)
                sigma = np.std(mapa, ddof=1)
                mapa = (mapa - mu) / sigma

                originX = x_min - extPixels / samples + 1 / 2 * quantOffsetX
                originY = y_min - extPixels / samples + 1 / 2 * quantOffsetY

                # pixels 1-based como no MATLAB; convertidos para 0-based na leitura
                uePosPixel = np.floor((uePositions[0:2, :] - np.array([[originX], [originY]])) * samples).astype(int)

                if iLinkType == 0:
                    ll_corr = ll
                else:
                    # compensa ausência do fator K (MATLAB: ll >= 3 -> ll-1)
                    ll_corr = ll - 1 if ll >= 2 else ll
                for uu in range(nUE):
                    targets[iLinkType][bb, uu, ll_corr] = mapa[uePosPixel[1, uu] - 1, uePosPixel[0, uu] - 1]

    return LSP
