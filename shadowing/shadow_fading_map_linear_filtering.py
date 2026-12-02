"""Equivalente a shadowing.ShadowFadingMapLinearFiltering (Vienna 5G SL Simulator).

Gera um mapa de shadow fading correlacionado espacialmente aplicando um filtro
linear a ruído gaussiano bidimensional, conforme:
T. Dittrich, M. Taranetz and M. Rupp, "An Efficient Method for Avoiding Shadow
Fading Maps in System Level Simulations," WSA 2017.

Os arrays seguem o layout do Vienna: [sizeX x sizeY x nMaps]. Índices de mapa
(``iMap``) são 0-based.
"""
import math
import warnings

import numpy as np

from tools.hidden_handle import HiddenHandle


class ShadowFadingMapLinearFiltering(HiddenHandle):
    """Mapas de shadow fading via filtragem linear (no domínio da frequência).

    Propriedades públicas (SetAccess privado no Vienna):
        alpha:      ln(2)/distância de decorrelação [1/m]
        meanSFV:    média do shadow fading
        stdDevSFV:  desvio padrão do shadow fading
        nMaps:      número de mapas (tipicamente nº de BSs/antenas)
        mapCorr:    correlação entre mapas de BSs diferentes
        resolution: resolução da quantização da ROI [m/pixel]
        sizeX, sizeY: número de pixels em x e y
    Propriedades privadas: autocorrelation, pathlossMapSpectra, psd,
    pathlossMaps, isMapCalculated.
    """

    def __init__(self, sizeX, sizeY, nMaps, resolution, mapCorr, meanSFV, stdDevSFV, decorrDist=None):
        """
        input:
            sizeX      [1x1]int número de pixels em x
            sizeY      [1x1]int número de pixels em y
            nMaps      [1x1]int número de mapas gerados
            resolution [1x1]double tamanho de cada pixel em metros
            mapCorr    [1x1]double correlação entre mapas
            meanSFV    [1x1]double média dos valores de shadow fading
            stdDevSFV  [1x1]double desvio padrão dos valores de shadow fading
            decorrDist [1x1]double distância em que a correlação cai para 0.5
        """
        if decorrDist is not None:
            self.alpha = math.log(2) / decorrDist
        else:
            self.alpha = 1 / 20

        sizeX = int(sizeX)
        sizeY = int(sizeY)
        self.sizeX = sizeX
        self.sizeY = sizeY
        self.nMaps = int(nMaps)
        self.meanSFV = meanSFV
        self.stdDevSFV = stdDevSFV
        self.mapCorr = mapCorr
        self.resolution = resolution

        self.pathlossMaps = None
        self.isMapCalculated = None
        self.pathlossMapSpectra = None

        distanceMap = np.zeros((sizeX * 2, sizeY * 2))
        iX, iY = np.meshgrid(np.arange(sizeX + 1), np.arange(sizeY + 1), indexing='ij')
        distanceMap[:sizeX + 1, :sizeY + 1] = np.sqrt(iX ** 2 + iY ** 2)

        # usa a simetria do mapa para economizar tempo de cálculo
        distanceMap[sizeX + 1:, :sizeY + 1] = distanceMap[sizeX - 1:0:-1, :sizeY + 1]
        distanceMap[sizeX + 1:, sizeY + 1:] = distanceMap[sizeX - 1:0:-1, sizeY - 1:0:-1]
        distanceMap[:sizeX + 1, sizeY + 1:] = distanceMap[:sizeX + 1, sizeY - 1:0:-1]
        self.autocorrelation = np.exp(-self.alpha * distanceMap * resolution)

        # densidade espectral de energia do filtro
        self.psd = np.fft.fft2(self.autocorrelation)
        # despreza a parte imaginária da PSD se pequena o suficiente (a
        # autocorrelação é par, logo a PSD deveria ser real)
        threshold = 1e3
        psd_flat = self.psd.ravel()
        if np.iscomplexobj(self.psd) and np.min(np.abs(psd_flat.real)) < threshold * np.max(np.abs(psd_flat.imag)):
            print('imaginary part of PSD too big to be neglected ')
        else:
            self.psd = np.real(self.psd)
            if np.any(self.psd < 0):
                # para mapas pequenos a ESD pode ser negativa em alguns pontos
                warnings.warn('taking abs of PSD')
                self.psd[self.psd < 0] = 0

        # normaliza a PSD para que a energia do filtro seja 1
        s = np.sum(self.psd)
        beta = 4 * sizeX * sizeY / s
        self.psd = beta * self.psd

        # gera mapas gaussianos brancos no domínio da frequência
        self.generate_new_spectra()

    def generate_new_spectra(self):
        """Gera um novo espectro aleatório (novos valores de shadow fading
        correlacionados sem instanciar um novo objeto)."""
        sx, sy, nM = self.sizeX, self.sizeY, self.nMaps
        N = 4 * sx * sy

        # whiteGaussianMaps[:, :, nMaps] é o mapa comum usado para gerar a
        # correlação cruzada entre os mapas
        w = np.zeros((2 * sx, 2 * sy, nM + 1), dtype=complex)
        w[:, :sy + 1, :] = math.sqrt(N / 2) * (np.random.randn(2 * sx, sy + 1, nM + 1)
                                               + 1j * np.random.randn(2 * sx, sy + 1, nM + 1))
        w[0, 0, :] = math.sqrt(N) * np.random.randn(nM + 1)
        w[0, sy, :] = math.sqrt(N) * np.random.randn(nM + 1)
        w[sx, 0, :] = math.sqrt(N) * np.random.randn(nM + 1)
        w[sx, sy, :] = math.sqrt(N) * np.random.randn(nM + 1)
        w[sx + 1:, 0, :] = np.conj(w[sx - 1:0:-1, 0, :])
        w[sx + 1:, sy, :] = np.conj(w[sx - 1:0:-1, sy, :])
        w[0, sy + 1:, :] = np.conj(w[0, sy - 1:0:-1, :])
        w[1:, sy + 1:, :] = np.conj(w[:0:-1, sy - 1:0:-1, :])

        # correlaciona os mapas
        common = w[:, :, [nM] * nM]
        self.pathlossMapSpectra = self.stdDevSFV * (math.sqrt(self.mapCorr) * common
                                                    + math.sqrt(1 - self.mapCorr) * w[:, :, :nM]) \
            * np.sqrt(self.psd)[:, :, np.newaxis]

        # adiciona a média à parte constante do mapa
        # NOTE: como no Vienna, pathlossMapSpectra(1,1) indexa apenas o 1o mapa
        self.pathlossMapSpectra[0, 0, 0] = self.pathlossMapSpectra[0, 0, 0] + N * self.meanSFV

        self.isMapCalculated = np.zeros(nM, dtype=bool)

    def get_pathloss_map(self, iMap=None, *varargin):
        """Retorna o mapa completo de shadow fading correlacionado.

        input:
            iMap:     [1x1]int índice (0-based) do mapa; se None, calcula todos
            varargin: 'checkSymmetry' (apenas para depuração)
        output:
            sfm: [sizeX x sizeY] ou [sizeX x sizeY x nMaps]double
        """
        if iMap is not None and not (np.ndim(iMap) > 0 and np.size(iMap) == 0):
            if self.pathlossMaps is None:
                self.pathlossMaps = np.zeros((self.sizeX, self.sizeY, self.nMaps))
            if not self.isMapCalculated[iMap]:
                # espectro conjugado-simétrico -> resultado real (como o ifft2 do MATLAB)
                full_map = np.real(np.fft.ifft2(self.pathlossMapSpectra[:, :, iMap]))
                self.pathlossMaps[:, :, iMap] = full_map[:self.sizeX, :self.sizeY]
                self.isMapCalculated[iMap] = True

            # apenas para depuração
            for arg in varargin:
                if isinstance(arg, str) and arg == 'checkSymmetry':
                    M = 2 * self.sizeX
                    N = 2 * self.sizeY
                    S = self.pathlossMapSpectra[:, :, iMap]
                    for iX in range(M):
                        for iY in range(N):
                            # verifica a simetria conjugada
                            if S[iX, iY] != np.conj(S[(M - iX) % M, (N - iY) % N]):
                                print('no conjugate symmetry at x=%i, y=%i, iMap=%i' % (iX, iY, iMap))
            return self.pathlossMaps[:, :, iMap]
        else:
            sfm = np.zeros((self.sizeX, self.sizeY, self.nMaps))
            for i in range(self.nMaps):
                sfm[:, :, i] = self.get_pathloss_map(i, *varargin)
            return sfm

    def get_pathloss_point(self, x, y, iMap=None):
        """Valores de shadow fading correlacionados nos pontos P=(x(i), y(i)).

        Para pontos fora da grade quantizada é feita interpolação via zero padding
        (avaliação direta da série de Fourier).

        input:
            x:    [N]double coordenadas x em metros relativas à posição mais à esquerda da ROI
            y:    [N]double coordenadas y em metros
            iMap: [1x1]int índice (0-based) do mapa; se None, calcula para todos
        output:
            sfv: [N]double ou [N x nMaps]double
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim == 2 and x.shape[0] == 1:
            x = x.T
        if y.ndim == 2 and y.shape[0] == 1:
            y = y.T
        x2 = x.reshape(-1, 1) if x.ndim <= 1 else x
        y2 = y.reshape(-1, 1) if y.ndim <= 1 else y
        if x2.shape[0] != y2.shape[0] or x2.shape[1] != 1 or y2.shape[1] != 1:
            raise ValueError('The parameters x and y have to be vectors of same size\n'
                             '\tsize(x)=[%i,%i]\n\tsize(y)=[%i,%i]'
                             % (x2.shape[0], x2.shape[1], y2.shape[0], y2.shape[1]))
        x = x2[:, 0]
        y = y2[:, 0]

        if iMap is not None:
            sx, sy = self.sizeX, self.sizeY
            fx = np.concatenate((np.arange(0, sx + 1), np.arange(sx + 1, 2 * sx) - 2 * sx))
            fy = np.concatenate((np.arange(0, sy + 1), np.arange(sy + 1, 2 * sy) - 2 * sy))
            Wx = np.exp(1j * np.pi * np.outer(x / (self.resolution * sx), fx))
            Wy = np.exp(1j * np.pi * np.outer(y / (self.resolution * sy), fy))
            S = self.pathlossMapSpectra[:, :, iMap]
            d = np.sum((Wx @ S) * Wy, axis=1)
            return np.real(1 / (4 * sx * sy) * d + self.meanSFV)
        else:
            sfv = np.zeros((len(x), self.nMaps))
            for i in range(self.nMaps):
                sfv[:, i] = self.get_pathloss_point(x, y, i)
            return sfv

    def get_acf(self, x0=None, y0=None):
        """Correlação desejada do mapa com o ponto P=(x0, y0).

        x0, y0 seguem a convenção de pixel do Vienna (1..sizeX / 1..sizeY).
        Sem argumentos retorna a autocorrelação completa.
        """
        if x0 is not None and y0 is not None:
            acf = np.fft.fftshift(self.autocorrelation)
            sx, sy = self.sizeX, self.sizeY
            return acf[(sx - x0 + 1):(2 * sx - x0 + 1), (sy - y0 + 1):(2 * sy - y0 + 1)]
        return self.autocorrelation

    # ------------------------------------------------------------------ plots
    @staticmethod
    def _figure(fig=None):
        import matplotlib.pyplot as plt
        if fig is not None:
            return plt.figure(fig)
        return plt.figure()

    @staticmethod
    def _surf(ax, Z, X=None, Y=None):
        if X is None:
            X = np.arange(1, Z.shape[1] + 1)
        if Y is None:
            Y = np.arange(1, Z.shape[0] + 1)
        XX, YY = np.meshgrid(X, Y)
        return ax.plot_surface(XX, YY, Z, linewidth=0, edgecolor='none', cmap='viridis')

    def plot_esd(self, fig=None):
        f = self._figure(fig)
        ax = f.add_subplot(projection='3d')
        with np.errstate(divide='ignore'):
            self._surf(ax, np.log10(self.psd))

    def plot_acf(self, fig=None, x0=None, y0=None):
        """Plota a correlação do mapa com P=(x0,y0) (padrão: centro do mapa)."""
        f = self._figure(fig)
        ax = f.add_subplot(projection='3d')
        if x0 is not None and y0 is not None:
            self._surf(ax, self.get_acf(x0, y0))
        else:
            self._surf(ax, self.get_acf(self.sizeX // 2, self.sizeY // 2))

    def plot_map_spectra(self, nMap, fig=None):
        """nMap: índice 0-based do mapa."""
        f = self._figure(fig)
        ax1 = f.add_subplot(1, 2, 1)
        ax1.pcolormesh(np.real(self.pathlossMapSpectra[:, :, nMap]), shading='auto')  # view(0,90)
        ax2 = f.add_subplot(1, 2, 2)
        ax2.pcolormesh(np.imag(self.pathlossMapSpectra[:, :, nMap]), shading='auto')

    def _plot_single_map(self, ax, iMap, *varargin):
        xs = np.arange(1, self.sizeX + 1) * self.resolution
        ys = np.arange(1, self.sizeY + 1) * self.resolution
        mesh = ax.pcolormesh(xs, ys, self.get_pathloss_map(iMap, *varargin).T, shading='auto')  # view(0,90)
        ax.grid(True)
        ax.set_xlim(np.array([1, self.sizeX]) * self.resolution)
        ax.set_ylim(np.array([1, self.sizeY]) * self.resolution)
        ax.set_title('Shadow Fading Map')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        c = ax.figure.colorbar(mesh, ax=ax)
        c.set_label('Fading in dB')

    def plot_pathloss_map(self, iMap=None, fig=None, *varargin):
        """Plota o mapa ``iMap`` (0-based) ou todos os mapas em subplots."""
        f = self._figure(fig)
        if iMap is not None:
            self._plot_single_map(f.add_subplot(1, 1, 1), iMap, *varargin)
        else:
            m = math.ceil(math.sqrt(self.nMaps))
            n = math.ceil(self.nMaps / m)
            for i in range(self.nMaps):
                self._plot_single_map(f.add_subplot(n, m, i + 1), i, *varargin)
