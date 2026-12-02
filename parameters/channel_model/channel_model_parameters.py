"""Equivalente a parameters.channelModel.ChannelModelParameters (Vienna 5G SL Simulator)."""
import math
from types import SimpleNamespace

import numpy as np
import scipy.linalg

from .scenario import Scenario
from .link_state import LinkState

NaN = math.nan


def _sqrtm_real(R):
    """sqrtm do MATLAB: para matriz simétrica definida positiva o resultado é real."""
    S = scipy.linalg.sqrtm(np.asarray(R, dtype=float))
    return np.real_if_close(S)


class ChannelModelParameters:
    """Parâmetros de canal específicos de Quadriga e 3GPP TR 38.901.

    initial author: Armand Nabavi

    see also smallScaleFading.QuadrigaContainer, smallScaleFading.TR38901Container

    scenarioParameters: lista 3 x nScenarios (lista de listas) de structs
    (SimpleNamespace). Indexação 0-based:
        scenarioParameters[int(linkState) - 1][int(scenario) - 1]
    onde linkState é LinkState (LOS=1, NLOS=2, O2I=3) e scenario é Scenario.
    No MATLAB: scenarioParameters{linkState, uint32(scen)}.
    """

    def __init__(self):
        # Cenário, [1x1]parameters.channelModel.Scenario
        self.scenario = Scenario.UMi

        # usar configurações compatíveis com 3GPP e desabilitar features
        # exclusivas do Quadriga, [1x1]boolean
        self.enable3gppPreset = False

        # método de consistência espacial, []string
        self.spatialConsistencyMethod = 'filtering2D'

        # parâmetros dos cenários são definidos aqui
        nScenarios = 1  # de acordo com o número de cenários implementados
        scenarioParameters = [[None] * nScenarios for _ in range(3)]

        # ---------------- UMi LOS ----------------
        UMi_LOS = SimpleNamespace()
        UMi_LOS.name = 'UMi'  # necessário para gerar parâmetros ZSD/ZOD
        UMi_LOS.mu_DS_a = -0.24
        UMi_LOS.mu_DS_b = -7.14
        UMi_LOS.sigma_DS_a = 0
        UMi_LOS.sigma_DS_b = 0.38
        UMi_LOS.mu_ASD_a = -0.05
        UMi_LOS.mu_ASD_b = 1.21
        UMi_LOS.sigma_ASD_a = 0
        UMi_LOS.sigma_ASD_b = 0.41
        UMi_LOS.mu_ASA_a = -0.08
        UMi_LOS.mu_ASA_b = 1.73
        UMi_LOS.sigma_ASA_a = 0.014
        UMi_LOS.sigma_ASA_b = 0.28
        UMi_LOS.mu_ZSA_a = -0.1
        UMi_LOS.mu_ZSA_b = 0.73
        UMi_LOS.sigma_ZSA_a = -0.04
        UMi_LOS.sigma_ZSA_b = 0.34
        UMi_LOS.sigma_SF = 4
        UMi_LOS.mu_K = 9
        UMi_LOS.sigma_K = 5

        UMi_LOS.ASDvDS = 0.5
        UMi_LOS.ASAvDS = 0.8
        UMi_LOS.ASAvSF = -0.4
        UMi_LOS.ASDvSF = -0.5
        UMi_LOS.DSvSF = -0.4
        UMi_LOS.ASDvASA = 0.4
        UMi_LOS.ASDvK = -0.2
        UMi_LOS.ASAvK = -0.3
        UMi_LOS.DSvK = -0.7
        UMi_LOS.SFvK = 0.5
        UMi_LOS.ZSDvSF = 0
        UMi_LOS.ZSAvSF = 0
        UMi_LOS.ZSDvK = 0
        UMi_LOS.ZSAvK = 0
        UMi_LOS.ZSDvDS = 0
        UMi_LOS.ZSAvDS = 0.2
        UMi_LOS.ZSDvASD = 0.5
        UMi_LOS.ZSAvASD = 0.3
        UMi_LOS.ZSDvASA = 0
        UMi_LOS.ZSAvASA = 0
        UMi_LOS.ZSDvZSA = 0

        UMi_LOS.rtau = 3
        UMi_LOS.mu_XPR = 9
        UMi_LOS.sigma_XPR = 3
        UMi_LOS.N = 12
        UMi_LOS.M = 20

        UMi_LOS.cDS = 5
        UMi_LOS.cASD = 3
        UMi_LOS.cASA = 17
        UMi_LOS.cZSA = 7
        UMi_LOS.perClShadow = 3
        UMi_LOS.lambdaDS = 7
        UMi_LOS.lambdaASD = 8
        UMi_LOS.lambdaASA = 8
        UMi_LOS.lambdaSF = 10
        UMi_LOS.lambdaK = 15
        UMi_LOS.lambdaZSA = 12
        UMi_LOS.lambdaZSD = 12

        # monta a matriz de correlação cruzada dos LSPs
        a = UMi_LOS.ASDvDS
        b = UMi_LOS.ASAvDS
        c = UMi_LOS.ASAvSF
        d = UMi_LOS.ASDvSF
        e = UMi_LOS.DSvSF
        f = UMi_LOS.ASDvASA
        g = UMi_LOS.ASDvK
        h = UMi_LOS.ASAvK
        k = UMi_LOS.DSvK
        l = UMi_LOS.SFvK
        m = UMi_LOS.ZSDvSF
        n = UMi_LOS.ZSAvSF
        o = UMi_LOS.ZSDvK
        p = UMi_LOS.ZSAvK
        q = UMi_LOS.ZSDvDS
        r = UMi_LOS.ZSAvDS
        s = UMi_LOS.ZSDvASD
        t = UMi_LOS.ZSAvASD
        u = UMi_LOS.ZSDvASA
        v = UMi_LOS.ZSAvASA
        w = UMi_LOS.ZSDvZSA

        UMi_LOS.R = np.array([
            [1, l, e, d, c, m, n],
            [l, 1, k, g, h, o, p],
            [e, k, 1, a, b, q, r],
            [d, g, a, 1, f, s, t],
            [c, h, b, f, 1, u, v],
            [m, o, q, s, u, 1, w],
            [n, p, r, t, v, w, 1]], dtype=float)
        UMi_LOS.Rsqrt = _sqrtm_real(UMi_LOS.R)

        # ---------------- UMi NLOS ----------------
        UMi_NLOS = SimpleNamespace()
        UMi_NLOS.mu_DS_a = -0.24
        UMi_NLOS.mu_DS_b = -6.83
        UMi_NLOS.sigma_DS_a = 0.16
        UMi_NLOS.sigma_DS_b = 0.28
        UMi_NLOS.mu_ASD_a = -0.23
        UMi_NLOS.mu_ASD_b = 1.53
        UMi_NLOS.sigma_ASD_a = 0.11
        UMi_NLOS.sigma_ASD_b = 0.33
        UMi_NLOS.mu_ASA_a = -0.08
        UMi_NLOS.mu_ASA_b = 1.81
        UMi_NLOS.sigma_ASA_a = 0.05
        UMi_NLOS.sigma_ASA_b = 0.3
        UMi_NLOS.mu_ZSA_a = -0.04
        UMi_NLOS.mu_ZSA_b = 0.92
        UMi_NLOS.sigma_ZSA_a = -0.07
        UMi_NLOS.sigma_ZSA_b = 0.41
        UMi_NLOS.sigma_SF = 6
        UMi_NLOS.mu_K = NaN
        UMi_NLOS.sigma_K = NaN

        UMi_NLOS.ASDvDS = 0
        UMi_NLOS.ASAvDS = 0.4
        UMi_NLOS.ASAvSF = -0.4
        UMi_NLOS.ASDvSF = 0
        UMi_NLOS.DSvSF = -0.7
        UMi_NLOS.ASDvASA = 0
        UMi_NLOS.ASDvK = NaN
        UMi_NLOS.ASAvK = NaN
        UMi_NLOS.DSvK = NaN
        UMi_NLOS.SFvK = NaN
        UMi_NLOS.ZSDvSF = 0
        UMi_NLOS.ZSAvSF = 0
        UMi_NLOS.ZSDvK = NaN
        UMi_NLOS.ZSAvK = NaN
        UMi_NLOS.ZSDvDS = -0.5
        UMi_NLOS.ZSAvDS = 0
        UMi_NLOS.ZSDvASD = 0.5
        UMi_NLOS.ZSAvASD = 0.5
        UMi_NLOS.ZSDvASA = 0
        UMi_NLOS.ZSAvASA = 0.2
        UMi_NLOS.ZSDvZSA = 0

        UMi_NLOS.rtau = 2.1
        UMi_NLOS.mu_XPR = 8
        UMi_NLOS.sigma_XPR = 3
        UMi_NLOS.N = 19
        UMi_NLOS.M = 20

        UMi_NLOS.cDS = 11
        UMi_NLOS.cASD = 10
        UMi_NLOS.cASA = 22
        UMi_NLOS.cZSA = 7
        UMi_NLOS.perClShadow = 3
        UMi_NLOS.lambdaDS = 10
        UMi_NLOS.lambdaASD = 10
        UMi_NLOS.lambdaASA = 9
        UMi_NLOS.lambdaSF = 13
        UMi_NLOS.lambdaK = NaN
        UMi_NLOS.lambdaZSA = 10
        UMi_NLOS.lambdaZSD = 10

        # matriz de correlação cruzada (menor, pois não há fator K)
        a = UMi_NLOS.ASDvDS
        b = UMi_NLOS.ASAvDS
        c = UMi_NLOS.ASAvSF
        d = UMi_NLOS.ASDvSF
        e = UMi_NLOS.DSvSF
        f = UMi_NLOS.ASDvASA
        m = UMi_NLOS.ZSDvSF
        n = UMi_NLOS.ZSAvSF
        q = UMi_NLOS.ZSDvDS
        r = UMi_NLOS.ZSAvDS
        s = UMi_NLOS.ZSDvASD
        t = UMi_NLOS.ZSAvASD
        u = UMi_NLOS.ZSDvASA
        v = UMi_NLOS.ZSAvASA
        w = UMi_NLOS.ZSDvZSA

        UMi_NLOS.R = np.array([
            [1, e, d, c, m, n],
            [e, 1, a, b, q, r],
            [d, a, 1, f, s, t],
            [c, b, f, 1, u, v],
            [m, q, s, u, 1, w],
            [n, r, t, v, w, 1]], dtype=float)
        UMi_NLOS.Rsqrt = _sqrtm_real(UMi_NLOS.R)

        # ---------------- UMi O2I ----------------
        UMi_O2I = SimpleNamespace()
        UMi_O2I.mu_DS_a = 0
        UMi_O2I.mu_DS_b = -6.62
        UMi_O2I.sigma_DS_a = 0
        UMi_O2I.sigma_DS_b = 0.32
        UMi_O2I.mu_ASD_a = 0
        UMi_O2I.mu_ASD_b = 1.25
        UMi_O2I.sigma_ASD_a = 0
        UMi_O2I.sigma_ASD_b = 0.42
        UMi_O2I.mu_ASA_a = 0
        UMi_O2I.mu_ASA_b = 1.76
        UMi_O2I.sigma_ASA_a = 0
        UMi_O2I.sigma_ASA_b = 0.16
        UMi_O2I.mu_ZSA_a = 0
        UMi_O2I.mu_ZSA_b = 1.01
        UMi_O2I.sigma_ZSA_a = 0
        UMi_O2I.sigma_ZSA_b = 0.43
        UMi_O2I.sigma_SF = 7
        UMi_O2I.mu_K = NaN
        UMi_O2I.sigma_K = NaN

        UMi_O2I.ASDvDS = 0.4
        UMi_O2I.ASAvDS = 0.4
        UMi_O2I.ASAvSF = 0
        UMi_O2I.ASDvSF = 0.2
        UMi_O2I.DSvSF = -0.5
        UMi_O2I.ASDvASA = 0
        UMi_O2I.ASDvK = NaN
        UMi_O2I.ASAvK = NaN
        UMi_O2I.DSvK = NaN
        UMi_O2I.SFvK = NaN
        UMi_O2I.ZSDvSF = 0
        UMi_O2I.ZSAvSF = 0
        UMi_O2I.ZSDvK = NaN
        UMi_O2I.ZSAvK = NaN
        UMi_O2I.ZSDvDS = -0.6
        UMi_O2I.ZSAvDS = -0.2
        UMi_O2I.ZSDvASD = -0.2
        UMi_O2I.ZSAvASD = 0
        UMi_O2I.ZSDvASA = 0
        UMi_O2I.ZSAvASA = 0.5
        UMi_O2I.ZSDvZSA = 0.5

        UMi_O2I.rtau = 2.2
        UMi_O2I.mu_XPR = 9
        UMi_O2I.sigma_XPR = 5
        UMi_O2I.N = 12
        UMi_O2I.M = 20

        UMi_O2I.cDS = 11
        UMi_O2I.cASD = 5
        UMi_O2I.cASA = 8
        UMi_O2I.cZSA = 3
        UMi_O2I.perClShadow = 4
        UMi_O2I.lambdaDS = 10
        UMi_O2I.lambdaASD = 11
        UMi_O2I.lambdaASA = 17
        UMi_O2I.lambdaSF = 7
        UMi_O2I.lambdaK = NaN
        UMi_O2I.lambdaZSA = 25
        UMi_O2I.lambdaZSD = 25

        # matriz de correlação cruzada (menor, pois não há fator K)
        a = UMi_O2I.ASDvDS
        b = UMi_O2I.ASAvDS
        c = UMi_O2I.ASAvSF
        d = UMi_O2I.ASDvSF
        e = UMi_O2I.DSvSF
        f = UMi_O2I.ASDvASA
        m = UMi_O2I.ZSDvSF
        n = UMi_O2I.ZSAvSF
        q = UMi_O2I.ZSDvDS
        r = UMi_O2I.ZSAvDS
        s = UMi_O2I.ZSDvASD
        t = UMi_O2I.ZSAvASD
        u = UMi_O2I.ZSDvASA
        v = UMi_O2I.ZSAvASA
        w = UMi_O2I.ZSDvZSA

        UMi_O2I.R = np.array([
            [1, e, d, c, m, n],
            [e, 1, a, b, q, r],
            [d, a, 1, f, s, t],
            [c, b, f, 1, u, v],
            [m, q, s, u, 1, w],
            [n, r, t, v, w, 1]], dtype=float)
        UMi_O2I.Rsqrt = _sqrtm_real(UMi_O2I.R)

        # grava os parâmetros na lista; o valor numérico do enum é usado
        # como índice (convertido para 0-based). Primeiro índice: estado do
        # enlace (LOS, NLOS, O2I); segundo índice: cenário.
        scenarioIndex = int(Scenario.UMi) - 1  # 0-based
        scenarioParameters[int(LinkState.LOS) - 1][scenarioIndex] = UMi_LOS
        scenarioParameters[int(LinkState.NLOS) - 1][scenarioIndex] = UMi_NLOS
        scenarioParameters[int(LinkState.O2I) - 1][scenarioIndex] = UMi_O2I

        # SetAccess = immutable no MATLAB: só pode ser definido no construtor
        self._scenarioParameters = scenarioParameters

    @property
    def scenarioParameters(self):
        """Parâmetros de cenário do modelo de canal (3GPP TR38.901 V16.1.0 p.44ff).

        Somente leitura (immutable no MATLAB). Ver docstring da classe para a
        indexação.
        """
        return self._scenarioParameters
