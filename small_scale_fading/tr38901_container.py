"""Equivalente a smallScaleFading.TR38901Container (Vienna 5G SL Simulator).

Geração da matriz de canal com o modelo 3GPP TR 38.901.

Convenções do porte:
* Células MATLAB ``{1},{2},{3}`` (LOS, NLOS, O2I) viram listas Python com
  índices 0, 1, 2.
* ``linkState`` guarda os valores do Vienna (1 = LOS, 2 = NLOS, 3 = O2I);
  para indexar as listas usa-se ``linkState - 1``.
* Índices dos LSPs no 3o eixo são 0-based: LOS = [SF, K, DS, ASD, ASA, ZSD, ZSA],
  NLOS/O2I = [SF, DS, ASD, ASA, ZSD, ZSA].
* ``channel``: [nRX x nTXelements x nSlots x nFreqSamples x nUser x nBS];
  o usuário é indexado por ``Receiver.id`` (0-based).
"""
import copy
from types import SimpleNamespace

import numpy as np

from ._stubs import wrap_angle_to_180, wrap_angle_to_360
from ._utils import (acosd, as_list, cosd, flatten_antennas, get_scenario_params, getf,
                     mrand, mrandi, mrandn, mround, sind)
from .spatial_consistency import filtering_2d, no_spatial_consistency

# tabelas de escalonamento (TR 38.901 Tabelas 7.5-2 e 7.5-4)
_C_PHI_NLOS_TABLE = np.array([[4, 5, 8, 10, 11, 12, 14, 15, 16, 19, 20, 25],
                              [0.779, 0.860, 1.018, 1.090, 1.123, 1.146, 1.190, 1.211, 1.226, 1.273, 1.289, 1.358]])
_C_THETA_NLOS_TABLE = np.array([[8, 10, 11, 12, 15, 19, 20, 25],
                                [0.889, 0.957, 1.031, 1.104, 1.1088, 1.184, 1.178, 1.282]])
# deslocamentos dos raios (Tabela 7.5-3), cada valor duplicado com sinal alternado
_ALPHA_M = np.kron(np.array([0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844, 1.1481, 1.5195, 2.1551]),
                   np.array([1, -1]))


def _table_lookup(table, N):
    """table(2, table(1,:) == N) -- erro se N não estiver na tabela."""
    sel = table[1, table[0, :] == N]
    if sel.size == 0:
        # no MATLAB o resultado seria vazio e o cálculo falharia adiante
        raise ValueError('Number of clusters N = %s not supported by the scaling table.' % N)
    return float(sel[0])


def _antenna_class(ant):
    return type(ant).__name__


class TR38901Container:
    def __init__(self, chunkConfig, pathlossManager):
        """Define parâmetros do modelo e a geometria (layout) da rede."""
        self.bsAntennas = []
        self.bsPositions = np.zeros((3, 0))
        self.uePositions = np.zeros((3, 0))
        self.ueDirection = None
        self.distances3D = None
        self.distances2D = None
        self.distanceVectors = None
        self.linkState = None
        self.theta_arrival_LOS = None
        self.theta_departure_LOS = None
        self.phi_arrival_LOS = None
        self.phi_departure_LOS = None
        self.mu_ZSD = [None, None, None]
        self.sigma_ZSD = [None, None, None]
        self.muOffsetZOD = [None, None, None]
        self.largeScaleParameters = None
        self.P_Cl = [None, None, None]
        self.tau_Cl = [None, None, None]
        self.kappa = [None, None, None]
        self.phi_ray_AOA = [None, None, None]
        self.phi_ray_AOD = [None, None, None]
        self.theta_ray_ZOA = [None, None, None]
        self.theta_ray_ZOD = [None, None, None]
        self.channel = None
        self.channel_matrix = [None, None, None]
        self.fftSamplingInterval = None
        self.bandwidthHz = None
        self.centerFrequencyGHz = None
        self.subcarrierSpacing = None
        # protegidas
        self.sizeRbFreqHz = None
        self.nRBFreq = None
        self.nSubcarrierSlot = None
        self.nFFT = None
        self.fs = None

        self._create_layout(chunkConfig, pathlossManager)

    # ------------------------------------------------------------------
    def generate_large_scale_parameters(self, chunkConfig):
        """Passo 4 do TR 38.901: gera os LSPs."""
        params = chunkConfig.params
        nBS = len(self.bsAntennas)
        nUE = self.uePositions.shape[1]
        scenParams = get_scenario_params(params.channelModelParameters)
        sp = [lambda name, k=k: getf(scenParams[k], name) for k in range(3)]

        method = params.channelModelParameters.spatialConsistencyMethod
        if method == 'none':
            LSP = no_spatial_consistency(nBS, nUE)
        elif method == 'filtering2D':
            LSP = filtering_2d(self.bsPositions, self.uePositions, scenParams)
        else:
            raise ValueError('Method %s not implemented yet' % method)

        # aplica a matriz de correlação cruzada dos LSPs: x <- Rsqrt * x
        LSP.LOS = np.einsum('ij,abj->abi', np.asarray(sp[0]('Rsqrt'), dtype=float), LSP.LOS)
        LSP.NLOS = np.einsum('ij,abj->abi', np.asarray(sp[1]('Rsqrt'), dtype=float), LSP.NLOS)
        LSP.O2I = np.einsum('ij,abj->abi', np.asarray(sp[2]('Rsqrt'), dtype=float), LSP.O2I)

        fc6 = max(self.centerFrequencyGHz, 6)  # UMa: fc = 6 GHz abaixo de 6 GHz
        fc2 = max(self.centerFrequencyGHz, 2)  # UMi: fc = 2 GHz abaixo de 2 GHz
        name = sp[0]('name')
        if name == 'UMi':
            fc = fc2
        elif name == 'UMa':
            fc = fc6
        else:
            fc = self.centerFrequencyGHz
        lfc = 1 + np.log10(fc)

        def lin(k, p):
            return (sp[k]('sigma_%s_a' % p) * lfc + sp[k]('sigma_%s_b' % p),
                    sp[k]('mu_%s_a' % p) * lfc + sp[k]('mu_%s_b' % p))

        # SF
        LSP.LOS[:, :, 0] = sp[0]('sigma_SF') * LSP.LOS[:, :, 0]
        LSP.NLOS[:, :, 0] = sp[1]('sigma_SF') * LSP.NLOS[:, :, 0]
        LSP.O2I[:, :, 0] = sp[2]('sigma_SF') * LSP.O2I[:, :, 0]

        # K (só LOS)
        LSP.LOS[:, :, 1] = sp[0]('sigma_K') * LSP.LOS[:, :, 1] + sp[0]('mu_K')

        # DS, ASD, ASA (NLOS/O2I com índice 1 a menos por falta do K)
        for p, iL in (('DS', 2), ('ASD', 3), ('ASA', 4)):
            s, m = lin(0, p)
            LSP.LOS[:, :, iL] = s * LSP.LOS[:, :, iL] + m
            s, m = lin(1, p)
            LSP.NLOS[:, :, iL - 1] = s * LSP.NLOS[:, :, iL - 1] + m
            s, m = lin(2, p)
            LSP.O2I[:, :, iL - 1] = s * LSP.O2I[:, :, iL - 1] + m

        # ZSD (fiel ao Vienna: usa o valor aleatório da posição de ZSA)
        LSP.LOS[:, :, 5] = self.sigma_ZSD[0] * LSP.LOS[:, :, 6] + self.mu_ZSD[0]
        LSP.NLOS[:, :, 4] = self.sigma_ZSD[1] * LSP.NLOS[:, :, 5] + self.mu_ZSD[1]
        LSP.O2I[:, :, 4] = self.sigma_ZSD[2] * LSP.O2I[:, :, 5] + self.mu_ZSD[2]

        # ZSA (fiel ao Vienna: usa a posição de ZSD, já sobrescrita acima)
        s, m = lin(0, 'ZSA')
        LSP.LOS[:, :, 6] = s * LSP.LOS[:, :, 5] + m
        s, m = lin(1, 'ZSA')
        LSP.NLOS[:, :, 5] = s * LSP.NLOS[:, :, 4] + m
        s, m = lin(2, 'ZSA')
        LSP.O2I[:, :, 5] = s * LSP.O2I[:, :, 4] + m

        # logaritmo -> linear (DS, ASD, ASA, ZSD, ZSA)
        LSP.LOS[:, :, 2:7] = 10.0 ** LSP.LOS[:, :, 2:7]
        LSP.NLOS[:, :, 1:6] = 10.0 ** LSP.NLOS[:, :, 1:6]
        LSP.O2I[:, :, 1:6] = 10.0 ** LSP.O2I[:, :, 1:6]

        # limites: ASA, ASD <= 104; ZSA, ZSD <= 52 (min elemento a elemento)
        LSP.LOS[:, :, 3:5] = np.minimum(LSP.LOS[:, :, 3:5], 104)
        LSP.NLOS[:, :, 2:4] = np.minimum(LSP.NLOS[:, :, 2:4], 104)
        LSP.O2I[:, :, 2:4] = np.minimum(LSP.O2I[:, :, 2:4], 104)

        LSP.LOS[:, :, 5:7] = np.minimum(LSP.LOS[:, :, 5:7], 52)
        LSP.NLOS[:, :, 4:6] = np.minimum(LSP.NLOS[:, :, 4:6], 52)
        LSP.O2I[:, :, 4:6] = np.minimum(LSP.O2I[:, :, 4:6], 52)

        self.largeScaleParameters = LSP

    # ------------------------------------------------------------------
    def generate_small_scale_parameters(self, chunkConfig):
        """Passos 5-9 do TR 38.901."""
        params = chunkConfig.params
        nBS = len(self.bsAntennas)
        nUE = self.uePositions.shape[1]
        scenParams = get_scenario_params(params.channelModelParameters)
        LSP = self.largeScaleParameters

        # ---- passo 5: atrasos dos clusters
        N_LOS = int(getf(scenParams[0], 'N'))
        N_NLOS = int(getf(scenParams[1], 'N'))
        N_O2I = int(getf(scenParams[2], 'N'))

        rtau_LOS = getf(scenParams[0], 'rtau')
        rtau_NLOS = getf(scenParams[1], 'rtau')
        rtau_O2I = getf(scenParams[2], 'rtau')

        tau_dash_LOS = -rtau_LOS * LSP.LOS[:, :, 2:3] * np.log(mrand(nBS, nUE, N_LOS))
        tau_dash_NLOS = -rtau_NLOS * LSP.NLOS[:, :, 1:2] * np.log(mrand(nBS, nUE, N_NLOS))
        tau_dash_O2I = -rtau_O2I * LSP.O2I[:, :, 1:2] * np.log(mrand(nBS, nUE, N_O2I))

        tau_LOS = np.sort(tau_dash_LOS - np.min(tau_dash_LOS, axis=2, keepdims=True), axis=2)
        tau_NLOS = np.sort(tau_dash_NLOS - np.min(tau_dash_NLOS, axis=2, keepdims=True), axis=2)
        tau_O2I = np.sort(tau_dash_O2I - np.min(tau_dash_O2I, axis=2, keepdims=True), axis=2)

        # escala adicional no caso LOS
        K = LSP.LOS[:, :, 1]
        C_tau_LOS = 0.7705 - 0.0433 * K + 0.0002 * K ** 2 + 0.000017 * K ** 3
        tau_LOS_scaled = tau_LOS / C_tau_LOS[:, :, None]

        self.tau_Cl = [tau_LOS_scaled, tau_NLOS, tau_O2I]

        # ---- passo 6: potências dos clusters
        zeta_LOS = getf(scenParams[0], 'perClShadow') * mrandn(nBS, nUE, N_LOS)
        zeta_NLOS = getf(scenParams[1], 'perClShadow') * mrandn(nBS, nUE, N_NLOS)
        zeta_O2I = getf(scenParams[2], 'perClShadow') * mrandn(nBS, nUE, N_O2I)

        # usa explicitamente os atrasos NÃO escalados
        P_dash_LOS = np.exp(-tau_LOS * (rtau_LOS - 1) / (rtau_LOS * LSP.LOS[:, :, 2:3])) * 10.0 ** (-zeta_LOS / 10)
        P_dash_NLOS = np.exp(-tau_NLOS * (rtau_NLOS - 1) / (rtau_NLOS * LSP.NLOS[:, :, 1:2])) * 10.0 ** (-zeta_NLOS / 10)
        P_dash_O2I = np.exp(-tau_O2I * (rtau_O2I - 1) / (rtau_O2I * LSP.O2I[:, :, 1:2])) * 10.0 ** (-zeta_O2I / 10)

        P_LOS_final = P_dash_LOS / np.sum(P_dash_LOS, axis=2, keepdims=True)
        P_NLOS = P_dash_NLOS / np.sum(P_dash_NLOS, axis=2, keepdims=True)
        P_O2I = P_dash_O2I / np.sum(P_dash_O2I, axis=2, keepdims=True)

        # componente especular adicional no caso LOS
        K_lin = 10.0 ** (LSP.LOS[:, :, 1] / 10)
        P_LOS = (1 / (K_lin[:, :, None] + 1)) * P_dash_LOS / np.sum(P_dash_LOS, axis=2, keepdims=True)
        P_LOS[:, :, 0] = P_LOS[:, :, 0] + K_lin / (K_lin + 1)

        self.P_Cl = [P_LOS_final, P_NLOS, P_O2I]

        # ---- passo 7: ângulos de chegada/partida
        K_dB = LSP.LOS[:, :, 1]
        C_phi_LOS = _table_lookup(_C_PHI_NLOS_TABLE, N_LOS) * (1.1035 - 0.028 * K_dB - 0.002 * K_dB ** 2 + 0.0001 * K_dB ** 3)
        C_phi_NLOS = _table_lookup(_C_PHI_NLOS_TABLE, N_NLOS)
        C_phi_O2I = _table_lookup(_C_PHI_NLOS_TABLE, N_O2I)

        def lnP(P):
            return np.log(P / np.max(P, axis=2, keepdims=True))

        phi_dash_AOA_LOS = (2 * LSP.LOS[:, :, 4:5] / 1.4 * np.sqrt(-lnP(P_LOS))) / C_phi_LOS[:, :, None]
        phi_dash_AOA_NLOS = (2 * LSP.NLOS[:, :, 3:4] / 1.4 * np.sqrt(-lnP(P_NLOS))) / C_phi_NLOS
        phi_dash_AOA_O2I = (2 * LSP.O2I[:, :, 3:4] / 1.4 * np.sqrt(-lnP(P_O2I))) / C_phi_O2I

        phi_dash_AOD_LOS = (2 * LSP.LOS[:, :, 3:4] / 1.4 * np.sqrt(-lnP(P_LOS))) / C_phi_LOS[:, :, None]
        phi_dash_AOD_NLOS = (2 * LSP.NLOS[:, :, 2:3] / 1.4 * np.sqrt(-lnP(P_NLOS))) / C_phi_NLOS
        phi_dash_AOD_O2I = (2 * LSP.O2I[:, :, 2:3] / 1.4 * np.sqrt(-lnP(P_O2I))) / C_phi_O2I

        def sgn(shape):
            # 2*randi(2, size)-3: -1 ou +1 equiprováveis
            return 2 * mrandi(2, shape) - 3

        sL, sN, sO = P_LOS.shape, P_NLOS.shape, P_O2I.shape

        phi_AOA_LOS = sgn(sL) * phi_dash_AOA_LOS + mrandn(*sL) * (LSP.LOS[:, :, 4:5] / 7)
        phi_AOA_LOS = phi_AOA_LOS - (phi_AOA_LOS[:, :, 0] - self.phi_arrival_LOS)[:, :, None]
        # fiel ao Vienna: o ângulo LOS entra multiplicado pelo randn
        phi_AOA_NLOS = sgn(sN) * phi_dash_AOA_NLOS + mrandn(*sN) * (LSP.NLOS[:, :, 3] / 7 + self.phi_arrival_LOS)[:, :, None]
        # fiel ao Vienna: usa size(P_LOS) para o caso O2I
        phi_AOA_O2I = sgn(sL) * phi_dash_AOA_O2I + mrandn(*sL) * (LSP.O2I[:, :, 3] / 7 + self.phi_arrival_LOS)[:, :, None]

        phi_AOD_LOS = sgn(sL) * phi_dash_AOD_LOS + mrandn(*sL) * (LSP.LOS[:, :, 3:4] / 7)
        phi_AOD_LOS = phi_AOD_LOS - (phi_AOD_LOS[:, :, 0] - self.phi_departure_LOS)[:, :, None]
        phi_AOD_NLOS = sgn(sN) * phi_dash_AOD_NLOS + mrandn(*sN) * (LSP.NLOS[:, :, 2] / 7 + self.phi_departure_LOS)[:, :, None]
        phi_AOD_O2I = sgn(sO) * phi_dash_AOD_O2I + mrandn(*sO) * (LSP.O2I[:, :, 2] / 7 + self.phi_departure_LOS)[:, :, None]

        # raios dentro de cada cluster
        M_LOS = int(getf(scenParams[0], 'M'))
        M_NLOS = int(getf(scenParams[1], 'M'))
        M_O2I = int(getf(scenParams[2], 'M'))
        if any(m > 20 for m in (M_LOS, M_NLOS, M_O2I)):
            raise ValueError('The 3GPP TR38.901 standard only supports up to 20 rays per cluster')

        alpha_m = _ALPHA_M  # [20], somado no 4o eixo (exige M == 20, como no MATLAB)

        def rays(x, M, c):
            return np.repeat(x[:, :, :, None], M, axis=3) + c * alpha_m

        phi_ray_AOA_LOS = rays(phi_AOA_LOS, M_LOS, getf(scenParams[0], 'cASA'))
        phi_ray_AOA_NLOS = rays(phi_AOA_NLOS, M_NLOS, getf(scenParams[1], 'cASA'))
        phi_ray_AOA_O2I = rays(phi_AOA_O2I, M_O2I, getf(scenParams[2], 'cASA'))

        phi_ray_AOD_LOS = rays(phi_AOD_LOS, M_LOS, getf(scenParams[0], 'cASD'))
        phi_ray_AOD_NLOS = rays(phi_AOD_NLOS, M_NLOS, getf(scenParams[1], 'cASD'))
        phi_ray_AOD_O2I = rays(phi_AOD_O2I, M_O2I, getf(scenParams[2], 'cASD'))

        # azimutes em [-180, 180]
        self.phi_ray_AOA = [wrap_angle_to_180(phi_ray_AOA_LOS), wrap_angle_to_180(phi_ray_AOA_NLOS),
                            wrap_angle_to_180(phi_ray_AOA_O2I)]
        self.phi_ray_AOD = [wrap_angle_to_180(phi_ray_AOD_LOS), wrap_angle_to_180(phi_ray_AOD_NLOS),
                            wrap_angle_to_180(phi_ray_AOD_O2I)]

        # elevação
        C_theta_LOS = _table_lookup(_C_THETA_NLOS_TABLE, N_LOS) * (1.3086 + 0.0339 * K_dB - 0.0077 * K_dB ** 2 + 0.0002 * K_dB ** 3)
        C_theta_NLOS = _table_lookup(_C_THETA_NLOS_TABLE, N_NLOS)
        C_theta_O2I = _table_lookup(_C_THETA_NLOS_TABLE, N_O2I)

        theta_dash_ZOA_LOS = (LSP.LOS[:, :, 6:7] * lnP(P_LOS)) / C_theta_LOS[:, :, None]
        theta_dash_ZOA_NLOS = (LSP.NLOS[:, :, 5:6] * lnP(P_NLOS)) / C_theta_NLOS
        theta_dash_ZOA_O2I = (LSP.O2I[:, :, 5:6] * lnP(P_O2I)) / C_theta_O2I

        theta_dash_ZOD_LOS = (LSP.LOS[:, :, 5:6] * lnP(P_LOS)) / C_theta_LOS[:, :, None]
        theta_dash_ZOD_NLOS = (LSP.NLOS[:, :, 4:5] * lnP(P_NLOS)) / C_theta_NLOS
        theta_dash_ZOD_O2I = (LSP.O2I[:, :, 4:5] * lnP(P_O2I)) / C_theta_O2I

        # fiel ao Vienna: usa ASA (LOS índice 4 / NLOS,O2I índice 3) como desvio
        theta_ZOA_LOS = sgn(sL) * theta_dash_ZOA_LOS + mrandn(*sL) * (LSP.LOS[:, :, 4:5] / 7)
        theta_ZOA_LOS = theta_ZOA_LOS - (theta_ZOA_LOS[:, :, 0] - self.theta_arrival_LOS)[:, :, None]
        theta_ZOA_NLOS = sgn(sN) * theta_dash_ZOA_NLOS + mrandn(*sN) * (LSP.NLOS[:, :, 3] / 7 + self.theta_arrival_LOS)[:, :, None]
        theta_ZOA_O2I = sgn(sO) * theta_dash_ZOA_O2I + mrandn(*sO) * (LSP.O2I[:, :, 3] / 7 + 90)[:, :, None]  # especial O2I

        theta_ZOD_LOS = sgn(sL) * theta_dash_ZOD_LOS + mrandn(*sL) * (LSP.LOS[:, :, 4:5] / 7)
        theta_ZOD_LOS = theta_ZOD_LOS - (theta_ZOD_LOS[:, :, 0] - self.theta_departure_LOS - self.muOffsetZOD[0])[:, :, None]
        theta_ZOD_NLOS = sgn(sN) * theta_dash_ZOD_NLOS + mrandn(*sN) * (
            LSP.NLOS[:, :, 3] / 7 + self.theta_departure_LOS + self.muOffsetZOD[1])[:, :, None]
        theta_ZOD_O2I = sgn(sO) * theta_dash_ZOD_O2I + mrandn(*sO) * (
            LSP.O2I[:, :, 3] / 7 + self.theta_departure_LOS + self.muOffsetZOD[2])[:, :, None]

        theta_ray_ZOA_LOS = rays(theta_ZOA_LOS, M_LOS, getf(scenParams[0], 'cZSA'))
        theta_ray_ZOA_NLOS = rays(theta_ZOA_NLOS, M_NLOS, getf(scenParams[1], 'cZSA'))
        theta_ray_ZOA_O2I = rays(theta_ZOA_O2I, M_O2I, getf(scenParams[2], 'cZSA'))

        def rays_zod(x, M, mu):
            mu = np.broadcast_to(np.asarray(mu, dtype=float), (nBS, nUE))
            return (np.repeat(x[:, :, :, None], M, axis=3)
                    + 3 / 8 * 10.0 ** mu[:, :, None, None] * alpha_m)

        theta_ray_ZOD_LOS = rays_zod(theta_ZOD_LOS, M_LOS, self.mu_ZSD[0])
        theta_ray_ZOD_NLOS = rays_zod(theta_ZOD_NLOS, M_NLOS, self.mu_ZSD[1])
        theta_ray_ZOD_O2I = rays_zod(theta_ZOD_O2I, M_O2I, self.mu_ZSD[2])

        # zênites em [0, 180]: primeiro [0, 360], depois espelha [180, 360]
        def fold(t):
            t = wrap_angle_to_360(t)
            t = np.where(t >= 180, 360 - t, t)
            return t

        self.theta_ray_ZOA = [fold(theta_ray_ZOA_LOS), fold(theta_ray_ZOA_NLOS), fold(theta_ray_ZOA_O2I)]
        self.theta_ray_ZOD = [fold(theta_ray_ZOD_LOS), fold(theta_ray_ZOD_NLOS), fold(theta_ray_ZOD_O2I)]

        # passo 8: acoplamento aleatório dos raios (não implementado no Vienna)

        # ---- passo 9: razões de polarização cruzada (XPR)
        kappa = []
        for k, ref in enumerate((phi_ray_AOA_LOS, phi_ray_AOA_NLOS, phi_ray_AOA_O2I)):
            kappa.append(10.0 ** ((getf(scenParams[k], 'sigma_XPR') * mrandn(*ref.shape)
                                   + getf(scenParams[k], 'mu_XPR')) / 10))
        self.kappa = kappa

    # ------------------------------------------------------------------
    def generate_channel_coefficients(self, chunkConfig):
        """Passos 10 e 11 do TR 38.901: coeficientes de canal.

        Resultado em ``channel_matrix[k]``: [nBS x nUE x nTXelement x nRX x N x nSlots].
        """
        params = chunkConfig.params
        nBS = len(self.bsAntennas)
        nUE = self.uePositions.shape[1]
        scenParams = get_scenario_params(params.channelModelParameters)
        users = as_list(chunkConfig.userList)

        Ns = [int(getf(scenParams[k], 'N')) for k in range(3)]
        Ms = [int(getf(scenParams[k], 'M')) for k in range(3)]

        # passo 10: fases iniciais em [-180, 180] (graus) para as 4 combinações de polarização
        initPhases = [wrap_angle_to_180(360 * mrand(nBS, nUE, Ns[k], Ms[k], 4)) for k in range(3)]
        # NOTE: o Vienna usa exp(1i*initPhases) com as fases em GRAUS (fiel ao original)

        # vetores unitários esféricos [..., 3] (coordenadas no último eixo)
        def unit(theta, phi):
            return np.stack((sind(theta) * cosd(phi), sind(theta) * sind(phi), cosd(theta)), axis=-1)

        RX_unit = [unit(self.theta_ray_ZOA[k], self.phi_ray_AOA[k]) for k in range(3)]
        TX_unit = [unit(self.theta_ray_ZOD[k], self.phi_ray_AOD[k]) for k in range(3)]
        RX_unit_direct = unit(self.theta_arrival_LOS, self.phi_arrival_LOS)      # [nBS x nUE x 3]
        TX_unit_direct = unit(self.theta_departure_LOS, self.phi_departure_LOS)  # [nBS x nUE x 3]

        # componente Doppler
        ueSpeed = np.array([float(u.speed) for u in users])
        lam = 299792458 / (self.centerFrequencyGHz * 1e9)

        dopplerFrequency = []
        for k in range(3):
            eff = ueSpeed[None, :, None, None] * np.einsum('xb,abnmx->abnm', self.ueDirection, RX_unit[k])
            dopplerFrequency.append(eff / lam)
        effectiveUeSpeed_direct = ueSpeed[None, :] * np.einsum('xb,abx->ab', self.ueDirection, RX_unit_direct)
        dopplerFrequency_direct = effectiveUeSpeed_direct / lam

        azimuth_deg = np.rad2deg(np.array([float(a.azimuth) for a in self.bsAntennas]))
        elevation_deg = np.rad2deg(np.array([float(a.elevation) for a in self.bsAntennas]))

        def gcs_to_lcs(theta_ZOD, phi_AOD):
            bearing = azimuth_deg[:, None, None, None]
            downtilt = elevation_deg[:, None, None, None]
            slant = np.zeros_like(downtilt)  # assumido zero
            dphi = phi_AOD - bearing
            psi = np.angle(sind(slant) * cosd(theta_ZOD) * sind(dphi)
                           + cosd(slant) * (cosd(downtilt) * sind(theta_ZOD) - sind(downtilt) * cosd(theta_ZOD) * cosd(dphi))
                           + 1j * (sind(slant) * cosd(dphi) + sind(downtilt) * cosd(slant) * sind(dphi)))
            psi = np.rad2deg(psi)
            theta_g = acosd(cosd(downtilt) * cosd(slant) * cosd(theta_ZOD)
                            + (sind(downtilt) * cosd(slant) * cosd(dphi) - sind(slant) * sind(dphi)) * sind(theta_ZOD))
            phi_g = np.angle((cosd(downtilt) * sind(theta_ZOD) * cosd(dphi) - sind(downtilt) * cosd(theta_ZOD))
                             + 1j * (cosd(downtilt) * sind(slant) * cosd(theta_ZOD)
                                     + (sind(downtilt) * sind(slant) * cosd(dphi) + cosd(slant) * sind(dphi)) * sind(theta_ZOD)))
            phi_g = wrap_angle_to_180(np.rad2deg(phi_g))
            return psi, theta_g, phi_g

        psi_angle, theta_global, phi_global = [], [], []
        for k in range(3):
            p, t, f = gcs_to_lcs(self.theta_ray_ZOD[k], self.phi_ray_AOD[k])
            psi_angle.append(p)
            theta_global.append(t)
            phi_global.append(f)

        # enlace direto -- fiel ao Vienna, incluindo o parêntese deslocado em
        # angle(...): apenas o 1o termo fica dentro de angle(), o restante é
        # somado fora, o que torna psi_angle_direct complexo quando há downtilt.
        bearing = azimuth_deg[:, None]
        downtilt = elevation_deg[:, None]
        slant = np.zeros_like(downtilt)
        dphi = self.phi_departure_LOS - bearing
        th = self.theta_departure_LOS
        psi_angle_direct = (np.angle(sind(slant) * cosd(th)) * sind(dphi)
                            + cosd(slant) * (cosd(downtilt) * sind(th) - sind(downtilt) * cosd(th) * cosd(dphi))
                            + 1j * (sind(slant) * cosd(dphi) + sind(downtilt) * cosd(slant) * sind(dphi)))
        psi_angle_direct = psi_angle_direct * 180 / np.pi  # rad2deg (aceita complexo)
        if np.all(np.imag(psi_angle_direct) == 0):
            psi_angle_direct = np.real(psi_angle_direct)  # MATLAB descarta parte imaginária nula

        G_TX_direct = np.ones((nBS, nUE))

        # ganhos das antenas
        antClass = _antenna_class(self.bsAntennas[0])
        G_TX = []
        if antClass == 'AntennaArray':
            for k in range(3):
                G = np.zeros((nBS, nUE, Ns[k], Ms[k]))
                for ii, ant in enumerate(self.bsAntennas):
                    theta3dB = ant.theta3dB
                    phi3dB = ant.phi3dB
                    maxAttenuation = ant.maxAttenuation
                    gaindBmax = ant.gaindBmax
                    for jj in range(nUE):
                        # ganho do enlace direto calculado em outro ponto do simulador
                        # (MATLAB: gain(user, 1, 1) -> slot e segmento 0-based)
                        gain_direct = float(np.ravel(ant.gain([users[jj]], 0, 0))[0])
                        Av = -np.minimum(12 * ((theta_global[k][ii, jj] - 90) / theta3dB) ** 2, maxAttenuation)
                        Ah = -np.minimum(12 * (phi_global[k][ii, jj] / phi3dB) ** 2, maxAttenuation)
                        gaindB = -np.minimum(-(Av + Ah), maxAttenuation) + gaindBmax
                        # remove o ganho direto para não contá-lo duas vezes
                        G[ii, jj] = 10.0 ** ((gaindB - gain_direct) / 10)
                G_TX.append(G)
        elif antClass == 'Omnidirectional':
            G_TX = [np.ones((nBS, nUE, Ns[k], Ms[k])) for k in range(3)]
        else:
            raise ValueError('This model does not support antenna type %s' % antClass)

        slant_angle = 0  # polarização vertical

        F_TX_theta_global, F_TX_phi_global = [], []
        for k in range(3):
            F_th = np.sqrt(G_TX[k]) * cosd(slant_angle)
            F_ph = np.sqrt(G_TX[k]) * sind(slant_angle)
            F_TX_theta_global.append(F_th * cosd(psi_angle[k]) - F_ph * sind(psi_angle[k]))
            F_TX_phi_global.append(F_th * sind(psi_angle[k]) + F_ph * cosd(psi_angle[k]))
        F_TX_theta_direct = np.sqrt(G_TX_direct) * cosd(slant_angle)
        F_TX_phi_direct = np.sqrt(G_TX_direct) * sind(slant_angle)
        F_TX_theta_global_direct = F_TX_theta_direct * cosd(psi_angle_direct) - F_TX_phi_direct * sind(psi_angle_direct)

        # posições relativas dos elementos
        nTXelement = int(self.bsAntennas[0].nTXelements)
        nRX = int(users[0].nRX)
        relative_element_positions = np.zeros((3, nTXelement))
        a0 = self.bsAntennas[0]
        if antClass == 'AntennaArray':
            nV, nH, nPV, nPH = int(a0.nV), int(a0.nH), int(a0.nPV), int(a0.nPH)
            dV, dH, dPV, dPH = a0.dV, a0.dH, a0.dPV, a0.dPH
            element_deltaX = np.tile(np.arange(nH) * dH, nPH) + np.repeat(np.arange(nPH), nH) * dPH
            element_deltaZ = np.tile(np.arange(nV) * dV, nPV) + np.repeat(np.arange(nPV), nV) * dPV
            relative_element_positions[0, :] = np.tile(element_deltaX, nV * nPV)
            relative_element_positions[2, :] = np.repeat(element_deltaZ, nH * nPH)
            relative_element_positions = lam * relative_element_positions  # em múltiplos de lambda
        else:  # Omnidirectional
            element_deltaZ = np.arange(nTXelement) * 1 / 2  # ULA vertical com espaçamento lambda/2
            relative_element_positions[2, :] = element_deltaZ * lam

        # rotação do array em azimute e elevação
        TX_element_position_vector = np.zeros((nBS, 3, nTXelement))
        TX_alpha = np.array([float(a.azimuth) for a in self.bsAntennas])
        TX_beta = np.array([float(a.elevation) for a in self.bsAntennas])
        for ii in range(nBS):
            ca, sa = np.cos(TX_alpha[ii]), np.sin(TX_alpha[ii])
            cb, sb = np.cos(TX_beta[ii]), np.sin(TX_beta[ii])
            R_alpha = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            R_beta = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
            TX_element_position_vector[ii, :, :] = R_alpha @ R_beta @ relative_element_positions
        # array RX sempre vertical (fiel ao Vienna: dimensionado por nTXelement)
        RX_element_position_vector = np.vstack((np.zeros(nTXelement), np.zeros(nTXelement),
                                                np.arange(nTXelement) * lam / 2))

        # vetor de tempo dos slots deste chunk
        nSlots = int(params.time.slotsPerChunk)
        tSlot = params.time.slotDuration
        timeVector = np.arange(nSlots) * tSlot

        # ---- raio direto: sem polarização cruzada nem fases iniciais
        # fiel ao Vienna: F + F .* exp(rx) .* exp(tx) (precedência do original)
        rxph_d = np.exp(1j * 2 * np.pi * np.einsum('abx,xl->abl', RX_unit_direct, RX_element_position_vector[:, :nRX]) / lam)
        txph_d = np.exp(1j * 2 * np.pi * np.einsum('abx,axk->abk', TX_unit_direct, TX_element_position_vector) / lam)
        Fd = F_TX_theta_global_direct[:, :, None, None]
        base_d = Fd + Fd * rxph_d[:, :, None, :] * txph_d[:, :, :, None]          # [nBS x nUE x nTX x nRX]
        dop_d = np.exp(1j * 2 * np.pi * dopplerFrequency_direct[:, :, None] * timeVector)  # [nBS x nUE x nSlots]
        channel_matrix_direct = base_d[..., None] * dop_d[:, :, None, None, :]   # [nBS x nUE x nTX x nRX x nSlots]

        # ---- clusters
        channel_matrix = []
        for k in range(3):
            N, M = Ns[k], Ms[k]
            cm = np.zeros((nBS, nUE, nTXelement, nRX, N, nSlots), dtype=complex)
            ph = initPhases[k]
            Fth = F_TX_theta_global[k]
            Fph = F_TX_phi_global[k]
            kap = self.kappa[k]
            P = self.P_Cl[k]
            for ii in range(nBS):
                for jj in range(nUE):
                    A1 = np.exp(1j * ph[ii, jj, :, :, 0]) * Fth[ii, jj]
                    A2 = np.sqrt(kap[ii, jj]) ** (-1) * np.exp(1j * ph[ii, jj, :, :, 1]) * Fph[ii, jj]
                    A3 = np.sqrt(kap[ii, jj]) ** (-1) * np.exp(1j * ph[ii, jj, :, :, 2]) * Fth[ii, jj]
                    A4 = np.exp(1j * ph[ii, jj, :, :, 3]) * Fth[ii, jj]
                    # [N x M x nRX] e [N x M x nTX]
                    rxph = np.exp(1j * 2 * np.pi * (RX_unit[k][ii, jj] @ RX_element_position_vector[:, :nRX]) / lam)
                    txph = np.exp(1j * 2 * np.pi * (TX_unit[k][ii, jj] @ TX_element_position_vector[ii]) / lam)
                    # fiel ao Vienna: sqrt(P/M) multiplica apenas o 1o termo e
                    # os fatores de posição apenas o 4o termo
                    base = np.sqrt(P[ii, jj, :] / M)[:, None] * A1 + A2 + A3              # [N x M]
                    term = (base[None, None]
                            + A4[None, None] * np.moveaxis(rxph, 2, 0)[None] * np.moveaxis(txph, 2, 0)[:, None])  # [nTX x nRX x N x M]
                    dop = np.exp(1j * 2 * np.pi * dopplerFrequency[k][ii, jj][:, :, None] * timeVector)  # [N x M x nSlots]
                    cm[ii, jj] = np.einsum('klnm,nmt->klnt', term, dop)
            channel_matrix.append(cm)

        # LOS: escalonamento com fator K
        K_lin = 10.0 ** (self.largeScaleParameters.LOS[:, :, 1] / 10)
        cmL = channel_matrix[0]
        for ii in range(nBS):
            for jj in range(nUE):
                cmL[ii, jj] = np.sqrt(1 / K_lin[ii, jj]) * cmL[ii, jj]
                cmL[ii, jj, :, :, 0, :] = (cmL[ii, jj, :, :, 0, :]
                                           + np.sqrt(K_lin[ii, jj] / (K_lin[ii, jj] + 1)) * channel_matrix_direct[ii, jj])

        self.channel_matrix = channel_matrix

    # ------------------------------------------------------------------
    def calculate_channel_matrix(self, chunkConfig):
        self.generate_large_scale_parameters(chunkConfig)
        self.generate_small_scale_parameters(chunkConfig)
        self.generate_channel_coefficients(chunkConfig)

        nBS = len(self.bsAntennas)
        nUE = self.uePositions.shape[1]

        self.channel = None
        for ii in range(nBS):
            for jj in range(nUE):
                ls = int(self.linkState[ii, jj]) - 1  # 1/2/3 -> 0/1/2
                # [nTXelement x nRX x N x nSlots]
                temp_user_channel_matrix = self.channel_matrix[ls][ii, jj]
                temp_delays = mround(np.ravel(self.tau_Cl[ls][ii, jj, :]) * self.fs).astype(int)
                nTX_, nRX_, _, nSl = temp_user_channel_matrix.shape
                nTapsOut = int(np.max(temp_delays)) + 1

                channel_out = np.zeros((nTX_, nRX_, nTapsOut, nSl), dtype=complex)
                for tap_i in range(nTapsOut):
                    tap_positions = np.nonzero(temp_delays == tap_i)[0]
                    if tap_positions.size > 0:
                        channel_out[:, :, tap_i, :] = np.sum(temp_user_channel_matrix[:, :, tap_positions, :], axis=2)
                # -> [nRX x nTX x nSlots x nTaps] e insere singleton -> [nRX x nTX x 1 x nSlots x nTaps]
                channel_out = np.transpose(channel_out, (1, 0, 3, 2))[:, :, None, :, :]

                channel_out_Rb = self._get_Rb_trace(channel_out)
                out = channel_out_Rb[:, :, 0, :, :]  # [nRX x nTX x nSlots x nFreq]
                if self.channel is None:
                    self.channel = np.zeros(out.shape + (nUE, nBS), dtype=complex)
                self.channel[:, :, :, :, jj, ii] = out

    def get_channel_for_all_antennas(self, Receiver, Transmitters, iSlot):
        """Canais de todos os enlaces para o LQM.

        input:
            iSlot: índice do slot no chunk (0-based)
        output:
            lista [nAnt] de SimpleNamespace(H=[nRX x nTXelements x 1 x nFreqSamples])
        """
        Transmitters = as_list(Transmitters)
        return [SimpleNamespace(H=self.channel[:, :, iSlot:iSlot + 1, :, Receiver.id, iTransmitter])
                for iTransmitter in range(len(Transmitters))]

    # ------------------------------------------------------------------
    def _create_layout(self, chunkConfig, pathlossManager):
        params = chunkConfig.params
        scenParams = get_scenario_params(params.channelModelParameters)

        self.centerFrequencyGHz = params.carrierDL.centerFrequencyGHz
        self.bandwidthHz = params.transmissionParameters.DL.bandwidthHz

        # numerologia das BSs (assume numerologia única)
        tempBsAntennaList = flatten_antennas(chunkConfig.baseStationList)
        numerology = np.unique([a.numerology for a in tempBsAntennaList])
        rg = params.transmissionParameters.DL.resourceGrid
        num0 = int(numerology[0])
        self.subcarrierSpacing = rg.subcarrierSpacingHz(num0)
        self.nSubcarrierSlot = int(round(rg.nSubcarrierSlot(num0)))
        self.sizeRbFreqHz = rg.sizeRbFreqHz
        self.nRBFreq = rg.nRBFreq
        self.fftSamplingInterval = int(round(rg.nSubcarrierRb(num0) / params.smallScaleParameters.nSampleRbFreq))

        self._set_properties()

        # estações base (assume uma antena por BS)
        bsList = as_list(chunkConfig.baseStationList)
        tx_positions = np.zeros((3, len(bsList)))
        tx_antennas = []
        for bb, bs in enumerate(bsList):
            temp_antenna = as_list(bs.antennaList)[0]
            tx_antennas.append(temp_antenna.copy() if hasattr(temp_antenna, 'copy') else copy.copy(temp_antenna))
            tx_positions[:, bb] = np.asarray(temp_antenna.positionList)[:, 0]

        # usuários
        users = as_list(chunkConfig.userList)
        rx_positions = np.zeros((3, len(users)))
        rx_direction = np.zeros((3, len(users)))
        for uu, user in enumerate(users):
            pl = np.asarray(user.positionList, dtype=float)
            rx_positions[:, uu] = pl[:, 0]  # posição inicial (usuários quase estáticos)
            temp_rx_direction = pl[:, 1] - pl[:, 0]  # direção inicial (Doppler)
            nrm = np.linalg.norm(temp_rx_direction, 2)
            if nrm > 0:
                temp_rx_direction = temp_rx_direction / nrm
            rx_direction[:, uu] = temp_rx_direction

        self.bsPositions = tx_positions
        self.bsAntennas = tx_antennas
        self.uePositions = rx_positions
        self.ueDirection = rx_direction

        # matrizes de distância [nBS x nUE]
        DeltaX = self.uePositions[0, None, :] - self.bsPositions[0, :, None]
        DeltaY = self.uePositions[1, None, :] - self.bsPositions[1, :, None]
        DeltaZ = self.uePositions[2, None, :] - self.bsPositions[2, :, None]

        self.distances3D = np.sqrt(DeltaX ** 2 + DeltaY ** 2 + DeltaZ ** 2)
        self.distances2D = np.sqrt(DeltaX ** 2 + DeltaY ** 2)

        # ângulos LOS iniciais (graus)
        self.theta_arrival_LOS = acosd(-DeltaZ / self.distances3D)
        self.theta_departure_LOS = 180 - self.theta_arrival_LOS
        self.phi_departure_LOS = np.rad2deg(np.arctan2(DeltaY, DeltaX))
        self.phi_arrival_LOS = np.rad2deg(np.arctan2(-DeltaY, -DeltaX))

        self.distanceVectors = np.stack((DeltaX, DeltaY, DeltaZ), axis=2)  # nBS x nUE x 3

        # estado do enlace (LOS, NLOS, O2I) -- lógica idêntica ao Vienna
        nBS = len(self.bsAntennas)
        isIndoor = np.asarray(pathlossManager.isIndoor)
        isIndoor = isIndoor.reshape(isIndoor.shape[0], -1)[:, 0]
        ueIsIndoor = np.tile(isIndoor[None, :].astype(float), (nBS, 1))
        isLos = np.asarray(pathlossManager.isLos, dtype=float)
        if isLos.ndim > 2:
            isLos = isLos.reshape(isLos.shape[0], isLos.shape[1])  # MATLAB ' exige 2D (nSegment == 1)
        ueIsLos = isLos.T

        ind_LOS = (ueIsIndoor == 2) & (ueIsLos == 1)
        ind_NLOS = (ueIsIndoor == 2) & (ueIsLos == 2)
        ind_O2I = (ueIsIndoor == 1)
        linkstate = np.zeros((nBS, ueIsIndoor.shape[1]), dtype=int)  # 0 = não classificado (no MATLAB ficaria complexo)
        linkstate[ind_LOS] = 1
        linkstate[ind_NLOS] = 2
        linkstate[ind_O2I] = 3
        self.linkState = linkstate

        # ZSD/ZOD (dependentes do cenário)
        name = getf(scenParams[0], 'name')
        hUT = np.tile(self.uePositions[2, None, :], (self.distances2D.shape[0], 1))
        if name == 'UMa':
            mu_ZSD_LOS = -2.1 * (self.distances2D / 1000) - 0.01 * (hUT - 1.5) + 0.75
            mu_ZSD_LOS = np.maximum(mu_ZSD_LOS, -0.5)
            mu_ZSD_NLOS = -2.1 * (self.distances2D / 1000) - 0.01 * (hUT - 1.5) + 0.9
            mu_ZSD_NLOS = np.maximum(mu_ZSD_NLOS, -0.5)
            mu_ZSD_O2I = mu_ZSD_NLOS  # O2I tratado como NLOS

            sigma_ZSD_LOS = 0.40
            sigma_ZSD_NLOS = 0.49
            sigma_ZSD_O2I = sigma_ZSD_NLOS

            fc6 = max(self.centerFrequencyGHz, 6)
            muOffsetZOD_LOS = 0
            a = 0.208 * np.log10(fc6) - 0.782
            b = 25
            c = -0.13 * np.log10(fc6) + 2.03
            e = 7.66 * np.log10(fc6) - 5.96
            muOffsetZOD_NLOS = e - 10.0 ** (a * np.log10(np.maximum(self.distances2D, b)) + c - 0.07 * (hUT - 1.5))
            muOffsetZOD_O2I = muOffsetZOD_NLOS

        elif name == 'UMi':
            mu_ZSD_LOS = -14.8 * (self.distances2D / 1000) + 0.01 * np.abs(DeltaZ) + 0.83
            mu_ZSD_LOS = np.maximum(mu_ZSD_LOS, -0.21)
            mu_ZSD_NLOS = -3.1 * (self.distances2D / 1000) + 0.01 * np.maximum(DeltaZ, 0) + 0.83
            mu_ZSD_NLOS = np.maximum(mu_ZSD_NLOS, -0.5)
            mu_ZSD_O2I = mu_ZSD_NLOS

            sigma_ZSD_LOS = 0.35
            sigma_ZSD_NLOS = 0.35
            sigma_ZSD_O2I = sigma_ZSD_NLOS

            muOffsetZOD_LOS = 0
            # fiel ao Vienna: o "+3.3" está DENTRO do log10 (parêntese do original)
            muOffsetZOD_NLOS = -10.0 ** (-1.5 * np.log10(np.maximum(self.distances2D, 10) + 3.3))
            muOffsetZOD_O2I = muOffsetZOD_NLOS
        else:
            # no MATLAB as variáveis ficariam indefinidas -> erro
            raise ValueError('ZSD/ZOD parameters not defined for scenario %s' % name)

        self.mu_ZSD = [mu_ZSD_LOS, mu_ZSD_NLOS, mu_ZSD_O2I]
        self.sigma_ZSD = [sigma_ZSD_LOS, sigma_ZSD_NLOS, sigma_ZSD_O2I]
        self.muOffsetZOD = [muOffsetZOD_LOS, muOffsetZOD_NLOS, muOffsetZOD_O2I]

    def _set_properties(self):
        """Define nFFT e fs a partir de bandwidthHz, subcarrierSpacing e nSubcarrierSlot."""
        if self.bandwidthHz == 15e6:
            if self.subcarrierSpacing == 15e3:
                self.nFFT = 1536
            elif self.subcarrierSpacing == 7.5e3:
                self.nFFT = 1536 * 2
        else:
            self.nFFT = int(2 ** np.ceil(np.log2(self.nSubcarrierSlot)))
        self.fs = self.subcarrierSpacing * self.nFFT

    def _get_Rb_trace(self, channel):
        """FFT no eixo 4 (atrasos), remoção da banda de guarda e subamostragem.

        input:  [nRX x nTX x nTime x nSlots x nTaps]
        output: [nRX x nTX x nTime x nSlots x nSubcarrierSlot/fftSamplingInterval]
        """
        HfftLarge = np.fft.fft(channel, n=self.nFFT, axis=4)
        half = self.nSubcarrierSlot // 2
        idx = np.concatenate((np.arange(self.nFFT - half, self.nFFT), np.arange(1, half + 1)))
        Hfft = HfftLarge[:, :, :, :, idx]
        return Hfft[:, :, :, :, ::self.fftSamplingInterval]
