"""Equivalente a scheduler.QoSAwareScheduler (Vienna 5G SL Simulator).

Escalona usuários com base em restrições de QoS (throughput, latência e
confiabilidade) definidas pelos modelos de tráfego, ponderando o throughput
estimado de cada usuário em cada RB por fatores de prioridade de latência e
confiabilidade. Impõe fairness moderada (índice de Jain) entre usuários
full-buffer.

O Vienna resolve o problema inteiro-binário com CVX. Aqui o problema é
resolvido com ``scipy.optimize.milp`` e a restrição cônica de fairness
(SOC: sqrt(J*n)*||A b|| <= f^T b) é imposta por planos de corte de Kelley
(outer approximation), que é exato para variáveis binárias (convergência
finita). Ver ``_solve_allocation``.
"""
from __future__ import annotations

import warnings

import numpy as np

from ._utils import find_f, mask_set
from .scheduler import Scheduler


class QoSAwareScheduler(Scheduler):
    """Escalonador ciente de QoS."""

    # número máximo de iterações de planos de corte para a restrição de fairness
    maxCuttingPlaneIterations = 100

    def __init__(self, params, attachedBS, sinrAverager):
        super().__init__(params, attachedBS, sinrAverager, 1)

        self.latencyBase = params.schedulerParameters.qasLatencyBase
        self.reliabilityBase = params.schedulerParameters.qasReliabilityBase
        self.desiredFairness = params.schedulerParameters.qasDesiredFairness
        # [nAttachedUsers] usa CQI mais robusto neste slot
        self.useRoubstCQI = np.zeros(0, dtype=bool)

        # MATLAB: params.userParameters(keys{end}).indices(end) (último índice
        # da última chave, ordem alfabética do containers.Map). Aqui: maior
        # índice 0-based + 1 entre todos os grupos de usuários.
        nUserTotal = 0
        for up in params.userParameters.values():
            idx = np.atleast_1d(getattr(up, 'indices', []))
            if idx.size:
                nUserTotal = max(nUserTotal, int(np.max(idx)) + 1)
        # buffer de BLER [nUsers] (indexado pelo ID 0-based)
        self.blerBuffer = 0.1 * np.ones(nUserTotal)

    def schedule_dl(self, currentTime, *_):
        """Atribui RBs aos usuários ativos com base nos parâmetros de QoS."""
        for iAntenna in self.attachedBS.antennaList:
            iAntenna.baseStationScheduling.reset(iAntenna.nTX)

        if len(self.attachedUsers) > 0:
            nAttachedUEs = len(self.attachedUsers)
            self.useRoubstCQI = np.zeros(nAttachedUEs, dtype=bool)

            # índice de Jain desejado
            J = self.desiredFairness

            activeUsers = self.get_active_users()
            if len(activeUsers) > 0:
                nActiveUsers = len(activeUsers)
                rg = self.transmissionParameters.DL.resourceGrid
                nRBs = rg.nRBFreq * rg.nRBTime

                # parâmetros de latência e confiabilidade
                reliabilityParam = self.get_reliability_param(activeUsers, nActiveUsers)
                latencyParam = self.get_latency_param(currentTime, activeUsers)
                tuningParam = reliabilityParam * latencyParam        # [nActive x 1]

                # throughput estimado por RB [nActive x nRBs]
                estimatedThroughput = self.get_estimated_throughput(activeUsers, currentTime)

                bufferedBits = self.get_stored_bits(activeUsers)

                b = self._solve_allocation(tuningParam, estimatedThroughput, bufferedBits, J,
                                           nActiveUsers, nRBs)

                # alocação: b ordenado (usuário mais rápido, RB mais lento)
                rbAllocationPerUE = b.reshape((nActiveUsers, nRBs), order='F')
                scheduledUsersIndices = np.argmax(rbAllocationPerUE, axis=0)
                activeIDs = np.array([u.id for u in activeUsers], dtype=int)
                for iAntenna in self.attachedBS.antennaList:
                    mask_set(iAntenna.baseStationScheduling.userAllocation,
                             iAntenna.baseStationScheduling.rbGridMask,
                             activeIDs[scheduledUsersIndices])

        self.schedule_dl_common(currentTime)

    # ------------------------------------------------------------------ solver
    def _solve_allocation(self, tuningParam, estimatedThroughput, bufferedBits, J, nActiveUsers, nRBs):
        """Resolve o problema binário (equivalente ao bloco cvx_begin ... cvx_end).

        Variáveis: x = [b (nRBs*nActive binárias), c (contínua em [0,1])].
            maximize   (tuned^T b + c)
            s.t.       cada RB atribuído a exatamente um usuário
                       nonFB: T_nonFB b >= c * bufferedBits
                       FB:    sqrt(J*n) * ||T_FB b|| <= f_FB^T b   (planos de corte)
        """
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix, kron, eye as speye

        nVar = nRBs * nActiveUsers
        estimatedThroughput = np.asarray(estimatedThroughput, dtype=float)
        tunedThroughput = np.asarray(tuningParam, dtype=float).reshape(-1, 1) * estimatedThroughput
        tunedVec = tunedThroughput.reshape(-1, order='F')

        # matriz esparsa de throughput: linha ii tem estimatedThroughput[ii, iRB] na coluna iRB*n + ii
        rows = np.tile(np.arange(nActiveUsers), nRBs)
        cols = np.arange(nVar)
        throughputMatrix = csr_matrix((estimatedThroughput.reshape(-1, order='F'), (rows, cols)),
                                      shape=(nActiveUsers, nVar))

        bufferedBits = np.asarray(bufferedBits, dtype=float).reshape(-1)
        fullBufferIndicator = np.isinf(bufferedBits)
        fullBufferUsers = np.flatnonzero(fullBufferIndicator)
        nonFullBufferUsers = np.flatnonzero(~fullBufferIndicator)

        constraints = []
        # cada RB a exatamente um usuário: blkdiag(ones(1,n)) * b == 1
        onesDiag = kron(speye(nRBs), np.ones((1, nActiveUsers)), format='csr')
        A_eq = _hstack_col(onesDiag, np.zeros(nRBs))
        constraints.append(LinearConstraint(A_eq, np.ones(nRBs), np.ones(nRBs)))

        if nonFullBufferUsers.size:
            T = throughputMatrix.toarray()
            T[fullBufferUsers, :] = 0
            bb = bufferedBits.copy()
            bb[fullBufferUsers] = 0
            # T b - c*bb >= 0
            A = np.hstack([T, -bb.reshape(-1, 1)])
            constraints.append(LinearConstraint(A, np.zeros(nActiveUsers), np.full(nActiveUsers, np.inf)))

        fairness = None
        if fullBufferUsers.size:
            Tfb = throughputMatrix.toarray()
            Tfb[nonFullBufferUsers, :] = 0
            Efb = estimatedThroughput.copy()
            Efb[nonFullBufferUsers, :] = 0
            fVec = Efb.reshape(-1, order='F')
            fairness = (np.sqrt(J * nActiveUsers), Tfb, fVec)

        objective = -np.concatenate([tunedVec, [1.0]])  # milp minimiza
        integrality = np.concatenate([np.ones(nVar), [0]])
        bounds = Bounds(np.zeros(nVar + 1), np.ones(nVar + 1))

        cuts = []
        x = None
        for _ in range(self.maxCuttingPlaneIterations):
            cons = list(constraints)
            if cuts:
                A_cut = np.vstack([c[0] for c in cuts])
                ub_cut = np.array([c[1] for c in cuts])
                cons.append(LinearConstraint(A_cut, np.full(len(cuts), -np.inf), ub_cut))
            res = milp(objective, constraints=cons, integrality=integrality, bounds=bounds)
            if res.x is None:
                break
            x = res.x
            if fairness is None:
                break
            s, Tfb, fVec = fairness
            bk = np.round(x[:nVar])
            v = Tfb @ bk
            nv = np.linalg.norm(v)
            g = s * nv - fVec @ bk
            if g <= 1e-6 * max(1.0, abs(fVec @ bk)):
                break
            # corte de Kelley: g(b0) + grad^T (b - b0) <= 0, com grad = s*Tfb^T v/||v|| - f
            grad = (s * (Tfb.T @ v) / nv if nv > 0 else 0) - fVec
            a = np.concatenate([grad, [0.0]])
            cuts.append((a, grad @ bk - g))
        else:
            warnings.warn('QoSAwareScheduler: limite de iterações de planos de corte atingido; '
                          'restrição de fairness pode não ser satisfeita.')

        if x is None:
            # problema inviável (no CVX o resultado seria NaN): atribui o RB ao
            # usuário de maior throughput ponderado
            warnings.warn('QoSAwareScheduler: otimização inviável; usando alocação gulosa.')
            b = np.zeros((nActiveUsers, nRBs))
            b[np.argmax(tunedThroughput, axis=0), np.arange(nRBs)] = 1
            return b.reshape(-1, order='F')
        return np.round(x[:nVar])

    # --------------------------------------------------------------- protected
    def get_reliability_param(self, activeUsers, nActiveUsers):
        """Fatores de prioridade de confiabilidade [nActiveUsers x 1]."""
        activeIDs = np.array([u.id for u in activeUsers], dtype=int)
        attachedIDs = np.array([u.id for u in self.attachedUsers], dtype=int)
        activeBler = self.blerBuffer[activeIDs]

        # CQI robusto para usuários com BLER alta
        self.useRoubstCQI[self.blerBuffer[attachedIDs] > 0.1] = True

        reliabilityParam = np.ones((nActiveUsers, 1))
        reliableusers = activeBler <= 0.1
        reliabilityParam[reliableusers, 0] = self.reliabilityBase ** (-activeBler[reliableusers])
        return reliabilityParam

    def get_latency_param(self, currentTime, activeUsers):
        """Fatores de prioridade de latência [nActiveUsers x 1]."""
        nActiveUsers = len(activeUsers)
        latencyParam = np.ones((nActiveUsers, 1))

        for iUE, ue in enumerate(activeUsers):
            if ue.trafficModel.delayConstraint < np.inf:
                # pacote mais antigo no buffer
                _, bufferedBits, generationSlot = ue.trafficModel.get_buffer_state()
                iOldestPacket = np.flatnonzero(np.asarray(bufferedBits))[0]
                delayOldestPacket = currentTime - np.asarray(generationSlot).reshape(-1)[iOldestPacket]
                delay_diff = ue.trafficModel.delayConstraint - delayOldestPacket
                latencyParam[iUE, 0] = self.latencyBase ** (-1 * max(delay_diff, 0))
        return latencyParam

    def get_stored_bits(self, activeUsers):
        """Bits restantes no buffer de cada usuário [nActiveUsers]."""
        bufferedBits = np.zeros(len(activeUsers))
        for iUE, ue in enumerate(activeUsers):
            _, storedBits, _ = ue.trafficModel.get_buffer_state()
            bufferedBits[iUE] = np.sum(storedBits)
        return bufferedBits

    def get_estimated_throughput(self, activeUsers, iSlot):
        """Número estimado de bits de dados em cada RB livre [nActiveUsers x nRBs]."""
        cqiParameters = self.transmissionParameters.DL.cqiParameters
        assignedRBs = find_f(self.attachedBS.antennaList[0].baseStationScheduling.userAllocation == -1)
        nRBs = len(assignedRBs)
        nUsers = len(activeUsers)
        estimatedThroughput = np.zeros((nUsers, nRBs))

        nRBFreq = self.transmissionParameters.DL.resourceGrid.nRBFreq
        iRBFreq = assignedRBs % nRBFreq  # 0-based
        # MATLAB: antennaList.nTX (assume uma antena)
        nTX = self.attachedBS.antennaList[0].nTX

        for iUE, ue in enumerate(activeUsers):
            userFeedback = ue.userFeedback.DL.get_data()
            if userFeedback.isValid:
                # NOTA: limitado a SISO -> um codeword
                est = np.asarray(userFeedback.estimatedCQI)
                estFlat = est.reshape(-1, order='F')
                for iRB in range(nRBs):
                    nDataSymbols = self.transmissionParameters.DL.get_n_data_symbols(iSlot, [int(iRBFreq[iRB])], nTX)
                    cqi = int(estFlat[assignedRBs[iRB]])
                    estimatedThroughput[iUE, iRB] = nDataSymbols * cqiParameters.getEfficiency(cqi)
            else:
                cqi = 1  # CQI mais robusto
                for iRB in range(nRBs):
                    nDataSymbols = self.transmissionParameters.DL.get_n_data_symbols(iSlot, [int(iRBFreq[iRB])], nTX)
                    estimatedThroughput[iUE, iRB] = nDataSymbols * cqiParameters.getEfficiency(cqi)
        return estimatedThroughput


def _hstack_col(A, col):
    """[A, col] para A esparsa."""
    from scipy.sparse import csr_matrix, hstack
    return hstack([A, csr_matrix(np.asarray(col).reshape(-1, 1))], format='csr')
