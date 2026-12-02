"""Equivalente a networkGeometry.MovementFunctions (Vienna 5G SL Simulator).

Coleção de funções que definem o movimento dos usuários (sobrescrevem a
posição inicial). ``users`` é uma lista de objetos com atributo
``positionList`` [3 x nSlotsTotal].
"""
import numpy as np
from scipy.linalg import toeplitz


def _get(obj, name):
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


class MovementFunctions:
    """Funções estáticas de movimento de usuários."""

    @staticmethod
    def set_movement_static(users, userParameters, params):
        """Usuários parados na posição inicial."""
        nSlotsTotal = int(params.time.nSlotsTotal)
        for user in users:
            p0 = np.asarray(user.positionList, dtype=float)
            p0 = p0.reshape(p0.shape[0], -1)[:, :1]
            user.positionList = np.tile(p0, (1, nSlotsTotal))

        MovementFunctions.keep_user_in_region(users, params)

    @staticmethod
    def set_movement_random_direction(users, userParameters, params):
        """Usuários se movem numa direção aleatória (altura constante)."""
        nUser = len(users)
        nSlotsTotal = int(params.time.nSlotsTotal)

        direction = 2 * np.pi * (np.random.rand(nUser, 1) - 0.5)
        direction = np.hstack((np.sin(direction), np.cos(direction), np.zeros((nUser, 1))))

        # offset [nUser x 3 x nSlotsTotal]
        timeMatrix = np.asarray(params.timeMatrix, dtype=float)
        timeSinceStart = timeMatrix.flatten(order='F').reshape(1, 1, nSlotsTotal)
        offset = direction[:, :, None] * userParameters.speed * timeSinceStart

        for iUser, user in enumerate(users):
            p0 = np.asarray(user.positionList, dtype=float)
            p0 = p0.reshape(p0.shape[0], -1)[:, :1]
            user.positionList = p0 + offset[iUser, :, :]

        MovementFunctions.keep_user_in_region(users, params)

    @staticmethod
    def set_movement_random_walk(users, userParameters, params):
        """Usuários mudam de direção aleatoriamente a cada slot (com correlação)."""
        nUser = len(users)
        nSlotsTotal = int(params.time.nSlotsTotal)

        # matriz de correlação
        c = userParameters.movement.correlation
        a = np.sqrt(1 - c ** 2)
        col = np.concatenate(([a], np.zeros(nSlotsTotal - 1)))
        row = np.concatenate(([a, c], np.zeros(max(nSlotsTotal - 2, 0))))[:nSlotsTotal]
        cM = toeplitz(col, row)
        cM[0, 0] = 1

        # direção aleatória por usuário e slot
        direction = 2 * np.pi * (np.random.rand(nUser, nSlotsTotal) - 0.5) @ cM

        for iUser, user in enumerate(users):
            direction_ = np.vstack((np.sin(direction[iUser, :]), np.cos(direction[iUser, :]), np.zeros(nSlotsTotal)))
            Doffset = direction_ * userParameters.speed * params.time.slotDuration
            offset = np.cumsum(Doffset, axis=1)
            p0 = np.asarray(user.positionList, dtype=float)
            p0 = p0.reshape(p0.shape[0], -1)[:, :1]
            user.positionList = p0 + offset

        MovementFunctions.keep_user_in_region(users, params)

    @staticmethod
    def set_movement_predefined(users, userParameters, params):
        """Posições predefinidas: movement.positionList [3 x nSlotsTotal x nUser]."""
        positionList = np.asarray(userParameters.movement.positionList, dtype=float)
        if positionList.ndim == 2:
            positionList = positionList[:, :, None]
        for iUser, user in enumerate(users):
            user.positionList = positionList[:, :, iUser].copy()

        MovementFunctions.keep_user_in_region(users, params)

    @staticmethod
    def keep_user_in_region(users, params):
        """Espelha posições dos usuários que saem da região de posicionamento."""
        placementRegion = params.regionOfInterest.placementRegion

        # matriz de espelhamento (colunas: +y, +x, -y, -x)
        u = np.array([[0, 1, 0, -1],
                      [1, 0, -1, 0],
                      [0, 0, 0, 0]], dtype=float)
        nu = u.shape[1]

        b = np.array([placementRegion.yMax,
                      placementRegion.xMax,
                      -placementRegion.yMin,
                      -placementRegion.xMin], dtype=float)

        for user in users:
            p = np.array(user.positionList, dtype=float)

            hasMirrored = True
            while hasMirrored:
                hasMirrored = False
                for i in range(nu):
                    pp = u[:, i] @ p
                    idx = np.nonzero(pp > b[i])[0]
                    if idx.size > 0:
                        iMirror = idx[0]
                        p[:, iMirror:] = p[:, iMirror:] + 2 * u[:, i][:, None] * (b[i] - pp[iMirror:])[None, :]
                        hasMirrored = True

            user.positionList = p
