"""Equivalente a tools.getAngle3D (Vienna 5G SL Simulator)."""
import numpy as np

from .wrap_angle_to180 import wrap_angle_to180


def get_angle_3d(base_station_position, user_position, azimuth, elevation):
    """Ângulos entre duas posições em graus, -180 <= phi, theta < 180.

    Calcula phi relativo ao azimute e theta relativo à elevação em que a
    antena da BS tem ganho máximo (theta segundo 3GPP TR 38.901 7.1.1).

    input:
        base_station_position: [3 x nElements]double (x;y;z)
        user_position:         [3 x nElements]double (x;y;z)
        azimuth:               [1x1]double azimute de ganho máximo (graus)
        elevation:             [1x1]double elevação de ganho máximo (graus)
    output:
        phi:   [nElements]double
        theta: [nElements]double
    """
    bs = np.asarray(base_station_position, dtype=float)
    ue = np.asarray(user_position, dtype=float)
    if bs.ndim == 1:
        bs = bs.reshape(-1, 1)
    if ue.ndim == 1:
        ue = ue.reshape(-1, 1)

    # posição (x;y;z) do usuário relativa à BS
    ue_centered = ue[0:3, :] - bs[0:3, :]

    # cart2sph do MATLAB: azimute = atan2(y,x), elevação = atan2(z, hypot(x,y))
    x, y, z = ue_centered[0, :], ue_centered[1, :], ue_centered[2, :]
    ue_phi = np.arctan2(y, x)
    ue_theta = np.arctan2(z, np.hypot(x, y))

    phi_degree = np.rad2deg(ue_phi)
    theta_degree = np.rad2deg(ue_theta)

    # MATLAB: theta = 0 no horizonte; 3GPP: theta = 0 no zênite
    theta_degree = 90.0 - theta_degree

    phi = wrap_angle_to180(phi_degree - azimuth)
    theta = wrap_angle_to180(theta_degree - elevation)
    return phi, theta


