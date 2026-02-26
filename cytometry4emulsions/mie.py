"""
Mie scattering computations for flow cytometry of emulsion droplets.

Implements the Bohren & Huffman formalism (as in Mätzler 2002) to compute
the S1, S2 amplitude scattering functions and the detector-integrated
forward (I_FS) and side (I_SS) scattering intensities.

The side scattering geometry assumes:
  - Laser linearly polarized along ê_x (parallel to flow direction)
  - Side detector along ê_y (perpendicular to both laser and flow)
  - Lens with half-angle theta_ss_max = arcsin(NA)
  - Brewster beam splitter transmitting only the ê_x component

References:
  Bohren & Huffman, Absorption and Scattering of Light by Small Particles, 1983.
  Mätzler, MATLAB code for Mie scattering, 2002.
  Fattaccioli et al., Soft Matter 2009, 5, 2232.
"""

import numpy as np
from typing import Tuple


def _mie_ab(m: complex, x: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Mie coefficients a_n and b_n.

    Parameters
    ----------
    m : complex
        Relative refractive index n_particle / n_medium.
    x : float
        Size parameter k * r = 2 * pi * n_medium * r / lambda.

    Returns
    -------
    an, bn : arrays of length nmax
    """
    nmax = int(round(2 + x + 4 * x ** (1 / 3)))
    n = np.arange(1, nmax + 1, dtype=float)

    nu = n + 0.5
    sx = np.sqrt(0.5 * np.pi * x)
    mx = m * x

    # Bessel functions via scipy for numerical stability
    from scipy.special import jv, yv, jvp, yvp

    # Riccati-Bessel functions: psi_n(x) = sqrt(pi*x/2) * J_{n+1/2}(x)
    # xi_n(x)  = sqrt(pi*x/2) * (J_{n+1/2}(x) + i*Y_{n+1/2}(x))
    Jx   = sx * jv(nu, x)
    Jmx  = np.sqrt(0.5 * np.pi * mx) * jv(nu, mx)
    Yx   = sx * yv(nu, x)

    # Derivatives: d/dx [x * z_n(x)] = x * z_{n-1}(x) - n * z_n(x)
    # Using recurrence is more stable; here we use the derivative formula directly
    # d psi_n / dx via scipy derivative of sqrt(pi*x/2)*J_{n+1/2}(x)
    # = sqrt(pi/2) * [0.5/sqrt(x)*J + sqrt(x)*J'] where J' = dJ_{nu}/dx
    dJx  = sx * jvp(nu, x) + 0.5 / np.sqrt(0.5 * np.pi * x) * 0.5 * np.pi * jv(nu, x)
    dJmx = (np.sqrt(0.5 * np.pi * mx) * jvp(nu, mx)
            + 0.5 / np.sqrt(0.5 * np.pi * mx) * 0.5 * np.pi * jv(nu, mx))
    dYx  = sx * yvp(nu, x) + 0.5 / np.sqrt(0.5 * np.pi * x) * 0.5 * np.pi * yv(nu, x)

    xi  = Jx  + 1j * Yx
    dxi = dJx + 1j * dYx

    an = (m * Jmx * dJx  - Jx  * dJmx) / (m * Jmx * dxi - xi * dJmx)
    bn = (Jmx  * dJx  - m * Jx  * dJmx) / (Jmx  * dxi - m * xi * dJmx)

    return an, bn


def _mie_pt(u: float, nmax: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute pi_n and tau_n angular functions at cos(theta) = u.
    Recurrence from Bohren & Huffman p.94-95.
    """
    pin = np.zeros(nmax)
    tin = np.zeros(nmax)
    pin[0] = 1.0
    tin[0] = u
    if nmax > 1:
        pin[1] = 3.0 * u
        tin[1] = 6.0 * u * u - 3.0
        for n in range(2, nmax):
            pin[n] = ((2 * n + 1) * u * pin[n - 1] - (n + 1) * pin[n - 2]) / n
            tin[n] = (n + 1) * u * pin[n] - (n + 2) * pin[n - 1]
    return pin, tin


def mie_S12(m: complex, x: float, cos_theta: float) -> Tuple[complex, complex]:
    """
    Amplitude scattering functions S1 and S2 at a given scattering angle.

    Parameters
    ----------
    m : complex
        Relative refractive index n_particle / n_medium.
    x : float
        Size parameter.
    cos_theta : float
        Cosine of the scattering angle.

    Returns
    -------
    S1, S2 : complex
    """
    if x == 0:
        return complex(0), complex(0)

    nmax = int(round(2 + x + 4 * x ** (1 / 3)))
    an, bn = _mie_ab(m, x)
    pin, tin = _mie_pt(cos_theta, nmax)

    n = np.arange(1, nmax + 1, dtype=float)
    n2 = (2 * n + 1) / (n * (n + 1))

    S1 = np.sum(n2 * (an * pin + bn * tin))
    S2 = np.sum(n2 * (an * tin + bn * pin))
    return S1, S2


def compute_IFS(
    m: complex,
    x: float,
    theta_min_deg: float,
    theta_max_deg: float,
    n_points: int = 50,
) -> float:
    """
    Forward scattering intensity integrated over the FS detector aperture.

    I_FS = (2*pi / k^2) * integral_{theta_min}^{theta_max}
               (|S1|^2 + |S2|^2) / 2 * sin(theta) d(theta)

    The 1/k^2 and gain factor alpha_FS are not included here (absorbed
    into the normalisation step). The returned value is proportional to
    the physical I_FS.

    Parameters
    ----------
    theta_min_deg, theta_max_deg : float
        Half-cone angles (degrees) defining the FS detector aperture,
        typically ~0.7° to ~4° for the FACSCalibur.
    """
    if x == 0:
        return 0.0

    theta_min = np.deg2rad(theta_min_deg)
    theta_max = np.deg2rad(theta_max_deg)
    dtheta = (theta_max - theta_min) / n_points
    thetas = np.linspace(theta_min, theta_max, n_points + 1)

    I = 0.0
    for theta in thetas:
        S1, S2 = mie_S12(m, x, np.cos(theta))
        I += (abs(S1) ** 2 + abs(S2) ** 2) / 2.0 * np.sin(theta)
    return 2 * np.pi * dtheta * I


def compute_ISS(
    m: complex,
    x: float,
    theta_ss_max_deg: float,
    n_theta: int = 100,
) -> float:
    """
    Side scattering intensity collected by a high-NA lens at 90°.

    Laser polarised along ê_x; Brewster splitter selects ê_x component only.
    The integrand is |X_vec · ê_x|^2 integrated over the solid angle of
    the collection lens.

    |X · ê_x|^2 = |S2|^2 cos^4(phi) cos^2(theta)
                + |S1|^2 sin^4(phi)
                + (S2 S1* + S1* S2) cos^2(phi) sin^2(phi) cos(theta)

    where phi = arcsin(sin(theta_ss_max) / sin(omega)) is the azimuthal
    limit at polar angle omega (measured from ê_y axis, i.e. omega = pi/2
    is the detector axis).

    The integration is over omega in [pi/2 - theta_ss_max, pi/2 + theta_ss_max]
    and phi in [-phi(omega), +phi(omega)].

    Analytical integration over phi is used (following Fattaccioli 2009):
      integral_{-phi_max}^{phi_max} cos^4(phi) dphi = 3/4 * phi_max
            - sin(2*phi_max)/2 + sin(4*phi_max)/16  ... etc.

    Parameters
    ----------
    theta_ss_max_deg : float
        Half-angle of the SS collection lens in degrees = arcsin(NA) * 180/pi.
    """
    if x == 0:
        return 0.0

    theta_ss_max = np.deg2rad(theta_ss_max_deg)
    omega_min = np.pi / 2.0 - theta_ss_max
    omega_max = np.pi / 2.0 + theta_ss_max
    domega = (omega_max - omega_min) / n_theta
    omegas = np.linspace(omega_min, omega_max, n_theta + 1)

    I = 0.0
    sin_tmax = np.sin(theta_ss_max)

    for omega in omegas:
        sin_o = np.sin(omega)
        if abs(sin_o) < 1e-12:
            continue
        ratio = sin_tmax / sin_o
        ratio = np.clip(ratio, -1.0, 1.0)
        phi_max = abs(np.arcsin(ratio) - np.pi / 2.0)

        S1, S2 = mie_S12(m, x, np.cos(omega))
        cos_o = np.cos(omega)

        # Analytical integrals of trig powers over [-phi_max, phi_max]
        p = phi_max
        int_cos4  = 3/4 * p - np.sin(2*p)/2 + np.sin(4*p)/16
        int_sin4  = 3/4 * p + np.sin(2*p)/2 + np.sin(4*p)/16
        int_c2s2  = p/4 - np.sin(4*p)/16
        int_cos2  = p - np.sin(p)*np.cos(p)   # actually integral of sin^2 in original
        int_sin2  = p + np.sin(p)*np.cos(p)   # integral of (phi + sin*cos)

        dble_prod = (S2 * np.conj(S1) + np.conj(S2) * S1).real * int_c2s2 * cos_o

        integrand = (
            abs(S2)**2 * int_cos4 * cos_o**2
            + abs(S1)**2 * int_sin4
            + dble_prod
        ) * np.sin(omega)

        I += domega * integrand

    return float(I.real)


def compute_scattering_curve(
    radii_nm: np.ndarray,
    n_particle: float,
    n_medium: float,
    wavelength_nm: float,
    theta_fs_min_deg: float,
    theta_fs_max_deg: float,
    theta_ss_max_deg: float,
    n_pts_fs: int = 50,
    n_pts_ss: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute I_FS and I_SS for an array of sphere radii.

    Returns raw (unnormalised) intensities. Normalisation to [0, 1023]
    is handled downstream in the analysis module.

    Parameters
    ----------
    radii_nm : array of sphere radii in nanometres.
    n_particle : real refractive index of the sphere.
    n_medium : real refractive index of the surrounding medium.
    wavelength_nm : vacuum wavelength in nm.
    theta_fs_min_deg, theta_fs_max_deg : FS aperture angles in degrees.
    theta_ss_max_deg : SS collection half-angle in degrees (= arcsin(NA)*180/pi).

    Returns
    -------
    I_FS, I_SS : arrays of shape (len(radii_nm),), raw intensities.
    """
    m = complex(n_particle / n_medium)   # real for non-absorbing particles
    k = 2 * np.pi * n_medium / wavelength_nm

    I_FS = np.zeros(len(radii_nm))
    I_SS = np.zeros(len(radii_nm))

    for i, r in enumerate(radii_nm):
        x = k * r
        I_FS[i] = compute_IFS(m, x, theta_fs_min_deg, theta_fs_max_deg, n_pts_fs)
        I_SS[i] = compute_ISS(m, x, theta_ss_max_deg, n_pts_ss)

    return I_FS, I_SS
