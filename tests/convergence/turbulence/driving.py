"""The turbulence driving of src/turbulence, written again in numpy: the modes, the OU process and the field.

An independent port, from the formulas of turbulence.h, not from the C++. It draws the same deviates (splitmix64 of
the seed, the OU step and the index, then Box-Muller), so its patterns agree with those of the code to rounding.
"""

import numpy as np

MASK = (1 << 64) - 1


def mixed(z):
    """splitmix64"""
    z = (z + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def normal_deviate(seed, step, index):
    first = mixed(mixed(mixed(seed) ^ step) ^ index)
    second = mixed(first)
    u1 = ((first >> 11) + 1) / 2.0**53
    u2 = (second >> 11) / 2.0**53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


class Driving:
    """The modes of the parameters and their OU process, from zero at step 0."""

    def __init__(self, dim, velocity, alpha_corr, sol_weight, random_seed,
                 k_min=1.0, k_max=3.0, k_driv=2.0, steps_per_turnover=50, band=False):
        self.dim = dim
        self.zeta = sol_weight
        self.seed = random_seed
        n_most = int(np.floor(k_max + 1e-9))
        ranges = [range(-n_most, n_most + 1)] * dim
        wave, spectral, in_shell = [], [], 0
        for n in np.array(np.meshgrid(*ranges, indexing="ij")).reshape(dim, -1).T:
            length = np.sqrt(np.sum(n * n))
            if length == 0.0 or length < k_min - 1e-9 or length > k_max + 1e-9:
                continue
            in_shell += 1  # N counts every wave vector of the shell, also those of A = 0
            if band:
                amplitude = (k_min / length) ** (0.5 * (dim - 1))
            else:
                from_peak = (length - k_driv) / (k_max - k_min)
                amplitude = np.sqrt(max(0.0, 1.0 - 4.0 * from_peak**2)) * (k_driv / length) ** (0.5 * (dim - 1))
            if amplitude < 1e-9:
                continue
            wave.append(n.astype(float))
            spectral.append(amplitude)
        self.wave = np.array(wave)
        self.spectral = np.array(spectral)
        self.turnover = 1.0 / (k_driv * velocity)
        self.step_length = self.turnover / steps_per_turnover
        self.sigma = np.sqrt((alpha_corr * velocity) ** 3 / self.turnover) / in_shell
        self.norm = 2.0 * np.sqrt(3.0 / dim) * np.sqrt(3.0) / np.sqrt(1.0 - 2.0 * self.zeta + dim * self.zeta**2)
        self.ou = np.zeros((len(wave), 2, dim))  # mode, real/imaginary, component
        self.step = 0

    def time_of_step(self, step):
        return step * self.step_length

    def advance(self):
        """one OU step: x <- f x + sigma sqrt(1 - f^2) P z"""
        f = np.exp(-self.step_length / self.turnover)
        kick = self.sigma * np.sqrt(1.0 - f * f)
        self.step += 1
        dim = self.dim
        for m, n in enumerate(self.wave):
            for part in range(2):
                z = np.array([normal_deviate(self.seed, self.step, (2 * m + part) * dim + d) for d in range(dim)])
                projected = self.zeta * z + (1.0 - 2.0 * self.zeta) * n * np.dot(n, z) / np.dot(n, n)
                self.ou[m, part] = f * self.ou[m, part] + kick * projected

    def coefficients(self):
        """c_m of a(x) = sum_m Re(c_m exp(2 pi i n_m . x)), [modes, dim] complex"""
        return self.norm * self.spectral[:, None] * (self.ou[:, 0] + 1j * self.ou[:, 1])

    def field(self, position):
        """a(x) = norm sum_m A_m (re_m cos(2 pi n_m . x) - im_m sin(2 pi n_m . x)), at positions [cells, dim]"""
        phase = 2.0 * np.pi * position @ self.wave.T  # cells, modes
        factor = self.norm * self.spectral[:, None]
        return np.cos(phase) @ (factor * self.ou[:, 0]) - np.sin(phase) @ (factor * self.ou[:, 1])
