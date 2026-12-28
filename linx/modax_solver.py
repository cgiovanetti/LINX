"""
LINX's ODEs as compiled kernels of modax: ``BackgroundModel(solver='modax')`` and ``AbundanceModel(solver='modax')``.

diffrax launches many small operations at every step, which leaves a GPU idle
and costs a CPU far more than the ODEs do. modax (arXiv:2609.35661) compiles
the ODEs and their Jacobian with Numba and integrates a whole batch in a single
launch, on a GPU or on CPU cores. An outer ``jax.vmap`` becomes that batch. It
computes in single precision after ``modax.set_precision('single')``, which
holds for the whole process.

Forward mode (``jax.jvp``, ``jax.jacfwd``) works as it is. For ``jax.grad``,
wrap the function of the parameters: ``jax.grad(modax.by_forward_mode(f))``,
where ``f`` goes from the parameters to one array, abundances for instance.

A kernel cannot look anything up in a table of its own point, so functions of
temperature or time go in as Chebyshev series, in the logs. The nuclear rates
are the tables of the network, interpolated as elsewhere in LINX.
"""

import math

import numpy as np

import jax
import jax.numpy as jnp

import linx.const as const
import linx.thermo as thermo

N_THERMO = 48
"""Terms of the energy density, its derivatives and the collision terms in ln(T_gamma)."""
N_BACKGROUND = 48
"""Terms of ln(T) and ln(a), which are then exact to 2e-6."""
N_WEAK = 32
"""Terms of the logs of the two weak rates."""
T_WEAK_END = 0.05
"""The weak rates are constant below this temperature in MeV: neutrons decay, and p -> n is 1e-13 of that."""
Q_NP = float(const.mn - const.mp)


def _nodes(n):
    """The ``n`` Chebyshev nodes in (-1, 1), and the matrix from values there to coefficients."""
    angles = np.pi * (np.arange(n) + 0.5) / n
    to_series = 2. / n * np.cos(np.outer(np.arange(n), angles))
    to_series[0] /= 2.
    return np.cos(angles), to_series


def _series_source(name, offset, n, x):
    """Clenshaw's recurrence for the series of ``n`` coefficients from ``p[offset]``, every index a literal."""
    lines = [f'u, v = p[{offset + n - 1}], 0.']
    lines += [f'u, v = p[{offset + k}] + 2. * {x} * u - v, u' for k in range(n - 2, 0, -1)]
    return lines + [f'{name} = p[{offset}] + {x} * u - v']


def _compile(signature, lines, names):
    """The function of a generated source."""
    names = dict(names)
    exec(f'def {signature}:\n    ' + '\n    '.join(lines), names)
    return names[signature.split('(')[0]]


def _resolved(tolerance):
    """The tolerance, no smaller than what single precision resolves where modax is set to it."""
    import modax
    return max(tolerance, 1e-6) if modax.precision == 'single' else tolerance


def _require_modax():
    try:
        import modax  # noqa: F401
    except ImportError as error:
        raise ImportError("solver='modax' needs modax: pip install linx-bbn[modax]") from error


class ModaxBackground:
    """
    The ODEs of ``BackgroundModel``, compiled by modax.

    They run in -ln(T_gamma), for ln(a), ln(t) and T_nu / T_gamma, so that
    the end is a temperature and not the first step below it. Everything is in
    powers of T_gamma, which single precision can hold.
    """

    def __init__(self):
        """Write the right-hand side. The row p is H at 1 MeV^4, rho_nu / T_nu^4, the
        initial rho_extra, the middle and half the range of ln(T_gamma), and the five series."""
        _require_modax()
        names = ['rho', 'rho_plus_p', 'drho', 'annihilation', 'scattering']
        self.rhs = _compile('rhs(y, s, p)', [
            'x = -s',
            'z, w = y[2], (x - p[3]) / p[4]',
            *(line for i, name in enumerate(names) for line in _series_source(name, 5 + i * N_THERMO, N_THERMO, 'w')),
            'T = math.exp(x)',
            'z4 = z * z * z * z',
            'H = p[0] * T * T * math.sqrt(rho + p[1] * z4 + p[2] * math.exp(-4. * (y[0] + x)))',
            # Energy that electrons give to neutrinos, over T^4
            'C = T * T * T * T * T * (annihilation * (1. - z4 * z4 * z) + scattering * z4 * (1. - z))',
            'rate = (3. * H * rho_plus_p + C) / drho',  # -dln(T)/dt
            'dlnT_nu = C / (4. * p[1] * z4) - H',
            'return H / rate, math.exp(-y[1]) / rate, z * (dlnT_nu / rate + 1.)',
        ], {'math': math})

    def __call__(
        self, rho_extra_init, T_start, T_end, t_start, n_out, me, thermo_options, collision_options,
        rtol, atol, max_steps
    ):
        """
        Integrate the background.

        Parameters
        ----------
        rho_extra_init : float
            Initial energy density of the extra radiation in MeV^4.
        T_start, T_end : float
            EM temperatures in MeV.
        t_start : float
            Time in seconds at the start.
        n_out : int
            Number of temperatures, log-spaced, to return.
        me : float
            Electron mass in MeV.
        thermo_options, collision_options : dict
            Options of ``thermo.rho_EM_std`` and of ``thermo.collision_terms_std``.
        rtol, atol, max_steps
            Tolerances and largest number of steps.

        Returns
        -------
        tuple of array
            Log of the scale factor, 0 at the start, the time in seconds and
            the EM and neutrino temperatures in MeV; NaN if the solver ran out
            of steps.
        """
        import modax

        nodes, to_series = _nodes(N_THERMO)
        start, end = jnp.log(T_start), jnp.log(T_end)
        middle, half = (start + end) / 2., (start - end) / 2.

        def functions(T):
            """The functions of T_gamma, in its powers."""
            # At mu = 0 the energy transfer is A (T^9 - T_nu^9) + S T^4 T_nu^4 (T - T_nu):
            # two neutrino temperatures give A and S
            z = jnp.array([0.5, 0.9])
            transfer = jnp.stack([
                sum(n * C for n, C in zip((1., 2.), thermo.collision_terms_std(T, r * T, r * T, me=me, **collision_options)))
                for r in z
            ]) / T**9
            A, S = jnp.linalg.solve(jnp.stack([1. - z**9, z**4 * (1. - z)], axis=1), transfer)
            return jnp.stack([
                thermo.rho_EM_std(T, me=me, **thermo_options) / T**4,
                thermo.rho_plus_p_EM_std(T, me=me, **thermo_options) / T**4,
                thermo.drho_EM_dT_g_std(T, me=me, **thermo_options) / T**3,
                A, S
            ])

        series = to_series @ jax.vmap(functions)(jnp.exp(middle + half * nodes))
        rho_nu = 3. * thermo.rho_nue_std(1.)
        row = jnp.concatenate([
            jnp.stack([jnp.asarray(v, float) for v in (thermo.Hubble(1.), rho_nu, rho_extra_init, middle, half)]),
            series.T.ravel()
        ])
        x = jnp.linspace(start, end, n_out)
        Y, stats = modax.solve(
            self.rhs, jnp.stack([0., jnp.log(t_start), 1.]), -x, row, rtol=_resolved(rtol), atol=_resolved(atol),
            max_steps=max_steps, return_stats=True, cache=True
        )
        Y = Y.reshape(n_out, 3)
        lna, ln_t, z = jnp.where(stats['loop_steps'].reshape(()) < max_steps, Y, jnp.nan).T
        T_g = jnp.exp(x)
        return lna, jnp.exp(ln_t), T_g, z * T_g


class ModaxNetwork:
    """
    The ODEs of a nuclear network, compiled by modax.

    Attributes
    ----------
    n_species : int
        Number of species.
    rhs : callable
        ``rhs(y, x, p)``, the derivatives of the yields in ``x``, which runs
        from -1 to 1 as ln(t) goes from start to end.
    """

    def __init__(self, nuclear_net):
        """
        Write and compile the right-hand side for a network.

        Parameters
        ----------
        nuclear_net : NuclearRates
            The network. All of its rates must be tabulated, at the same
            temperatures.
        """
        _require_modax()
        from modax.device import cuda

        reactions = nuclear_net.reactions
        if any(rxn.T9_vec is None for rxn in reactions):
            raise ValueError("solver='modax' needs a network with tabulated rates, not analytic ones")
        if any(not np.array_equal(rxn.T9_vec, reactions[0].T9_vec) for rxn in reactions):
            raise ValueError("solver='modax' needs rates tabulated at the same temperatures")

        self.n_species = nuclear_net.max_i_species
        self.n_reactions = len(reactions)

        # Row p: ln(t) at the middle and half its range, the same for ln(T) of
        # the weak rates, eta_fac, tau_n_fac, the q's and the four series.
        q = 6
        ln_T = q + self.n_reactions
        ln_a = ln_T + N_BACKGROUND
        ln_f = ln_a + N_BACKGROUND
        ln_b = ln_f + N_WEAK

        terms = [[] for _ in range(self.n_species)]
        fluxes = []
        for i, rxn in enumerate(reactions):
            sides = [
                ' * '.join([repr(float(factor))] + ['rho'] * (len(states) - 1) + [f'y[{s}]' for s in states])
                for factor, states in (
                    (rxn.frwrd_symmetry_fac, rxn.in_states), (rxn.bkwrd_symmetry_fac, rxn.out_states)
                )
            ]
            fluxes.append(f'r{i} = flux({i}, p[{q + i}], j, w, T9, {sides[0]}, {sides[1]})')
            for s in range(self.n_species):
                change = rxn.out_states.count(s) - rxn.in_states.count(s)
                if change:
                    terms[s].append(f'{change:+d}. * r{i}')
        terms[0].insert(0, '-weak')
        terms[1].insert(0, 'weak')

        source = [
            't = math.exp(p[0] + p[1] * x)',
            *_series_source('ln_T', ln_T, N_BACKGROUND, 'x'),
            *_series_source('ln_a', ln_a, N_BACKGROUND, 'x'),
            'T = math.exp(ln_T)',
            'z = max((ln_T - p[2]) / p[3], -1.)',
            *_series_source('ln_f', ln_f, N_WEAK, 'z'),
            *_series_source('ln_b', ln_b, N_WEAK, 'z'),
            'weak = (y[0] * math.exp(ln_f) - y[1] * math.exp(ln_b - Q_NP / T)) / (TAU_N * p[5])',
        ]
        if reactions:
            source += [
                'rho = p[4] * RHO_TODAY * math.exp(-3. * ln_a)',
                # Constant above the table, where T9 > 10 and nuclei are 1e-12 of the baryons:
                # in single precision no step is small enough to cross a jump
                'T9 = min(T * TO_T9, T9_END)',
                'j = segment(T9)',
                'w = (T9 - T9_VEC[j]) / (T9_VEC[j + 1] - T9_VEC[j])',
                *fluxes,
            ]
        source.append('c = p[1] * t')
        source.append('return (' + ', '.join(f"c * ({' '.join(term) or '0.'})" for term in terms) + ',)')

        names = {
            'math': math, 'Q_NP': Q_NP, 'TAU_N': float(const.tau_n), 'TO_T9': 1e-9 / float(const.kB),
            'RHO_TODAY': float(const.ma * const.n0CMB * const.eta0 * const.MeV4_to_gcmm3),
        }
        if reactions:
            # Single precision: a kernel holds at most 64 KB of constants, and several copies of these
            T9_vec = np.array(reactions[0].T9_vec, np.float32)
            log_mu = np.array([rxn.log_mu_median_vec for rxn in reactions], np.float32).ravel()
            log_expsigma = np.array([rxn.log_expsigma_vec for rxn in reactions], np.float32).ravel()
            reverse = np.array([[rxn.alpha, rxn.beta, rxn.gamma] for rxn in reactions], np.float32).ravel()
            n = len(T9_vec)
            levels = range(int(n - 1).bit_length() - 1, -1, -1)
            log = nuclear_net.interp_type == 'log'

            search = ['i = 0']
            for k in levels:  # Unrolled: numba-cuda-mlir miscompiles a while loop here
                search += [f'if i + {2**k} < {n - 1} and T9_VEC[i + {2**k}] <= T9:', f'    i += {2**k}']
            segment = _compile('segment(T9)', search + ['return i'], {'T9_VEC': T9_vec})

            def flux(i, q, j, w, T9, forward, backward):
                """The net rate of reaction i between the points j and j + 1 of its table."""
                k = n * i + j
                low = log_mu[k] + q * log_expsigma[k]
                high = log_mu[k + 1] + q * log_expsigma[k + 1]
                if log:
                    v = math.log(T9 / T9_vec[j]) / math.log(T9_vec[j + 1] / T9_vec[j])
                    rate = math.exp((1. - v) * low + v * high)
                else:
                    rate = (1. - w) * math.exp(low) + w * math.exp(high)
                ratio = reverse[3 * i] * math.exp(reverse[3 * i + 1] * math.log(T9) + reverse[3 * i + 2] / T9)
                return rate * (forward - ratio * backward)

            names |= {
                'T9_VEC': T9_vec, 'T9_END': float(T9_vec[-1]),
                'segment': cuda.jit(device=True)(segment), 'flux': cuda.jit(device=True)(flux),
            }
        self.rhs = _compile('rhs(y, x, p)', source, names)

    def __call__(
        self, weak_rates, T_vec_ref, log_t_vec, log_a_vec, log_T_g_vec, T_start, t_start, t_end, Y_i,
        eta_fac, tau_n_fac, nuclear_rates_q, me, xi_nu, rtol, atol, max_steps
    ):
        """
        Integrate the abundances.

        Parameters
        ----------
        weak_rates : WeakRates
            Weak interaction rates.
        T_vec_ref : array
            The EM and neutrino temperatures in MeV, as for ``WeakRates``.
        log_t_vec, log_a_vec, log_T_g_vec : array
            Logs of the time, the scale factor and the EM temperature.
        T_start, t_start, t_end : float
            Temperature in MeV and time in seconds at the start, and time at the end.
        Y_i : tuple of float
            Initial yields.
        eta_fac, tau_n_fac, nuclear_rates_q, me, xi_nu
            As in ``AbundanceModel.__call__``.
        rtol, atol, max_steps
            Tolerances and largest number of steps.

        Returns
        -------
        array
            Final yields, NaN if the solver ran out of steps.
        """
        import interpax
        import modax

        x, to_series = _nodes(N_BACKGROUND)
        middle, half = jnp.log(t_start * t_end) / 2., jnp.log(t_end / t_start) / 2.
        log_t = middle + half * x
        ln_T, ln_a = (
            to_series @ interpax.interp1d(log_t, log_t_vec, log_vec, method='cubic2', extrap=True)
            for log_vec in (log_T_g_vec, log_a_vec)
        )

        z, to_series = _nodes(N_WEAK)
        weak_middle, weak_half = jnp.log(T_start * T_WEAK_END) / 2., jnp.log(T_start / T_WEAK_END) / 2.
        T = jnp.exp(weak_middle + weak_half * z)
        frwrd, bkwrd = weak_rates.nTOp_rates(T, T_vec_ref, me, xi_nu)
        ln_f, ln_b = to_series @ jnp.log(frwrd), to_series @ (jnp.log(bkwrd) + Q_NP / T)

        row = jnp.concatenate([
            jnp.stack([middle, half, weak_middle, weak_half, eta_fac, tau_n_fac]),
            jnp.asarray(nuclear_rates_q), ln_T, ln_a, ln_f, ln_b
        ])
        Y, stats = modax.solve(
            self.rhs, jnp.stack(Y_i), jnp.array([-1., 1.]), row, rtol=_resolved(rtol), atol=atol,
            max_steps=max_steps, return_stats=True, cache=True
        )
        Y = Y.reshape(-1, self.n_species)[-1]
        return jnp.where(stats['loop_steps'].reshape(()) < max_steps, Y, jnp.nan)
