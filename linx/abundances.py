import jax.numpy as jnp
import equinox as eqx
from diffrax import diffeqsolve, ODETerm, Tsit5, Kvaerno3, PIDController, SaveAt, RecursiveCheckpointAdjoint
import interpax

import linx.nuclear as nucl
import linx.const as const 
from linx.const import ma, mn, mp
import linx.weak_rates as wr
import linx.background as bg
from linx.utils.tables import background_output, abundance_output
from linx.utils.deprecation import _REGISTRY, warn_deprecated
import linx.thermo as thermo
from linx.thermo import rho_EM_std_v, p_EM_std_v, nB
from linx.utils.special_funcs import zeta_3 
from linx.tau_n_vary_me import tau_n_fac_vary_me
from linx.utils.root_finder import chord_root_finder
from linx.utils.interpolation import interp
from linx.utils.memory_and_compile import cast_floats

_REGISTRY.append(("linx.abundances.AbundanceModel.__call__ (positional energy densities)", "1.2.0"))
_REGISTRY.append(("linx.abundances.AbundanceModel.__call__ (rho_NP_vec, P_NP_vec)", "1.2.0"))
_REGISTRY.append(("linx.abundances.AbundanceModel.__call__ (solver settings)", "1.1.0"))


class AbundanceModel(eqx.Module):
    """
    Abundance model and BBN abundance prediction.

    Attributes
    ----------
    nuclear_net : NuclearRates
        Nuclear network to be used for BBN prediction.
    weak_rates : WeakRates
        Weak rates for neutron-proton interconversion.
    species_dict : dict
        Dictionary of species considered in LINX.
    species_Z : list
        Number of protons in each species.
    species_N : list
        Number of neutrons in each species.
    species_A : list
        Atomic mass number of each species.
    species_excess_mass : list
        Excess mass (mass - A*amu) of each species.
    species_spin : list
        Spin of each species.
    species_binding_energy : list
        Binding energy of each species.
    throw : bool
        Whether to raise exceptions on solver failure.
    adjoint : diffrax adjoint
        Adjoint used to differentiate solves.
    rtol : float, optional
        Relative tolerance of the abundance solver. Default is `1e-6`.
    atol : float, optional
        Absolute tolerance of the abundance solver. Default is `1e-9`.
    solver : Diffrax ODE solver, optional
        The Diffrax ODE solver for the abundances. A stiff solver is
        recommended. Default is Kvaerno3(root_finder=chord_root_finder()).
    max_steps : int, optional
        Maximum number of steps taken by the abundance solver. Default is
        `4096`. 
    sampling_nTOp : int, optional
        Number of points to subdivide (`T_end`, `T_start`) for the
        neutron-proton interconversion rate interpolation table. Default
        is `150`.
    save_history : bool, optional
        If `True`, calls return the full Diffrax solution instead of the
        final yields. Default is `False`.
    interp_method : str, optional
        interpax interpolation method for the time and scale factor at
        `T_start` and `T_end`, and for the pressure in `get_t` / `get_a`.
        Default is 'linear'.
    ta_rtol, ta_atol : float, optional
        Tolerances of the `get_t` / `get_a` solves (time and scale factor
        from the energy densities). Defaults are `1e-8` and `1e-10`.
    ta_max_steps : int, optional
        Maximum number of steps of the `get_t` / `get_a` solves. Default
        is `4096`.
    ta_solver : Diffrax ODE solver, optional
        Solver of the `get_t` / `get_a` solves. Default is the Tsitouras'
        5/4 solver.
    QED : str, optional
        Source of the finite-temperature QED corrections in `get_t` / 
        `get_a`. 'tables' (default) interpolates the pretabulated 
        pressure and its derivatives from nudec_BSM (fastest; valid for 
        me = const.me). 'analytic' evaluates the integrals of Bennett 
        et al. (arXiv:1911.04504) and nudec_BSM v2, with smooth 
        derivatives at every order (recommended for second derivatives 
        or higher). A call with a BSM `me` always uses the integrals.
    """
    nuclear_net : nucl.NuclearRates
    weak_rates : wr.WeakRates
    species_dict : dict
    species_Z : list
    species_N : list
    species_A : list
    species_excess_mass : dict
    species_spin : list
    species_binding_energy : list
    throw : bool
    adjoint : type = eqx.field(static=True)
    rtol : float
    atol : float
    solver : "diffrax.AbstractSolver"
    max_steps : int
    sampling_nTOp : int
    save_history : bool
    interp_method : str
    ta_rtol : float
    ta_atol : float
    ta_max_steps : int
    ta_solver : "diffrax.AbstractSolver"
    QED : str

    def __init__(
        self, nuclear_net='key_recommended', weak_rates=wr.WeakRates(), throw=True, 
        adjoint=RecursiveCheckpointAdjoint, rtol=1e-6, atol=1e-9, solver=Kvaerno3(root_finder=chord_root_finder()), 
        max_steps=4096, sampling_nTOp=150, save_history=False, interp_method='linear', ta_rtol=1e-8, ta_atol=1e-10, 
        ta_max_steps=4096, ta_solver=Tsit5(), QED='tables'
    ):
        """
        Initialize the AbundanceModel with nuclear and weak rate networks.

        Parameters
        ----------
        nuclear_net : NuclearRates or str, optional
            Nuclear reaction network to be used for BBN calculations. This
            defines which nuclear reactions are included in the evolution.  
            Either linx.nuclear.NuclearRates instance, or one of the following:
            'np_only': Only n <-> p rates will be used. 
            'key_recommended': Recommended small reaction network (see arxiv:2604.16600)
            'key_PRIMAT_2018': PRIMAT 2018 small network rates, also used 
            by PRyMordial. 
            'key_YOF': YOF small network rates, also used by PRyMordial.
            'key_PRIMAT_2023': PRIMAT 2023 rates.
            'key_PArthENoPE': PArthENoPE rates. 
            'full_PRIMAT_2023': PRIMAT 2023 full network rates (unverified). 
            Defaults to 'key_recommended'.
        weak_rates : WeakRates, optional
            Weak interaction rates for neutron-proton interconversion.
            Defaults to standard WeakRates instance.
        throw : bool, optional
            If True, raise exceptions on solver failure. Default is True.
            Set to False for parameter scans where some combinations may fail.
        adjoint : diffrax adjoint object, optional
            Adjoint used to differentiate through solve objects.  Default is
            `diffrax.RecursiveCheckpointAdjoint` (for `jax.grad`); pass 
            `diffrax.ForwardMode` for forward mode (`jax.jvp`, `jax.jacfwd`).
        rtol : float, optional
            Relative tolerance of the abundance solver. Default is `1e-6`.
        atol : float, optional
            Absolute tolerance of the abundance solver. Default is `1e-9`.
        solver : Diffrax ODE solver, optional
            The Diffrax ODE solver for the abundances. A stiff solver is
            recommended. Default is the 3rd order Kvaerno solver.
        max_steps : int, optional
            Maximum number of steps taken by the abundance solver. Default is
            `4096`. 
        sampling_nTOp : int, optional
            Number of points to subdivide (`T_end`, `T_start`) for the
            neutron-proton interconversion rate interpolation table. Default
            is `150`.
        save_history : bool, optional
            If `True`, calls return the full Diffrax solution instead of the
            final yields. Default is `False`.
        interp_method : str, optional
            interpax interpolation method for the time and scale factor at
            `T_start` and `T_end`, and for the pressure in `get_t` / `get_a`.
            Default is 'linear'.
        ta_rtol, ta_atol : float, optional
            Tolerances of the `get_t` / `get_a` solves (time and scale factor
            from the energy densities). Defaults are `1e-8` and `1e-10`.
        ta_max_steps : int, optional
            Maximum number of steps of the `get_t` / `get_a` solves. Default
            is `4096`.
        ta_solver : Diffrax ODE solver, optional
            Solver of the `get_t` / `get_a` solves. Default is the Tsitouras'
            5/4 solver.
        QED : str, optional
            Source of the finite-temperature QED corrections in `get_t` / 
            `get_a`. 'tables' (default) interpolates the pretabulated 
            pressure and its derivatives from nudec_BSM (fastest; valid for 
            me = const.me). 'analytic' evaluates the integrals of Bennett 
            et al. (arXiv:1911.04504) and nudec_BSM v2, with smooth 
            derivatives at every order (recommended for second derivatives 
            or higher). A call with a BSM `me` always uses the integrals.
        Notes
        -----
        This constructor initializes the species dictionary, atomic properties
        (Z, N, A), masses, spins, binding energies, and excess masses for all
        nuclear species considered in the LINX package (n, p, d, t, He3, He4,
        Li6, Li7, Li8, Be7, He6, B8).
        """

        if isinstance(nuclear_net, str): # as opposed to a NuclearRates instance
            nuclear_net = nucl.NuclearRates(nuclear_net=nuclear_net)

        self.nuclear_net = nuclear_net
        self.weak_rates = weak_rates
        self.throw = throw
        self.adjoint = adjoint
        self.rtol = rtol
        self.atol = atol
        self.solver = solver
        self.max_steps = max_steps
        self.sampling_nTOp = sampling_nTOp
        self.save_history = save_history
        self.interp_method = interp_method
        self.ta_rtol = ta_rtol
        self.ta_atol = ta_atol
        self.ta_max_steps = ta_max_steps
        self.ta_solver = ta_solver
        if QED not in ('tables', 'analytic'):
            raise ValueError(f"QED must be 'tables' or 'analytic', got {QED!r}")
        self.QED = QED

        self.species_dict = {
            0:'n', 1:'p', 2:'d', 3:'t', 4:'He3', 5:'a', 6:'Li7', 7:'Be7', 
            8: 'Li6', 9: 'He6', 10: 'Li8', 11:'B8'
        }

        self.species_Z = jnp.array([0, 1, 1, 1, 2, 2, 3, 4, 3, 2, 3, 5])

        self.species_N = jnp.array([1, 0, 1, 2, 1, 2, 4, 3, 3, 4, 5, 3])

        self.species_A = self.species_Z + self.species_N 

        # in MeV
        self.species_excess_mass = jnp.array([
            8071.3171, 7288.9706, 13135.722, 14949.81, 
            14931.218, 2424.9156, 14907.105, 15769.,
            14086.8789, 17592.10, 20945.80, 22921.6
        ]) * 1e-3

        self.species_spin = jnp.array([
            1./2., 1./2., 1., 1./2., 1./2., 0.,
            3./2., 3./2., 1., 0., 2., 2.
        ])

        # in MeV
        self.species_binding_energy = (
            self.species_N * self.species_excess_mass[0]
            + self.species_Z * self.species_excess_mass[1]
            - self.species_excess_mass 
        )

    @cast_floats
    @eqx.filter_jit
    def __call__(
        self, bg_output = None, rho_g_vec=None, rho_nu_vec=None, rho_inert_vec=None, 
        P_inert_vec=None, a_vec=None, t_vec=None, 
        eta_fac=jnp.asarray(1., dtype=float), tau_n_fac=jnp.asarray(1., dtype=float), 
        nuclear_rates_q=None, me = const.me,
        xi_nu=jnp.asarray(0., dtype=float),
        Y_i=None, T_start=None, T_end=None, sampling_nTOp=None, 
        rtol=None, atol=None, solver=None,
        max_steps=None, save_history=None, rho_NP_vec=None, P_NP_vec=None
    ):
        """
        Calculate BBN abundance. 

        Parameters
        ----------
        bg_output : background_output, optional
            Output of a `BackgroundModel` call. Defaults to None to use 
            `Delta_Neff_init`=0; not used if thermodynamics vectors are not `None`.
        rho_g_vec : array, optional
            Energy density of photons in MeV^4.  Overwrites bg_output if passed.
        rho_nu_vec : array, optional
            Energy density of a single neutrino species in MeV^4 
            (all neutrinos assumed to have the same temperature). Overwrites bg_output 
            if passed.
        rho_inert_vec : array, optional
            Energy density of all new physics particles in MeV^4. Overwrites bg_output 
            if passed.
        P_inert_vec : array, optional
            Pressure of all new physics particles in MeV^4. Overwrites bg_output if 
            passed.
        a_vec : array, optional
            Scale factor. If `None` while other arrays are not `None`, will be computed 
            in function. 
        t_vec : array, optional
            Time in seconds. If `None` while other arrays are not `None`, will be 
            computed in function. 
        eta_fac : float, optional
            Rescaling factor for baryon-to-photon ratio, 1 for fiducial value 
            in `const.eta0` (or `const.Omegabh2`). 
        tau_n_fac : float, optional
            Rescaling factor for neutron decay lifetime, 1 for fiducial value 
            in `const.tau_n`. 
        nuclear_rates_q : array, optional
            q ~ N(0,1) specifies the nuclear rate in its log-normal 
            distribution. If not specified, will be taken to be `q = 0`. 
        me : float, optional
            Electron mass in MeV.  Defaults to `const.me`.  Overwritten by the value in 
            `bg_output` if that is used. 
        xi_nu : float, optional
            Electron-neutrino degeneracy parameter,
            `xi_nu = mu_nu_e / T_nu_e`, i.e. the lepton asymmetry chemical potential in 
            units of the neutrino temperature.  Positive values favour n -> p and 
            therefore lower Yp.  Defaults to 0. Does NOT backreact on `rho_nu_vec` /
            N_eff / H.
        Y_i : tuple of float, optional
            Initial abundances :math:`n_i/n_b` for species. Length must be equal to 
            `self.nuclear_net.max_i_species`. Must specify `T_start` and `T_end` if not 
            `None`. 
        T_start : float
            Temperature in MeV to start integration. Must specify `Y_i` and `T_end` if not 
            `None`, otherwise `const.T_start` used.  Overwritten by the value in `bg_output` 
            if that is used. 
        T_end : float
            Temperature in MeV to end integration. Overwritten by the value in `bg_output` 
            if that is used. 
        sampling_nTOp, rtol, atol, max_steps, solver, save_history : optional
            Deprecated; set them in `AbundanceModel(...)` instead. For now, if given,
            they override the model's values for this call.
        rho_NP_vec, P_NP_vec : optional
            Deprecated names of `rho_inert_vec` and `P_inert_vec`.

        Returns
        -------
        linx.utils.tables.abundance_output
            Equinox module with entries for all abundances, properties of the thermodynamics
            solve, and the full solution if `save_history`.

        """

        print('Compiling abundance model...')

        if any(x is not None for x in (sampling_nTOp, rtol, atol, solver, max_steps, save_history)):
            warn_deprecated(
                "Passing sampling_nTOp, rtol, atol, solver, max_steps or save_history "
                "to AbundanceModel.__call__", "0.2.0", "1.1.0", "AbundanceModel(...)"
            )
        sampling_nTOp = self.sampling_nTOp if sampling_nTOp is None else sampling_nTOp
        rtol = self.rtol if rtol is None else rtol
        atol = self.atol if atol is None else atol
        solver = self.solver if solver is None else solver
        max_steps = self.max_steps if max_steps is None else max_steps
        save_history = self.save_history if save_history is None else save_history

        if Y_i is not None: 
            if T_start is None: 
                raise TypeError('Specifying Y_i requires specifying a T_start')
        if T_start is not None: 
            if Y_i is None: 
                raise TypeError('Specifying T_start requires specifying Y_i')

        if nuclear_rates_q is None: 

            nuclear_rates_q = jnp.array(
                [0. for _ in self.nuclear_net.reactions]
            )

        if rho_NP_vec is not None or P_NP_vec is not None:
            warn_deprecated("Passing rho_NP_vec or P_NP_vec to AbundanceModel.__call__", 
                            "1.0.0", "1.2.0", "rho_inert_vec and P_inert_vec")
            rho_inert_vec = rho_NP_vec if rho_inert_vec is None else rho_inert_vec
            P_inert_vec = P_NP_vec if P_inert_vec is None else P_inert_vec

        slots = [bg_output, rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, a_vec, t_vec]
        empty = [i for i, x in enumerate(slots) if x is None]
        if eqx.is_array(bg_output) and empty:
            warn_deprecated("Passing energy densities to AbundanceModel.__call__ by position", 
                            "1.0.0", "1.2.0", "bg_output or keywords (rho_g_vec=..., ...)")
            del slots[empty[0]]
            rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, a_vec, t_vec = slots
            bg_output = None

        core = (rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec)
        output_passed = all(x is None for x in (*core, a_vec, t_vec))
        if not output_passed and any(x is None for x in core):
            raise TypeError(
                'Passing any of rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, '
                'a_vec or t_vec requires passing all of rho_g_vec, rho_nu_vec, '
                'rho_inert_vec and P_inert_vec'
            )
        if not output_passed:
            if t_vec is None: 
                t_vec = self.get_t(rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, me=me)

            if a_vec is None: 
                a_vec = self.get_a(rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, me=me)
        else:
            if bg_output is None: 
                bg_output = bg.BackgroundModel()()
            rho_g_vec = bg_output.rho_g_vec
            rho_nu_vec = bg_output.rho_nu_vec
            rho_inert_vec = bg_output.rho_inert_vec
            P_inert_vec = bg_output.P_inert_vec
            t_vec = bg_output.t_vec
            a_vec = bg_output.a_vec

            me = bg_output.me
            T_start = bg_output.T_start
            T_end = bg_output.T_end

        if T_start is None: 
            T_start  = const.T_start

        if T_end is None: 
            T_end  = const.T_end

        # check if the user has varied me, and adjust the neutron lifetime if so
        diff = jnp.abs(me - const.me)/const.me
        tau_n_fac = jnp.where(diff > 1e-5, tau_n_fac_vary_me(me), 1.) * tau_n_fac


        # These are in MeV
        T_g_vec  = thermo.T_g(rho_g_vec)
        T_nu_vec = thermo.T_nu(rho_nu_vec)

        # Sort by log(T_g) to handle non-monotonic temperature evolution
        # (e.g., in reheating scenarios). interpax.interp1d requires
        # monotonically increasing x coordinates.
        log_T_g_vec = jnp.log(T_g_vec)
        sort_idx = jnp.argsort(log_T_g_vec)
        log_T_g_sorted = log_T_g_vec[sort_idx]
        log_a_sorted = jnp.log(a_vec)[sort_idx]
        log_t_sorted = jnp.log(t_vec)[sort_idx]

        a_start = jnp.exp(
            interpax.interp1d(
                jnp.log(T_start),
                log_T_g_sorted,
                log_a_sorted,
                method=self.interp_method,
                extrap=True
            )
        )

        t_start = jnp.exp(
            interpax.interp1d(
                jnp.log(T_start),
                log_T_g_sorted,
                log_t_sorted,
                method=self.interp_method,
                extrap=True
            )
        )

        t_end = jnp.exp(
            interpax.interp1d(
                jnp.log(T_end),
                log_T_g_sorted,
                log_t_sorted,
                method=self.interp_method,
                extrap=True
            )
        )

        ##################################
        # Weak Rates                     #
        ##################################

        T_interval_nTOp, nTOp_frwrd, nTOp_bkwrd = self.weak_rates(
            jnp.array([T_g_vec, T_nu_vec]), 
            T_start=T_start, T_end=T_end, sampling_nTOp=sampling_nTOp,
            me=me, xi_nu=xi_nu
        )

        ##################################
        # Initialization of Abundances   #
        ##################################
        
        
        if Y_i is None: 
            # If not provided, initialized to const.T_start. 

            # Neutron and proton yields, based on rates. 
            Yn_i = nTOp_bkwrd[0] / (nTOp_frwrd[0] + nTOp_bkwrd[0])
            Yp_i = 1. - Yn_i 

            # Other elements start at statistical equilibrium. 
            n_CMB_start = thermo.n_massless_BE(T_start, 0., 2.)
            eta_T_start = nB(a_start, eta_fac=eta_fac) / n_CMB_start

            Y_YNSE = self.YNSE(Yn_i, Yp_i, const.T_start, eta_T_start, me) 

            Y_others_i = Y_YNSE[2:self.nuclear_net.max_i_species]

            Y_i = (Yn_i, Yp_i) + tuple(Y_others_i)

        if save_history: 
            saveat = SaveAt(dense=True) 
        else: 
            # Default SaveAt
            saveat = SaveAt(t1=True)

        # Precompute rate tables once, outside the ODE RHS.
        rate_tables = self.nuclear_net.precompute_rate_tables(nuclear_rates_q)
        sol = diffeqsolve(
            ODETerm(self.Y_prime), solver,
            t0=t_start, t1=t_end, dt0=None, y0=Y_i,
            args=(
                jnp.log(a_vec), jnp.log(t_vec), jnp.log(T_g_vec), T_interval_nTOp, 
                nTOp_frwrd, nTOp_bkwrd, eta_fac, tau_n_fac, rate_tables
            ),
            saveat=saveat,
            stepsize_controller=PIDController(
                rtol=rtol, atol=atol,
            ),
            max_steps=max_steps,
            throw=self.throw,
            adjoint=self.adjoint()
        )

        if save_history: 
            Y_f = jnp.array(sol.evaluate(t_end))
        else: 
            Y_f = jnp.array(sol.ys).flatten()
        return abundance_output(t_vec,
                                a_vec,
                                rho_g_vec,
                                rho_nu_vec,
                                rho_inert_vec,
                                P_inert_vec,
                                bg_output.Neff_vec if output_passed else None,
                                bg_output.Neff if output_passed else None,
                                
                                sol if save_history else None,
                                
                                Y_f[0], # n
                                Y_f[1], # p
                                Y_f[2], # d
                                Y_f[3], # t
                                Y_f[4], # 3He
                                Y_f[5], # 4He
                                Y_f[6], # Li7
                                Y_f[7], # Be7
                                Y_f[8] if self.nuclear_net.max_i_species==12 else None, # Li6
                                Y_f[9] if self.nuclear_net.max_i_species==12 else None, # He6
                                Y_f[10] if self.nuclear_net.max_i_species==12 else None, # Li8
                                Y_f[11] if self.nuclear_net.max_i_species==12 else None, # B8

                                Y_f[2]/Y_f[1], # D/H
                                Y_f[3]/Y_f[1], # t/H
                                Y_f[4]/Y_f[1], # 3He/H
                                4*Y_f[5], # helium 4 "mass fraction" (BBN convention)
                                1./(4*const.mH/const.mHe4*(1/(4*Y_f[5]) - 1) + 1), # helium 4 mass fraction (CMB convention)
                                Y_f[6]/Y_f[1], # 7Li/H
                                Y_f[7]/Y_f[1], # 7Be/H
                                Y_f[8]/Y_f[1] if self.nuclear_net.max_i_species==12 else None, # 6Li/H
                                Y_f[9]/Y_f[1] if self.nuclear_net.max_i_species==12 else None, # 6He/H
                                Y_f[10]/Y_f[1] if self.nuclear_net.max_i_species==12 else None, # 8Li/H
                                Y_f[11]/Y_f[1] if self.nuclear_net.max_i_species==12 else None, # 8B/H

                                Y_f # all yields
                                )

    @eqx.filter_jit
    def get_t(self, rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, me=const.me):
        """ 
        Time elapsed. 

        Parameters
        ----------
        rho_g_vec : array
            Energy density of photons. 
        rho_nu_vec : array
            Energy density of one species of neutrinos (assumed identical for all species). 
        rho_inert_vec : array
            Energy density of all new physics fluids. 
        P_inert_vec : array
            Pressure of all new physics fluids. 
        me : float, optional
            Electron mass in MeV.  Defaults to `const.me`.

        Returns
        -------
        array
            Array of times in seconds corresponding to physical parameters 
            above. Initial time taken to be 1 / (2H). 
        
        """

        T_g_vec  = thermo.T_g(rho_g_vec)

        rho_tot_vec = (
            rho_EM_std_v(T_g_vec, me=me, QED=self.QED) + 3 * rho_nu_vec + rho_inert_vec 
        )

        P_tot_vec = p_EM_std_v(T_g_vec, me=me, QED=self.QED) + 3 * (rho_nu_vec/3) + P_inert_vec

        # Sort by log(rho_tot) to handle non-monotonic energy density evolution
        # (e.g., in reheating scenarios)
        log_rho_tot_vec = jnp.log(rho_tot_vec)
        sort_idx_rho = jnp.argsort(log_rho_tot_vec)
        log_rho_sorted = log_rho_tot_vec[sort_idx_rho]
        log_P_sorted = jnp.log(P_tot_vec)[sort_idx_rho]

        def P_tot(rho_tot):

            return jnp.exp(
                interpax.interp1d(
                    jnp.log(rho_tot),
                    log_rho_sorted,
                    log_P_sorted,
                    method=self.interp_method,
                    extrap=True
                )
            )

        def dt_prime(rho_tot, t, args): 

            return 1. / (
                -3. * thermo.Hubble(rho_tot) *(rho_tot + P_tot(rho_tot))
            )

        rho_tot_init = rho_tot_vec[0]
        rho_tot_fin  = rho_tot_vec[-1]

        sol_t = diffeqsolve(
            ODETerm(dt_prime), self.ta_solver,
            t0=rho_tot_init, t1=rho_tot_fin,
            y0=1. / (2 * thermo.Hubble(rho_tot_init)),
            dt0=None, max_steps=self.ta_max_steps,
            saveat=SaveAt(ts=rho_tot_vec),
            stepsize_controller=PIDController(rtol=self.ta_rtol, atol=self.ta_atol),
            throw=self.throw,
            adjoint=self.adjoint()
        )

        return sol_t.ys

    @eqx.filter_jit
    def get_a(self, rho_g_vec, rho_nu_vec, rho_inert_vec, P_inert_vec, me=const.me): 
        """ 
        Scale factor. 

        Parameters
        ----------
        rho_g_vec : array
            Energy density of photons. 
        rho_nu_vec : array
            Energy density of one species of neutrinos (assumed identical for 
            all species). 
        rho_inert_vec : array
            Energy density of all new physics fluids. 
        P_inert_vec : array
            Pressure of all new physics fluids. 
        me : float, optional
            Electron mass in MeV.  Defaults to `const.me`.

        Returns
        -------
        array
            Array of scale factors corresponding to physical parameters above. 
            
        Notes
        -----
        The final entry `a[-1]` is given by `const.T0CMB / T_gamma[-1]`, where `const.T0CMB` is the CMB temperature measured today, and `T_gamma[-1]` is the temperature of photons in the last entry of `rho_g_vec`. In other words, we assume no subsequent entropy dump in the electromagnetic sector.
        
        """

        T_g_vec  = thermo.T_g(rho_g_vec)

        rho_tot_vec = (
            rho_EM_std_v(T_g_vec, me=me, QED=self.QED) + 3 * rho_nu_vec + rho_inert_vec 
        )  

        P_tot_vec = p_EM_std_v(T_g_vec, me=me, QED=self.QED) + 3 * (rho_nu_vec/3) + P_inert_vec

        # Sort by log(rho_tot) to handle non-monotonic energy density evolution
        # (e.g., in reheating scenarios)
        log_rho_tot_vec = jnp.log(rho_tot_vec)
        sort_idx_rho = jnp.argsort(log_rho_tot_vec)
        log_rho_sorted = log_rho_tot_vec[sort_idx_rho]
        log_P_sorted = jnp.log(P_tot_vec)[sort_idx_rho]

        def P_tot(rho_tot):

            return jnp.exp(
                interpax.interp1d(
                    jnp.log(rho_tot),
                    log_rho_sorted,
                    log_P_sorted,
                    method=self.interp_method,
                    extrap=True
                )
            )

        def dlna_prime(rho_tot, y, args): 

            return 1. / (-3. * (rho_tot + P_tot(rho_tot)))
        
        rho_tot_init = rho_tot_vec[0]
        rho_tot_fin  = rho_tot_vec[-1]

        # a_0 = 1 arbitrarily, will rescale later.
        sol_lna = diffeqsolve(
            ODETerm(dlna_prime), self.ta_solver,
            t0=rho_tot_init, t1=rho_tot_fin,
            y0=0., dt0=None, max_steps=self.ta_max_steps,
            saveat=SaveAt(ts=rho_tot_vec),
            stepsize_controller=PIDController(rtol=self.ta_rtol, atol=self.ta_atol),
            throw=self.throw,
            adjoint=self.adjoint()
        )

        a_fin = const.T0CMB / T_g_vec[-1] 

        a_vec = jnp.exp(sol_lna.ys)
        # Rescale so that the last a is given by T_g_vec[-1] / TCMB today. 
        a_vec = a_vec / a_vec[-1] * a_fin

        return a_vec


    @eqx.filter_jit
    def Y_prime(self, t, Y, args):
        """Returns :math:`dY_i/dt` for this abundance model. 

        Parameters
        ----------
        t : float 
            Time at which to evaluate :math:`dY_i/dt`.
        Y : array
            Array of abundances for evaluating :math:`dY_i/dt`. 
        args : tuple of arrays
            Other relevant information for evaluating the derivative. 
            These are respectively, 
            0) an array of scale factors; 
            1) an array of times; 
            2) an array of EM sector temperatures; 
            3) an array representing the abscissa of EM sector temperatures 
            for evaluating weak rates; 
            4) an array of n -> p rates to interpolate over; 
            5) an array of p -> n rates to interpolate over; 
            6) the rescaling factor for baryon-to-photon ratio `eta_fac`; 
            7) the rescaling factor for neutron decay lifetime `tau_n_fac` and 
            8) the pre-computed rate tables, `rate_tables` (built once from nuclear_rates_q) 

        Returns
        -------
        array
            :math:`dY_i/dt` at the given time and at the present abundance levels.
        
        """

        log_a_vec_in    = args[0]
        log_t_vec_in    = args[1]
        log_T_g_vec_in  = args[2]
        T_interval_in = args[3]
        nTOp_frwrd_vec_in = args[4]
        nTOp_bkwrd_vec_in = args[5]
        eta_fac = args[6]
        tau_n_fac = args[7] 
        rate_tables = args[8]
        
        log_t = jnp.log(t)

        a = jnp.exp(interp(
            log_t, log_t_vec_in, log_a_vec_in,
            left=log_a_vec_in[0], right=log_a_vec_in[-1]
        ))
        
        # Baryon density rescaled by eta_fac. 
        n0B = eta_fac*const.n0CMB*const.eta0
        rho0BmaOvermB = ma * n0B
        # number density times amu. 
        rhoBBN = rho0BmaOvermB * const.MeV4_to_gcmm3/a**3 

        T_t = jnp.exp(interp(
            log_t, log_t_vec_in, log_T_g_vec_in, left=log_T_g_vec_in[0],right=log_T_g_vec_in[-1]
        ))

        dY = self.nuclear_net(
            Y, T_t, rhoBBN, T_interval_in, nTOp_frwrd_vec_in,
            nTOp_bkwrd_vec_in, tau_n_fac=tau_n_fac, 
            rate_tables = rate_tables
        )

        return dY

    def YNSE(self, Yn, Yp, T, eta, me=const.me): 
        """
        Nuclear statistical equilibrium yields for all species. 

        Parameters
        ----------
        Yn : float
            The yield :math:`n_n / n_b` of free neutrons. 
        Yp : float
            The yield :math:`n_p / n_b` of free protons. 
        T : float
            The temperature of the baryons in MeV.
        eta : float
            The baryon-to-photon ratio. 
        me: float, optional
            Electron mass in MeV.  Defaults to const.me

        Returns
        -------
        array
            Yields for all species considered in LINX (13 of them). 
        """

        species_mass = (
            self.species_A * ma + self.species_excess_mass - self.species_Z * me
        )

        A32Overmn = (
            species_mass / (
                mn**(self.species_A - self.species_Z) 
                * mp**self.species_Z
            )
        )**(3/2)

        return (
            (2 * self.species_spin + 1) * zeta_3**(self.species_A-1) 
            * jnp.pi**((1-self.species_A)/2) * 2**((3*self.species_A-5)/2) 
            * A32Overmn * T**(3/2*(self.species_A-1)) 
            * eta**(self.species_A-1) * Yp**self.species_Z 
            * Yn**(self.species_A-self.species_Z) 
            * jnp.exp(self.species_binding_energy / T)
        )

