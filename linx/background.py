import jax
import jax.numpy as jnp
from jax import vmap

import equinox as eqx

from diffrax import diffeqsolve, ODETerm, Tsit5, PIDController, SaveAt, Event, RecursiveCheckpointAdjoint

import linx.thermo as thermo
import linx.const as const 
from linx.utils.tables import background_output
from linx.utils.memory_and_compile import cast_floats
from linx.utils.deprecation import _REGISTRY, warn_deprecated

_REGISTRY.append(("linx.background.BackgroundModel.__call__ (solver settings)", "1.1.0"))

rho_massless_BE_v = vmap(
    thermo.rho_massless_BE, in_axes=(0, None, None)
)
rho_massless_FD_v = vmap(
    thermo.rho_massless_FD, in_axes=(0, None, None)
)

class BackgroundModel(eqx.Module):
    """Background model.

    Attributes
    ----------
    decoupled : bool, optional
        Whether neutrinos are always decoupled. Default is `False`.
    use_FD : bool, optional
        Whether to use Fermi-Dirac statistics for neutrinos, or a Maxwell-Boltzmann distribution. Default is `True`.
    collision_me : bool, optional
        Finite electron mass correction in energy transfer collision terms. Default is `True`.
    LO : bool, optional
        Whether to use leading order QED correction. Default is `True`.
    NLO : bool, optional
        Whether to use next-to-leading order QED correction. Default is True.
    QED : str, optional
        Source of the finite-temperature QED corrections. 'tables' (default) interpolates 
        the pretabulated pressure and its derivatives from nudec_BSM (fastest; valid for 
        me = const.me). 'analytic' evaluates the integrals of Bennett et al. 
        (arXiv:1911.04504) and nudec_BSM v2, with smooth derivatives at every order 
        (recommended for second derivatives or higher). A call with a BSM `me` always 
        uses the integrals.
    max_steps : int, optional
        Max number of steps for background solve.  Default is 512.
    n_out: int, optional
        Number of points log-spaced on interpolation grid of thermodynamics solution.  
        Default is 512.  It is recommended you raise this to 1024 or more if you need
        LINX gradients.
    rtol : float, optional
        Relative tolerance of the background solver. Default is `1e-8`.
    atol : float, optional
        Absolute tolerance of the background solver. Default is `1e-10`.
    solver : Diffrax ODE solver, optional
        The Diffrax ODE solver to use. Default is the Tsitouras' 5/4 solver.    
    throw : bool, optional
        Whether to raise exceptions on solver failure. Default is `True`.
        Set to `False` for parameter scans where some combinations may fail.
    adjoint : diffrax adjoint object, optional
        Adjoint used to differentiate the solve. Default is
        `diffrax.RecursiveCheckpointAdjoint` (reverse mode).
    """

    decoupled : bool
    use_FD : bool
    collision_me : bool
    LO : bool
    NLO : bool
    max_steps : int
    n_out : int
    rtol : float
    atol : float
    solver : "diffrax.AbstractSolver"
    throw : bool
    adjoint : type = eqx.field(static=True)
    QED : str



    def __init__(self, decoupled=False, use_FD=True, collision_me=True, LO=True, NLO = True, throw=True, max_steps=512, n_out=512, adjoint=RecursiveCheckpointAdjoint, rtol=1e-8, atol=1e-10, solver=Tsit5(), QED='tables'):

        """
        Initialize the BackgroundModel with thermodynamic options.

        Parameters
        ----------
        decoupled : bool, optional
            If True, neutrinos are always decoupled. Default is False.
        use_FD : bool, optional
            If True, use Fermi-Dirac statistics for neutrinos. Default is True.
        collision_me : bool, optional
            If True, include finite electron mass corrections in collision terms.
            Default is True.
        LO : bool, optional
            If True, include leading order QED corrections. Default is True.
        NLO : bool, optional
            If True, include next-to-leading order QED corrections. Default is True.
        max_steps : int, optional
            Max number of steps for background solve.  Default is 512.
        n_out: int, optional
            Number of log-spaced points on interpolation grid of thermodynamics solution.  
            Default is 512.  It is recommended you raise this to 1024 or more if you need
            LINX gradients.
        rtol : float, optional
            Relative tolerance of the background solver. Default is `1e-8`.
        atol : float, optional
            Absolute tolerance of the background solver. Default is `1e-10`.
        solver : Diffrax ODE solver, optional
            The Diffrax ODE solver to use. A stiff solver is recommended. 
            Default is the Tsitouras' 5/4 solver. 
        throw : bool, optional
            If True, raise exceptions on solver failure. Default is True.
            Set to False for parameter scans where some combinations may fail.
        adjoint : diffrax adjoint, optional
            Adjoint used to differentiate through solve objects.  Default is
            `diffrax.RecursiveCheckpointAdjoint` (for `jax.grad`); pass 
            `diffrax.ForwardMode` for forward mode (`jax.jvp`, `jax.jacfwd`).
        QED : str, optional
            Source of the finite-temperature QED corrections. 'tables' (default) interpolates 
            the pretabulated pressure and its derivatives from nudec_BSM (fastest; valid for 
            me = const.me). 'analytic' evaluates the integrals of Bennett et al. 
            (arXiv:1911.04504) and nudec_BSM v2, with smooth derivatives at every order 
            (recommended for second derivatives or higher). A call with a BSM `me` always 
            uses the integrals.
        """
        if QED not in ('tables', 'analytic'):
            raise ValueError(f"QED must be 'tables' or 'analytic', got {QED!r}")

        self.decoupled = decoupled
        self.use_FD = use_FD
        self.collision_me = collision_me
        self.LO = LO
        self.NLO = NLO
        self.max_steps = max_steps
        self.n_out = n_out
        self.rtol = rtol
        self.atol = atol
        self.solver = solver
        self.throw = throw
        self.adjoint = adjoint
        self.QED = QED

    @cast_floats
    @eqx.filter_jit()
    def __call__(
        self, Delt_Neff_init=jnp.asarray(0., dtype=float), T_start=const.T_start, 
        T_end=const.T_end,  me=const.me, rtol=None, atol=None,
        solver=None,
    ): 
        """ Calculate thermodynamics given an initial :math:`\\Delta N_\\mathrm{eff}`.

        Parameters
        ----------
        Delt_Neff_init : float, optional
            Initial :math:`\\Delta N_\\mathrm{eff}`.  Can be positive or negative.  
            Default is 0 (no extra radiation).
        T_start : float, optional
            Initial EM (and neutrino) temperature. Default is `const.T_start`. 
        T_end : float, optional
            Final EM temperature to terminate integration at. Default is
            `const.T_end`. 
        me : float, optional
            Electron mass in MeV.  Defaults to `const.me`.
        rtol, atol, solver : optional
            Deprecated relative and absolute tolerance of the background solver, 
            or Diffrax ODE solver to use.  Set these during initialization.  For 
            now, these override the model's values for this call, but will trigger
            recompilation.

        Returns
        -------
        t_vec : array_like
            Times in s at which thermodynamics are saved.
        a_vec : array_like
            Scale factor at each point in time.
        rho_g_vec : array_like
            Energy density of photons in MeV^4 at each point in time.
        rho_nu_vec : array_like
            Energy density of one species of neutrinos in MeV^4 at each point in time.
        rho_inert_vec : array_like
            Energy density in MeV^4 of extra species at each point in time.
        """
        print('`\\         /´  ||||        ||||  |||||     ||||  ||||   ||||')
        print(' /\\_______/\\   ||||        ||||  |||||||   ||||   |||| ||||') 
        print(' ) __` ´__ (   ||||        ||||  |||| |||| ||||    |||||||')
        print('/  `-|_|-´  \\  ||||        ||||  ||||  |||| |||    ||||||| ')
        print('/   (_x_)   \\  ||||||||||  ||||  ||||   |||||||   |||| ||||')
        print('  )  `-´  (    ||||||||||  ||||  ||||    ||||||  ||||   ||||')
        print(' ')

        print('Compiling thermodynamics model...')

        if rtol is not None or atol is not None or solver is not None:
            warn_deprecated(
                "Passing rtol, atol or solver to BackgroundModel.__call__", 
                "0.2.0", "1.1.0", "BackgroundModel(...)"
            )
        rtol = self.rtol if rtol is None else rtol
        atol = self.atol if atol is None else atol
        solver = self.solver if solver is None else solver

        lna_init = 0. 
        T_EM_init = T_start
        T_nu_init = T_EM_init 

        rho_extra_init = (7/8) * (4/11)**(4/3) * (
            thermo.rho_massless_BE(T_EM_init, 0., 2)
        ) * Delt_Neff_init

        Y0 = (lna_init, T_EM_init, T_nu_init)

        # use parametric form to estimate correct start
        # time given T_start, assuming T ~ t^(-1/2) and
        # initial g_* is 10.75
        t0 = (1.5/T_start * 10.75**(-1./4))**2
        
        def T_EM_check(t, y, args, **kwargs): 
            return y[1] < T_end
            
        sol = diffeqsolve(
            ODETerm(self.dY), solver, args=(lna_init, rho_extra_init, me),
            t0 = t0, t1=jnp.inf, dt0=None, y0=Y0, 
            saveat=SaveAt(t0=True, t1=True, dense=True), event=Event(T_EM_check),
            stepsize_controller=PIDController(
                rtol=rtol, atol=atol
            ), 
            max_steps=self.max_steps,
            throw=self.throw,
            adjoint=self.adjoint()
        )

        t_vec = jnp.exp(jnp.linspace(
            jnp.log(sol.ts[0]), jnp.log(sol.ts[-1]), self.n_out
            ))
        t_vec = t_vec.at[0].set(sol.ts[0]).at[-1].set(sol.ts[-1])
        lna_vec, T_EM_vec, T_nu_vec = jax.vmap(sol.evaluate)(t_vec)

        a_vec = jnp.exp(lna_vec)
        rho_g_vec = rho_massless_BE_v(T_EM_vec, 0., 2)
        rho_nu_vec = rho_massless_FD_v(T_nu_vec, 0., 2)
        
        # Trivial relation between rho_extra and a. 
        rho_inert_vec = rho_extra_init * (jnp.exp(lna_init)**4 / a_vec**4)

        # Rescale a so that the present day CMB temperature is correct.
        final_a = const.T0CMB / T_EM_vec[-1]
        a_vec  *= final_a / a_vec[-1]

        # old version -- used first step of solve and not initial a
        # rho_inert_vec = rho_extra_init * (a_vec[0]**4 / a_vec**4)

        P_inert_vec = rho_inert_vec / 3

        T_g_vec  = thermo.T_g(rho_g_vec)
        rho_tot_vec = (
            thermo.rho_EM_std_v(T_g_vec, me=me, QED=self.QED) + 3 * rho_nu_vec + rho_inert_vec 
        ) 

        Neff_vec = thermo.N_eff(rho_tot_vec, rho_g_vec)

        # as arrays, so AbundanceModel does not recompile for each new value
        Delt_Neff_init = jnp.asarray(Delt_Neff_init, dtype=float)
        T_start = jnp.asarray(T_start, dtype=float)
        T_end = jnp.asarray(T_end, dtype=float)
        me = jnp.asarray(me, dtype=float)
        
        return background_output(self.decoupled,
                                self.use_FD,
                                self.collision_me,
                                self.LO,
                                self.NLO,
                                self.max_steps,
                                self.n_out,
                                self.rtol,
                                self.atol,
                                self.solver,
                                self.throw,
                                self.adjoint,
                                self.QED,
                                Delt_Neff_init,
                                T_start, 
                                T_end,  
                                me,
                                t_vec, 
                                a_vec, 
                                rho_g_vec, 
                                rho_nu_vec, 
                                rho_inert_vec, 
                                P_inert_vec, 
                                Neff_vec, 
                                Neff_vec[-1]
                            )
    
    @eqx.filter_jit
    def dY(self, t, Y, args): 
        """ Differential equation for background quantities. 

        Parameters
        ----------
        t : float
            Time in s.  
        Y : tuple of floats
            The values of :math:`\\log a`, :math:`T_\\gamma` and :math:`T_\\nu`. 
        args : tuple of floats
            The initial value of :math:`\\log a`, and the initial energy density in MeV^4 of the extra inert relativistic species.

        Returns
        -------
        The time derivative of the quantities specified in `Y`. 
        """

        lna, T_g, T_nu = Y
        lna_init, rho_extra_init, me = args

        rho_EM = thermo.rho_EM_std(T_g, me=me, LO=self.LO, NLO=self.NLO, QED=self.QED)
        rho_plus_p_EM = thermo.rho_plus_p_EM_std(T_g, me=me, LO=self.LO, NLO=self.NLO, QED=self.QED)
        drho_EM_dT_g = thermo.drho_EM_dT_g_std(T_g, me=me, LO=self.LO, NLO=self.NLO, QED=self.QED)

        rho_nu = 3*thermo.rho_nue_std(T_nu)
        rho_plus_p_nu = (4/3) * rho_nu
        drho_nu_dT_nu = 3*thermo.drho_nue_dT_nue_std(T_nu)

        rho_extra = rho_extra_init * jnp.exp(lna_init)**4 / jnp.exp(lna)**4 

        H = thermo.Hubble(rho_EM + rho_nu + rho_extra)

        C_rho_nue, C_rho_numu, C_n_nue, C_n_numu = thermo.collision_terms_std(
            T_g, T_nu, T_nu, me=me, decoupled=self.decoupled, use_FD=self.use_FD, collision_me=self.collision_me
        )

        drho_EM_dt = -3 * H * rho_plus_p_EM - C_rho_nue - 2*C_rho_numu
        drho_nu_dt  = -3 * H * rho_plus_p_nu + C_rho_nue + 2*C_rho_numu

        dT_g_dt = drho_EM_dt / drho_EM_dT_g
        dT_nu_dt = drho_nu_dt / drho_nu_dT_nu

        #P_e = thermo.rho_nue_std(T_g, me=me) / 3
        #dndt_e = C_n_nue(T_g, T_nu, T_nu, me=me, decoupled=self.decoupled, use_FD=self.use_FD, collision_me=self.collision_me)
        
        #dmue_dt = -(-3.* H *( (thermo.rho_nue_std+P_e) * thermo.dn_nue_dT_nue_std - thermo.n_nue_std * thermo.drho_nue_dT_nue_std) + thermo.dn_nue_dT_nue_std * thermo.drho_nue_dT_nue_std - thermo.drho_nue_dT_nue_std * dndt_e )/(thermo.dn_nue_dmu_nue_std * thermo.drho_nue_dT_nue_std - thermo.dn_nue_dT_nue_std * thermo.drho_nue_dmu_nue_std)
        
        
        #P_mu = thermo.rho_numt_std(T_nu, me=me) / 3
        #dndt_mu = C_n_numu(T_g, T_nu, T_nu, me=me, decoupled=self.decoupled, use_FD=self.use_FD, collision_me=self.collision_me)

        #dmunu_dt = -(-3.*H*( (thermo.rho_numt_std+P_mu)* thermo.dn_numt_dT_numt_std - thermo.n_numt.std * thermo.drho_numt_dT_numt_std) + thermo.dn_numt_dT_numt_std * thermo.drho_numt_dT_numt_std - thermo.drho_numt_dT_numt_std * dndt_mu )/(thermo.dn_numt_dmu_numt_std * thermo.drho_numt_dT_numt_std - thermo.dn_numt_dT_numt_std * thermo.drho_numt_dmu_numt_std)

        return H, dT_g_dt, dT_nu_dt 
        #return H, dT_g_dt, dT_nu_dt, dmue_dt, dmunu_dt
