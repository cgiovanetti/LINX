import equinox as eqx
import jax.numpy as jnp
import numpy as np

from linx.utils.deprecation import _REGISTRY, deprecated, warn_deprecated

_BACKGROUND_FIELDS = "the named fields (.t_vec, .a_vec, .rho_g_vec, ..., .Neff_vec)"
_ABUNDANCE_FIELDS = "the named fields (.Yn, .Yproton, .DH, .YpBBN, ...) or .abundances"

class background_output(eqx.Module):
    """
    Output of a `BackgroundModel` call.

    Attributes
    ----------
    decoupled, use_FD, collision_me, LO, NLO, max_steps, n_out, rtol, atol, solver, throw, adjoint, QED
        Settings of the `BackgroundModel` that produced this output; see 
        `linx.background.BackgroundModel`. 
    Delt_Neff_init : float
        Initial :math:`\\Delta N_\\mathrm{eff}` of the inert species. This is not the
        final shift in :math:`N_\\mathrm{eff}`; see `Neff`. 
    T_start : float
        Initial EM (and neutrino) temperature in MeV. 
    T_end : float
        Final EM temperature in MeV. 
    me : float
        Electron mass in MeV. 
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
    P_inert_vec : array_like
        Pressure in MeV^4 of extra species at each point in time.
    Neff_vec : array_like
        :math:`N_\\mathrm{eff}` at each point in time.
    Neff : float
        Final value of :math:`N_\\mathrm{eff}`, `Neff_vec[-1]`.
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

    Delt_Neff_init : float
    T_start : float
    T_end : float  
    me : float 

    t_vec : jnp.array
    a_vec : jnp.array
    rho_g_vec : jnp.array
    rho_nu_vec : jnp.array
    rho_inert_vec : jnp.array
    P_inert_vec : jnp.array 
    Neff_vec : jnp.array
    Neff : float

    # deprecation warning for the old tuple returns
    def _as_tuple(self):
        return (self.t_vec, self.a_vec, self.rho_g_vec, self.rho_nu_vec,
                self.rho_inert_vec, self.P_inert_vec, self.Neff_vec)

    @deprecated("1.0.0", "1.2.0", _BACKGROUND_FIELDS)
    def __iter__(self):
        return iter(self._as_tuple())

    @deprecated("1.0.0", "1.2.0", _BACKGROUND_FIELDS)
    def __getitem__(self, i):
        return self._as_tuple()[i]

    def __len__(self):
        return len(self._as_tuple())

# AbundanceModel(save_history=True) used to return the diffrax Solution
_SOLUTION_ATTRS = ("evaluate", "derivative", "t0", "t1", "ts", "ys", "stats", "result")
_REGISTRY.append(("linx.utils.tables.abundance_output (diffrax.Solution attributes)", "1.2.0"))

class abundance_output(eqx.Module):
    """
    Output of an `AbundanceModel` call.

    Yields `Y` are number densities relative to baryons, :math:`n_i/n_b`, at the end 
    of the solve; entries ending in `H` are number densities relative to protons. No 
    later decays are included, e.g. the observed 7Li/H is `Li7H + Be7H`, and 3He/H is 
    `He3H + TH`. 

    Attributes
    ----------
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
    P_inert_vec : array_like
        Pressure in MeV^4 of extra species at each point in time.
    Neff_vec : array_like or None
        :math:`N_\\mathrm{eff}` at each point in time. `None` if energy densities were 
        passed instead of a `background_output`. 
    Neff : float or None
        Final value of :math:`N_\\mathrm{eff}`. `None` in the same case as `Neff_vec`. 
    history : diffrax.Solution or None
        Full solution of the abundance solve, which can be evaluated at a time in s with 
        `history.evaluate(t)`. `None` unless `save_history` is `True`. 
    Yn, Yproton, Yd, Yt, YHe3, YHe4, YLi7, YBe7 : float
        Yields of n, p, d, t, 3He, 4He, 7Li and 7Be.
    YLi6, YHe6, YLi8, YB8 : float or None
        Yields of 6Li, 6He, 8Li and 8B. `None` unless using a 12-species network. 
    DH, TH, He3H, Li7H, Be7H : float
        d/H, t/H, 3He/H, 7Li/H and 7Be/H.
    YpBBN : float
        Helium-4 mass fraction in the BBN convention, `4 * YHe4`.
    YpCMB : float
        Helium-4 mass fraction in the CMB convention, which uses the true masses of 
        hydrogen and helium-4. 
    Li6H, He6H, Li8H, B8H : float or None
        6Li/H, 6He/H, 8Li/H and 8B/H. `None` unless using a 12-species network. 
    abundances : array_like
        Yields of all species in the network, in the order of 
        `AbundanceModel.species_dict`. 
    """
    
    t_vec : jnp.array
    a_vec : jnp.array
    rho_g_vec : jnp.array
    rho_nu_vec : jnp.array
    rho_inert_vec : jnp.array
    P_inert_vec : jnp.array 
    Neff_vec : jnp.array
    Neff : float

    history : "diffrax.Solution"

    Yn : float
    Yproton : float
    Yd : float
    Yt : float
    YHe3 : float
    YHe4 : float
    YLi7 : float
    YBe7 : float
    YLi6 : float
    YHe6 : float
    YLi8 : float
    YB8 : float

    DH : float
    TH : float
    He3H : float
    YpBBN : float
    YpCMB : float
    Li7H : float
    Be7H : float
    Li6H : float
    He6H : float
    Li8H : float
    B8H : float

    abundances : jnp.array # all abundances
 
    # deprecation warnings for old array output
    @deprecated("1.0.0", "1.2.0", _ABUNDANCE_FIELDS)
    def __iter__(self):
        return iter(self.abundances)

    @deprecated("1.0.0", "1.2.0", _ABUNDANCE_FIELDS)
    def __getitem__(self, i):
        return self.abundances[i]

    @deprecated("1.0.0", "1.2.0", _ABUNDANCE_FIELDS)
    def __array__(self, dtype=None, copy=None):
        return np.array(self.abundances, dtype=dtype)

    def __len__(self):
        return len(self.abundances)

    def __getattr__(self, name):
        if name in _SOLUTION_ATTRS and self.history is not None:
            warn_deprecated(f"abundance_output.{name}", "1.0.0", "1.2.0", f".history.{name}")
            return getattr(self.history, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


