import equinox as eqx
import jax.numpy as jnp
import numpy as np

from linx.utils.deprecation import _REGISTRY, deprecated, warn_deprecated

_BACKGROUND_FIELDS = "the named fields (.t_vec, .a_vec, .rho_g_vec, ..., .Neff_vec)"
_ABUNDANCE_FIELDS = "the named fields (.Yn, .Yproton, .DH, .YpBBN, ...) or .Y_vec"

class background_output(eqx.Module):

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
    rho_extra_vec : jnp.array
    P_extra_vec : jnp.array 
    Neff_vec : jnp.array
    Neff : float

    # deprecation warning for the old tuple returns
    def _as_tuple(self):
        return (self.t_vec, self.a_vec, self.rho_g_vec, self.rho_nu_vec,
                self.rho_extra_vec, self.P_extra_vec, self.Neff_vec)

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
    
    t_vec : jnp.array
    a_vec : jnp.array
    rho_g_vec : jnp.array
    rho_nu_vec : jnp.array
    rho_extra_vec : jnp.array
    P_extra_vec : jnp.array 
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
    YBe8 : float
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
    Be8H : float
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


