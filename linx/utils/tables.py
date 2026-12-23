import equinox as eqx
import jax.numpy as jnp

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


