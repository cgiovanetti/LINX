import pytest
import os
import sys

import numpy as np

import jax 
from jax import numpy as jnp
from jax import vmap


file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(file_dir+'/..')
 
from linx.background import BackgroundModel
from linx.abundances import AbundanceModel
import linx.nuclear as nucl


thermo_model_DNeff = BackgroundModel()


abundance_model_PRIMAT_2018 = AbundanceModel(
    nucl.NuclearRates(nuclear_net='key_PRIMAT_2018'), rtol=1e-6, sampling_nTOp=150
)


@pytest.fixture
def sample_inputs():
    t_vec_ref, a_vec_ref, rho_g_vec, rho_nu_vec, rho_NP_vec, P_NP_vec, Neff_vec = thermo_model_DNeff(0.)
    
    return t_vec_ref, a_vec_ref, rho_g_vec, rho_nu_vec, rho_NP_vec, P_NP_vec, Neff_vec 

@pytest.fixture
def reference_values():
    return np.array([
        3.0444,    # Neff
        0.2471,    # Y_p
        2.4386,    # D_over_H_e5
        1.0385,    # He3_over_H_e5
        5.5503     # Li7_over_H_e10
    ])

# Test function
def test_abundance_model_PRIMAT_2018(sample_inputs, reference_values):
    t_vec_ref, a_vec_ref, rho_g_vec, rho_nu_vec, rho_NP_vec, P_NP_vec, Neff_vec = sample_inputs

    # Call the function
    res_raw = abundance_model_PRIMAT_2018(
        rho_g_vec, 
        rho_nu_vec, 
        rho_NP_vec,
        P_NP_vec,
        t_vec=t_vec_ref,
        a_vec=a_vec_ref
    )

    # Extract variables from the result
    Neff = Neff_vec[-1]
    res = (Neff, ) + tuple(res_raw)

    Neff = res[0]
    Y_p = res[6] * 4.
    D_over_H_e5 = res[3] / res[2] * 1e5
    He3_over_H_e5 = (res[4] + res[5]) / res[2] * 1e5
    Li7_over_H_e10 = (res[7] + res[8]) / res[2] * 1e10

    # Combine results into an array for comparison
    results = np.array([Neff, Y_p, D_over_H_e5, He3_over_H_e5, Li7_over_H_e10])

    # Perform a single np.allclose comparison
    assert np.allclose(results, reference_values, rtol=1e-3)


@pytest.fixture
def modax():
    modax = pytest.importorskip("modax")
    from modax.device import available
    if not available():
        pytest.skip("no device for modax: set MODAX_TARGET=cpu without a GPU")
    return modax


def test_modax_background(modax):
    """The modax background against diffrax's: the times, scale factors and neutrino densities at its temperatures."""
    Delt_Neff = jnp.array([0., 3., -1.5])
    ours = vmap(BackgroundModel(solver='modax'))(Delt_Neff)
    theirs = vmap(BackgroundModel(n_out=4096))(Delt_Neff)

    assert np.allclose(ours[6][:, -1], theirs[6][:, -1], rtol=0., atol=2e-5)
    for i in range(len(Delt_Neff)):
        x, x_ref = -np.log(ours[2][i]), -np.log(theirs[2][i])
        inside = x < x_ref[-1]
        for k in (0, 1, 3):
            assert np.allclose(
                np.log(ours[k][i])[inside], np.interp(x[inside], x_ref, np.log(theirs[k][i])),
                rtol=0., atol=2e-5
            )


def yields(background, abundances):
    """All of LINX as a function of numbers: Delt_Neff, eta_fac, tau_n_fac, and one value for every rate's q."""
    def one(Delt_Neff, eta_fac, tau_n_fac, q):
        t_vec, a_vec, *densities, _ = background(Delt_Neff)
        return abundances(
            *densities, t_vec=t_vec, a_vec=a_vec, eta_fac=eta_fac, tau_n_fac=tau_n_fac,
            nuclear_rates_q=q * jnp.ones(12)
        )
    return one


def modax_yields():
    return yields(
        BackgroundModel(solver='modax'),
        AbundanceModel('key_PRIMAT_2023', solver='modax', rtol=1e-7, atol=1e-11, max_steps=65536)
    )


def test_modax_abundances(modax):
    """All of LINX in modax against diffrax's with fine weak rates, over a batch."""
    x = jnp.array([[0., 1., 1., 0.], [2., 0.97, 1.001, 1.], [-1., 1.03, 0.999, -1.]]).T
    theirs = yields(BackgroundModel(), AbundanceModel('key_PRIMAT_2023', sampling_nTOp=600, max_steps=65536))
    assert np.allclose(vmap(modax_yields())(*x), vmap(theirs)(*x), rtol=5e-4)


@pytest.mark.slow
def test_modax_derivative(modax):
    """Deuterium's derivative along both the background's and the network's parameters, against differences."""
    ours = modax_yields()
    deuterium = lambda e: ours(e, 1. + e, 1., 0.)[2]
    slope = (deuterium(1e-2) - deuterium(-1e-2)) / 2e-2
    assert np.isclose(jax.jvp(deuterium, (0.,), (1.,))[1], slope, rtol=1e-3)
    assert np.isclose(jax.grad(modax.by_forward_mode(deuterium))(0.), slope, rtol=1e-3)
