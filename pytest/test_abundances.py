import pytest
import os
import sys

import numpy as np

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
    out = thermo_model_DNeff(0.)
    return out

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

    # Call the function
    abd_res = abundance_model_PRIMAT_2018(
        sample_inputs
    )

    # Extract variables from the result
    Neff = sample_inputs.Neff

    Y_p = abd_res.YpBBN
    D_over_H_e5 = abd_res.DH * 1e5
    He3_over_H_e5 = (abd_res.He3H + abd_res.TH) * 1e5
    Li7_over_H_e10 = (abd_res.Li7H + abd_res.Be7H) * 1e10

    # Combine results into an array for comparison
    results = np.array([Neff, Y_p, D_over_H_e5, He3_over_H_e5, Li7_over_H_e10])

    # Perform a single np.allclose comparison
    assert np.allclose(results, reference_values, rtol=1e-3)

