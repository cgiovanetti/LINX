import diffrax
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
import optimistix as optx


class GuardedVeryChord(diffrax.VeryChord):
    """
    Overwrites diffrax.VeryChord with a corrected convergence check and a
    divergence guard.

    Convergence check includes the fix at diffrax#754; this has been merged
    into diffrax main but is not available in any PyPI version.  This 
    functionality will be removed from HyRex after the next diffrax release.

    Diffrax also occasionally has iterations diverge; if a step is too large,
    the chord iteration J⁻¹ f(y) blows up, but y does as well, and diffrax's
    divergence check only compares J⁻¹ f(y) to y.  This guard watches the 
    raw size of the correction as well to catch nascent divergences and 
    reject.
    """

    def step(self, fn, y, args, options, state, tags):
        """
        Take one chord iteration, freezing the iterate if it diverges.

        Runs diffrax.VeryChord's step, y -> y - J⁻¹ f(y) with the Jacobian J
        held fixed.  If the size of the correction J⁻¹ f(y) more than doubles
        from one iteration to the next, or becomes inf/NaN, the iterate is
        kept at its last finite value and the step is rejected.

        Parameters:
        -----------
        fn : callable
            Residual function, fn(y, args) -> (f(y), aux)
        y : PyTree
            Current iterate
        args : PyTree
            Arguments passed through to fn
        options : dict
            Root-finder options (passed to diffrax.VeryChord.step)
        state : diffrax VeryChord state
            Iteration state (fixed Jacobian, last correction `diff`, its
            scaled size `diffsize` and `diffsize_prev`, `step` count,
            linear-solve `result`)
        tags : frozenset
            lineax operator tags

        Returns:
        --------
        tuple
            (new_y, new_state, aux) - next iterate (the previous one if the
            iteration diverged), updated state, auxiliary output of fn
        """
        new_y, new_state, aux = super().step(fn, y, args, options, state, tags)
        size = lambda d: jnp.max(jnp.stack([jnp.max(jnp.abs(x)) for x in jtu.tree_leaves(d)]))
        small = new_state.diffsize < 10 ** (2 - jnp.finfo(new_state.diffsize.dtype).precision)
        stop = (
            ((state.step > 0) & jnp.isinf(state.diffsize))
            | ((new_state.step >= 2) & jnp.invert(small)
               & jnp.invert(size(new_state.diff) <= 2. * size(state.diff)))
            | jnp.invert(jnp.isfinite(new_state.diffsize))
        )
        new_y = jtu.tree_map(lambda a, b: jnp.where(stop, b, a), new_y, y)
        new_state = eqx.tree_at(
            lambda s: s.diffsize, new_state, jnp.where(stop, jnp.inf, new_state.diffsize)
        )
        return new_y, new_state, aux

    def terminate(self, fn, y, args, options, state, tags):
        """
        Decide whether the chord iteration should stop, and with what result.

        Applies the fix from diffrax#754; will be removed upon a future 
        diffrax release.

        Parameters:
        -----------
        fn : callable
            Residual function (unused)
        y : PyTree
            Current iterate (unused)
        args : PyTree
            Arguments of fn (unused)
        options : dict
            Root-finder options (unused)
        state : diffrax VeryChord state
            Iteration state; uses `step`, `diffsize`, `diffsize_prev` and the
            linear-solve `result`
        tags : frozenset
            lineax operator tags (unused)

        Returns:
        --------
        tuple
            (terminate, result) - boolean array, whether to stop iterating;
            optimistix.RESULTS, successful, nonlinear_divergence, or the
            linear solver's failure code
        """
        del fn, y, args, options, tags
        at_least_two = state.step >= 2
        rate = state.diffsize / state.diffsize_prev
        factor = state.diffsize * rate / (1 - rate)
        small = state.diffsize < 10 ** (2 - jnp.finfo(state.diffsize.dtype).precision)
        diverged = jnp.invert(jnp.isfinite(rate)) | (rate > 2)
        converged = (factor > 0) & (factor < self.kappa)
        terminate = at_least_two & (small | diverged | converged)
        result = optx.RESULTS.where(
            at_least_two & jnp.invert(small) & diverged,
            optx.RESULTS.nonlinear_divergence,
            optx.RESULTS.successful,
        )
        linsolve_fail = state.result != optx.RESULTS.successful
        result = optx.RESULTS.where(linsolve_fail, state.result, result)
        return linsolve_fail | terminate, result


def chord_root_finder():
    """
    GuardedVeryChord that takes its tolerances from the step-size
    controller, like the default root finder of diffrax's implicit solvers.

    Returns
    -------
    GuardedVeryChord
    """
    return diffrax.with_stepsize_controller_tols(GuardedVeryChord)()
