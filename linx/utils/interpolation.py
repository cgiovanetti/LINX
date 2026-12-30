import jax.numpy as jnp
from jax import lax

SEARCHSORTED_METHOD = "compare_all"


def interp(x, xp, fp, left=None, right=None):
    """
    jnp.interp(x, xp, fp, left, right) of jax but locating x with
    jnp.searchsorted(method=SEARCHSORTED_METHOD) on GPU.  CPU unchanged.
    Pending https://github.com/jax-ml/jax/pull/27701.

    Parameters
    ----------
    x : float or array
        Query points.
    xp : array
        Increasing grid.
    fp : array
        Function values on xp.
    left : float, optional
        Value for x < xp[0]. Defaults to fp[0].
    right : float, optional
        Value for x > xp[-1]. Defaults to fp[-1].

    Returns
    -------
    float or array
        Interpolated values, with the shape of x.
    """
    x, xp, fp = jnp.asarray(x), jnp.asarray(xp), jnp.asarray(fp)
    return lax.platform_dependent(
        x, xp, fp,
        cpu=lambda x, xp, fp: jnp.interp(x, xp, fp, left, right),
        default=lambda x, xp, fp: _interp_searchsorted(x, xp, fp, left, right),
    )

def _interp_searchsorted(x, xp, fp, left, right):
    """
    GPU-side interpolation, uses jnp.searchsorted(method=SEARCHSORTED_METHOD)

    Parameters
    ----------
    x : array
        Query points.
    xp : array
        Increasing grid.
    fp : array
        Function values on xp.
    left : float or None
        Value for x < xp[0]; None means fp[0].
    right : float or None
        Value for x > xp[-1]; None means fp[-1].

    Returns
    -------
    array
        Interpolated values, with the shape of x.
    """
    dtype = jnp.result_type(x, xp, float)
    x, xp = x.astype(dtype), xp.astype(dtype)
    fp = fp.astype(jnp.result_type(fp, float))

    i = jnp.clip(
        jnp.searchsorted(xp, x, side="right", method=SEARCHSORTED_METHOD), 1, len(xp) - 1
    )
    fp_left, fp_right = fp[i - 1], fp[i]
    xp_left, xp_right = xp[i - 1], xp[i]
    df = fp_right - fp_left
    dx = xp_right - xp_left
    x_clamped = jnp.where(x < xp[0], xp[0], x)
    x_clamped = jnp.where(x_clamped > xp[-1], xp[-1], x_clamped)
    dx0 = dx == 0  # prevent NaN gradients when dx is zero
    dx_safe = jnp.where(dx0, 1, dx)
    df_safe = jnp.where(dx0, 0, df)
    subnormal_dx = jnp.abs(dx_safe) < jnp.finfo(dtype).tiny

    def interp_from(x_ref, fp_ref):
        delta = x_clamped - x_ref
        dx_denom = jnp.where(
            subnormal_dx & (delta == 0), lax.stop_gradient(dx_safe), dx_safe
        )
        t = delta / dx_denom
        t = jnp.where(subnormal_dx & (df_safe == 0), lax.stop_gradient(t), t)
        return fp_ref + t * df_safe

    f = jnp.where(
        dx0,
        jnp.where(jnp.isnan(x), jnp.nan, jnp.where(x >= xp_right, fp_right, fp_left)),
        interp_from(xp_left, fp_left),
    )
    # NaN at or next to an infinite knot: the knot value at an exact knot,
    # otherwise re-evaluate from the other end of the interval
    other = interp_from(xp_right, fp_right)
    other = jnp.where(jnp.isnan(other) & (fp_left == fp_right), fp_left, other)
    f_alt = jnp.where(x == xp_right, fp_right, jnp.where(x == xp_left, fp_left, other))
    f = jnp.where(jnp.isnan(f) & ~jnp.isnan(x) & ~dx0, f_alt, f)
    f = jnp.where(x < xp[0], fp[0] if left is None else left, f)
    return jnp.where(x > xp[-1], fp[-1] if right is None else right, f)
