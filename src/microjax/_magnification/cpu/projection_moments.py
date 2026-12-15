"""Integrate image area and the limb-darkening term on the same grid.

Each strip or ray gives a pair of moments. Both guide the outer adaptive
quadrature independently of the brightness coefficient. The difference
between nested rules guides refinement without bounding the true error.
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Legendre, Polynomial

from .lens import lens_map

_BUDGET = 84
_RTOL = 1e-4
# One common Gauss-Jacobi rule resolves the limb square root on each ray.
# Twelve nodes retain the thin-image LD case that eight nodes undersample.
_PROFILE_ANGLES = np.pi * np.arange(12, 0, -1) / 13
PROFILE_NODES = np.cos(_PROFILE_ANGLES)
# At x = cos(a), the Jacobi weights pi*sin(a)^2/13 divided by sqrt(1-x^2)
# give the weights below for integrating the brightness directly.
PROFILE_WEIGHTS = np.pi * np.sin(_PROFILE_ANGLES) / 13
_GL5_X, _GL5_W = np.polynomial.legendre.leggauss(5)
_EMBEDDED_INDICES = np.asarray([0, 2, 4])
_EMBEDDED_X = _GL5_X[_EMBEDDED_INDICES]
_E3_W = np.zeros(5)
_E3_W[_EMBEDDED_INDICES] = np.linalg.solve(
    _EMBEDDED_X[None, :] ** np.arange(3)[:, None], np.asarray([2.0, 0.0, 2.0 / 3.0])
)


def _kronrod11_rule():
    """Extend the five-point Gauss rule to an eleven-point Gauss–Kronrod rule.

    Choose the monic even polynomial ``E6`` so the integral of
    ``P5 * E6 * x**k`` vanishes for ``k = 1, 3, 5``. Even powers vanish
    by symmetry. The resulting positive rule retains the five Gauss nodes
    and is exact through degree 17. NumPy builds it once outside JAX.
    """
    legendre = Legendre.basis(5).convert(kind=Polynomial)

    def moment(degree):
        """Integrate the Legendre polynomial times a monomial over the reference interval."""
        primitive = (legendre * Polynomial([0] * degree + [1])).integ()
        return primitive(1) - primitive(-1)

    system = np.asarray([[moment(k + j) for j in (0, 2, 4)] for k in (1, 3, 5)])
    rhs = -np.asarray([moment(k + 6) for k in (1, 3, 5)])
    c0, c2, c4 = np.linalg.solve(system, rhs)
    extension = Polynomial([c0, 0, c2, 0, c4, 0, 1]).roots()
    if np.iscomplexobj(extension):
        raise ValueError("GK11 extension unexpectedly has complex nodes")
    positive = np.sort(extension[extension > 0])
    extension = np.concatenate((-positive[::-1], positive))
    nodes = np.sort(np.concatenate((_GL5_X, extension)))
    moments = np.asarray([2 / (k + 1) if k % 2 == 0 else 0 for k in range(11)])
    weights = np.linalg.solve(nodes[None, :] ** np.arange(11)[:, None], moments)
    weights = (weights + weights[::-1]) / 2
    if not (
        np.array_equal(nodes[1::2], _GL5_X)
        and np.all(np.diff(nodes) > 0)
        and np.all(np.abs(nodes) < 1)
        and np.all(weights > 0)
    ):
        raise ValueError("GK11 rule must be positive, nested, and interior")
    return nodes, weights


_GK11_X, _GK11_W = _kronrod11_rule()


def limb_darkening_mu(source_points, w_center, rho, active):
    """Evaluate ``mu = sqrt(1 - (distance / rho)**2)`` in the source plane.

    Return zero at and beyond the limb and for inactive samples.
    """
    radius = jnp.abs(source_points - w_center) / rho
    inside = active & (radius < 1.0)
    # Keep sqrt and its derivative finite on inactive lanes and at the limb.
    radicand = jnp.where(inside, (1.0 - radius) * (1.0 + radius), 1.0)
    return jnp.where(inside, jnp.sqrt(radicand), 0.0)


def integrate_segments(lower, upper, active, w_center, rho, *, lens, offset, direction, polar):
    """Integrate image segments along ``z(t) = offset + t * direction``.

    Bounds have shape ``(n_lines, n_intervals)``. Compute the area term
    analytically and integrate ``mu`` with twelve Gauss–Jacobi nodes per
    segment. A polar ray includes the radial factor ``t`` in both terms.
    Return one pair of moments per line.
    """
    nodes = jnp.asarray(PROFILE_NODES, dtype=lower.dtype)
    weights = jnp.asarray(PROFILE_WEIGHTS, dtype=lower.dtype)
    midpoint = 0.5 * (lower + upper)
    half_width = 0.5 * (upper - lower)
    t = midpoint[..., None] + half_width[..., None] * nodes
    offset, direction = jnp.broadcast_arrays(offset, direction)
    images = offset[:, None, None] + t * direction[:, None, None]
    mu = limb_darkening_mu(lens_map(images, lens), w_center, rho, active[..., None])

    # The area element is dt dx for strips and t dt dtheta for rays.
    area = upper - lower
    if polar:
        area = area * midpoint
        mu = mu * t
    profile = half_width * jnp.sum(weights * mu, axis=-1)
    moments = jnp.stack((area, profile), axis=-1)
    return jnp.sum(jnp.where(active[..., None], moments, 0.0), axis=-2)


def magnification_from_moments(moments, rho, u1):
    """Divide lensed flux by the unlensed flux ``pi * rho**2 * (1 - u1/3)``.

    Weight the image area and the integral of ``mu`` by ``1 - u1`` and
    ``u1`` respectively, following the linear limb-darkening law.
    """
    uniform, profile = moments
    flux = (1.0 - u1) * uniform + u1 * profile
    return 3.0 / (jnp.pi * rho**2 * (3.0 - u1)) * flux


class MomentIntegral(NamedTuple):
    """Two integrated moments and the sum of invalid-root counts on the final panels."""

    value: jax.Array
    status: jax.Array


class _PanelState(NamedTuple):
    """Quadrature panels, their parent cells and the shared evaluation count.

    The first ``n_live`` rows hold active panels. Stored Gauss samples allow
    an upgrade to the Kronrod rule with just six new evaluations.
    """

    origin: jax.Array
    bounds: jax.Array
    values: jax.Array
    errors: jax.Array
    statuses: jax.Array
    samples: jax.Array
    upgraded: jax.Array
    n_live: jax.Array
    n_nodes: jax.Array


def integrate_adaptive_moments(profile, cells, active):
    """Integrate both moments with a shared budget of ``84 * n_active`` lines.

    For ``N`` strip positions or angles, ``profile(x)`` returns moments of
    shape ``(N, 2)`` and invalid-root counts of shape ``(N,)``. Each active
    cell starts with two five-point Gauss panels. Refine the panel with
    the largest combined discrepancy that fits the remaining budget.

    Stop at the budget limit or after two consecutive checks with no
    invalid roots and a relative discrepancy at most ``1e-4`` in each
    moment. Initialisation counts as one check. Forward derivatives
    follow the moving cell boundaries and the selected panels.
    """
    dtype = cells.dtype
    gx = jnp.asarray(_GL5_X, dtype=dtype)
    gw = jnp.asarray(_GL5_W, dtype=dtype)
    ew = jnp.asarray(_E3_W, dtype=dtype)
    kx = jnp.asarray(_GK11_X, dtype=dtype)
    kw = jnp.asarray(_GK11_W, dtype=dtype)
    # Each h split adds one live panel and consumes ten rays plus a prior
    # six-ray p upgrade. That upgrade cannot serve another split: h <= p,
    # so 16*h <= budget - initialization. This bounds storage even when
    # every support cell is active, without changing the ray budget.
    max_h = cells.shape[0] * (_BUDGET - 10) // 16
    capacity = 2 * cells.shape[0] + max_h
    cell_count = jnp.sum(active, dtype=jnp.int32)
    indices = jnp.nonzero(active, size=active.size, fill_value=0)[0].astype(jnp.int32)
    limit = _BUDGET * cell_count
    state = _PanelState(
        origin=jnp.zeros(capacity, dtype=jnp.int32),
        bounds=jnp.zeros((capacity, 2), dtype=dtype),
        values=jnp.zeros((capacity, 2), dtype=dtype),
        errors=jnp.zeros((capacity, 2), dtype=dtype),
        statuses=jnp.zeros(capacity, dtype=jnp.int32),
        samples=jnp.zeros((capacity, 5, 2), dtype=dtype),
        upgraded=jnp.zeros(capacity, dtype=bool),
        n_live=2 * cell_count,
        n_nodes=10 * cell_count,
    )

    def samples(cell, lo, hi, nodes):
        """Cluster nodes near cell endpoints with a sine-squared map and apply its Jacobian."""
        # Flatten panels into one profile call, including both children of a split.
        angle = 0.5 * jnp.pi * (lo[..., None] + 0.5 * (hi - lo)[..., None] * (nodes + 1))
        start, end = cells[cell]
        width = end - start
        x = start + width * jnp.sin(angle) ** 2
        jac = 0.25 * jnp.pi * (hi - lo)[..., None] * width * jnp.sin(2 * angle)
        y, status = profile(x.reshape(-1))
        return jac[..., None] * y.reshape(x.shape + (2,)), status.reshape(x.shape).astype(jnp.int32)

    def write_gauss_pair(state, slots, cell, bounds):
        """Bisect an interval and compare each five-point rule with its three-node subset."""
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        starts = jnp.stack([lo, mid])
        ends = jnp.stack([mid, hi])
        y, status = samples(cell, starts, ends, gx)
        value = jnp.sum(gw[None, :, None] * y, axis=1)
        coarse = jnp.sum(ew[None, :, None] * y, axis=1)
        return state._replace(
            origin=state.origin.at[slots].set(cell),
            bounds=state.bounds.at[slots].set(jnp.stack([starts, ends], axis=-1)),
            values=state.values.at[slots].set(value),
            errors=state.errors.at[slots].set(jnp.abs(value - coarse)),
            statuses=state.statuses.at[slots].set(jnp.sum(status, axis=1, dtype=jnp.int32)),
            samples=state.samples.at[slots].set(y),
            upgraded=state.upgraded.at[slots].set(False),
        )

    def initialize(i, state):
        """Start each active cell with two five-node Gauss panels."""
        return write_gauss_pair(state, 2 * i + jnp.arange(2), indices[i], jnp.asarray([0.0, 1.0], dtype=dtype))

    state = jax.lax.fori_loop(0, cell_count, initialize, state)

    def eligible_panels(state):
        """Find live panels whose next refinement fits the remaining ray budget."""
        cost = jnp.where(state.upgraded, 10, 6)
        return (jnp.arange(capacity) < state.n_live) & (state.n_nodes + cost <= limit)

    def refine(state):
        """Upgrade a Gauss panel or split a panel that already uses the Kronrod rule."""
        priority = jnp.where(eligible_panels(state), state.errors.sum(axis=1), -jnp.inf)
        chosen = jnp.argmax(priority)
        cell = state.origin[chosen]
        bounds = state.bounds[chosen]

        def p_upgrade(state):
            """Add six nodes to the five stored samples to form the Kronrod estimate."""
            lo, hi = bounds
            y, status = samples(cell, lo, hi, kx[::2])
            # Keep the five original samples and add the status of the six new rays.
            all_y = jnp.zeros((11, 2), dtype=dtype).at[1::2].set(state.samples[chosen]).at[::2].set(y)
            value = jnp.sum(kw[:, None] * all_y, axis=0)
            return state._replace(
                values=state.values.at[chosen].set(value),
                errors=state.errors.at[chosen].set(jnp.abs(value - state.values[chosen])),
                statuses=state.statuses.at[chosen].add(status.sum(dtype=jnp.int32)),
                upgraded=state.upgraded.at[chosen].set(True),
                n_nodes=state.n_nodes + 6,
            )

        def h_split(state):
            """Replace one Kronrod panel with two Gauss panels on the half intervals."""
            slots = jnp.stack([chosen, state.n_live])
            state = write_gauss_pair(state, slots, cell, bounds)
            return state._replace(n_live=state.n_live + 1, n_nodes=state.n_nodes + 10)

        return jax.lax.cond(state.upgraded[chosen], h_split, p_upgrade, state)

    def allocation_passes(state):
        """Check the summed error for each moment and the status of all sampled rays."""
        total = jnp.sum(state.values, axis=0)
        error = jnp.sum(state.errors, axis=0)
        return (
            jnp.all(jnp.isfinite(total) & jnp.isfinite(error))
            & jnp.all(error <= _RTOL * jnp.abs(total))
            & (state.statuses.sum(dtype=jnp.int32) == 0)
        )

    def keep_refining(carry):
        """Stop after two consecutive passes or when no further refinement fits."""
        state, streak = carry
        return (streak < 2) & jnp.any(eligible_panels(state))

    def refine_and_check(carry):
        """Refine one panel and reset the success count if either moment fails."""
        state, streak = carry
        state = refine(state)
        return state, jnp.where(allocation_passes(state), streak + 1, 0)

    state, _ = jax.lax.while_loop(
        keep_refining,
        refine_and_check,
        (state, allocation_passes(state).astype(jnp.int32)),
    )
    return MomentIntegral(jnp.sum(state.values, axis=0), state.statuses.sum(dtype=jnp.int32))
