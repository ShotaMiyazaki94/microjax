"""Show how image arcs on concentric rings trace a triple-lens image.

At the epoch of maximum relative error, plot the arcs in the image plane
and their total angular extent as a function of radius.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from microjax._magnification.gpu.geometry.limb import calc_source_limb
from microjax.lens_geometry import triple_lens_geometry
from microjax._magnification.gpu.geometry.topology import define_radial_topology
from microjax._magnification.gpu.roots.angular import angular_intervals_triple_roots
from microjax._magnification.gpu.roots.level_set import triple_level_set
from microjax.point_source import critical_and_caustic_curves


def _nonempty_ring_indices(angular_measure: np.ndarray) -> np.ndarray:
    """Return every sampled ring that contains a non-empty image arc."""

    return np.flatnonzero(np.isfinite(angular_measure) & (angular_measure > 0.0))


def plot_triple_boundary_construction(
    w_center: complex,
    rho: float,
    *,
    s: float,
    q: float,
    q3: float,
    r3: float,
    psi: float,
    n_limb: int,
    time_value: float,
    relative_residual: float,
    limb_darkening: float,
    output_path: Path,
) -> dict:
    """Plot the image arcs for a source centred at ``w_center`` with radius ``rho``.

    Return the sample metadata and save it as JSON beside the figure.
    """

    output_path = Path(output_path)
    geometry = triple_lens_geometry(s, q, q3, r3, psi)
    w_center = jnp.asarray(w_center, dtype=jnp.complex128)
    w_shifted = w_center - geometry.shifted
    image_limb, mask_limb = calc_source_limb(
        w_center,
        rho,
        n_limb,
        nlenses=3,
        s=s,
        q=q,
        q3=q3,
        r3=r3,
        psi=psi,
    )
    origin_inside = (
        triple_level_set(
            0.0j,
            w_shifted,
            rho,
            geometry.shifted,
            a=geometry.a,
            e1=geometry.e1,
            e2=geometry.e2,
            r3_complex=geometry.r3_complex,
        )
        <= 0.0
    )
    lens_positions_midpoint = jnp.asarray(
        [geometry.a, -geometry.a, geometry.r3_complex]
    )
    lens_masses = jnp.asarray([geometry.e1, geometry.e2, geometry.e3])
    topology = jax.jit(
        lambda images, masks: define_radial_topology(
            images,
            masks,
            rho,
            margin_r=0.5,
            origin_inside=origin_inside,
            track_roots=True,
            lens_margin_parameters=(
                geometry.shifted,
                lens_positions_midpoint,
                lens_masses,
            ),
        )
    )(image_limb, mask_limb)
    topology = jax.block_until_ready(topology)
    n_intervals = int(topology.n_intervals)
    if n_intervals == 0:
        raise RuntimeError("maximum-residual source produced no radial topology")
    radial_intervals = np.asarray(topology.intervals[:n_intervals])
    radial_min = float(radial_intervals[:, 0].min())
    radial_max = float(radial_intervals[:, 1].max())
    radial_span = max(radial_max - radial_min, 0.05 * radial_max)
    radial_padding = 0.05 * radial_span
    profile_lower = max(0.0, radial_min - radial_padding)
    profile_upper = radial_max + radial_padding
    samples_per_interval = 24
    interval_fractions = (np.arange(samples_per_interval) + 0.5) / samples_per_interval
    profile_radii_by_interval = radial_intervals[:, :1] + (
        radial_intervals[:, 1:] - radial_intervals[:, :1]
    ) * interval_fractions[None, :]
    profile_radii = profile_radii_by_interval.reshape(-1)
    angular = jax.jit(
        jax.vmap(
            lambda radius: angular_intervals_triple_roots(
                radius,
                0.0,
                2.0 * jnp.pi,
                w_shifted,
                rho,
                geometry.shifted,
                a=geometry.a,
                e1=geometry.e1,
                e2=geometry.e2,
                r3_complex=geometry.r3_complex,
            )
        )
    )(jnp.asarray(profile_radii))
    angular = jax.block_until_ready(angular)
    profile_intervals = np.asarray(angular.intervals)
    profile_counts = np.asarray(angular.n_intervals)
    angular_measure = np.asarray(
        [np.sum(bounds[:count, 1] - bounds[:count, 0]) for bounds, count in zip(profile_intervals, profile_counts)]
    )
    # Plot every non-empty sampled ring so that all reconstructed image
    # components remain visible.
    ring_indices = _nonempty_ring_indices(angular_measure)
    ring_radii = profile_radii[ring_indices]
    ring_intervals = profile_intervals[ring_indices]
    ring_counts = profile_counts[ring_indices]

    critical, caustics = critical_and_caustic_curves(
        nlenses=3,
        npts=1000,
        s=s,
        q=q,
        q3=q3,
        r3=r3,
        psi=psi,
    )
    fig = plt.figure(figsize=(12.0, 5.4), layout="constrained")
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.0, 0.10),
        hspace=0.06,
        wspace=0.08,
    )
    image_axis = fig.add_subplot(grid[:, 0])
    boundary_roots_label = "inside-arc endpoints"
    for radius, intervals, count in zip(ring_radii, ring_intervals, ring_counts, strict=True):
        for theta_lo, theta_hi in intervals[:count]:
            theta = np.linspace(theta_lo, theta_hi, 80)
            image_axis.plot(
                radius * np.cos(theta),
                radius * np.sin(theta),
                color="darkorange",
                lw=0.45,
                alpha=0.22,
            )
            image_axis.scatter(
                radius * np.cos([theta_lo, theta_hi]),
                radius * np.sin([theta_lo, theta_hi]),
                color="tab:cyan",
                edgecolor="black",
                linewidth=0.2,
                s=4,
                alpha=0.72,
                zorder=4,
                label=boundary_roots_label,
            )
            boundary_roots_label = None
    image_limb_np = np.asarray(image_limb)
    mask_np = np.asarray(mask_limb)
    image_axis.scatter(
        image_limb_np[mask_np].real,
        image_limb_np[mask_np].imag,
        s=1.0,
        color="purple",
        alpha=0.65,
        zorder=3,
        label="mapped source limb",
    )
    for curve in np.asarray(critical):
        image_axis.plot(curve.real, curve.imag, color="seagreen", lw=0.55, alpha=0.75)
    for index, curve in enumerate(np.asarray(caustics)):
        image_axis.plot(
            curve.real,
            curve.imag,
            color="crimson",
            lw=0.7,
            label="caustic" if index == 0 else None,
        )
    source_theta = np.linspace(0.0, 2.0 * np.pi, 500)
    source_limb = complex(w_center) + rho * np.exp(1j * source_theta)
    image_axis.plot(source_limb.real, source_limb.imag, color="tab:blue", lw=1.0, label="source limb")
    image_axis.scatter(
        [complex(w_center).real],
        [complex(w_center).imag],
        s=12,
        color="tab:blue",
        zorder=4,
    )
    lens_positions = np.asarray(
        [
            -geometry.a + geometry.shifted,
            geometry.a + geometry.shifted,
            geometry.r3_complex + geometry.shifted,
        ]
    )
    image_axis.scatter(
        lens_positions.real,
        lens_positions.imag,
        marker="x",
        color="black",
        s=35,
        label="lenses",
    )
    image_axis.set_aspect("equal")
    image_axis.set_xlabel(r"image-plane $x$ [$R_E$]")
    image_axis.set_ylabel(r"image-plane $y$ [$R_E$]")
    image_axis.set_title("Inside-angle arcs on all sampled non-empty radii")
    image_axis.grid(alpha=0.2)
    image_axis.legend(frameon=False, fontsize=8, loc="lower right")

    radial_axis = fig.add_subplot(grid[0, 1])
    radial_domain_axis = fig.add_subplot(grid[1, 1], sharex=radial_axis)
    measure_by_interval = angular_measure.reshape(n_intervals, samples_per_interval)
    radial_gap_tolerance = (
        512.0
        * np.finfo(radial_intervals.dtype).eps
        * max(1.0, float(np.max(np.abs(radial_intervals))))
    )
    separated = radial_intervals[1:, 0] > radial_intervals[:-1, 1] + radial_gap_tolerance
    domain_start_indices = np.concatenate(([0], np.flatnonzero(separated) + 1))
    domain_end_indices = np.concatenate((np.flatnonzero(separated), [n_intervals - 1]))
    radial_domains = np.column_stack(
        (
            radial_intervals[domain_start_indices, 0],
            radial_intervals[domain_end_indices, 1],
        )
    )
    for interval_index, (interval_radii, interval_measure) in enumerate(
        zip(profile_radii_by_interval, measure_by_interval, strict=True)
    ):
        positive_measure = np.where(interval_measure > 0.0, interval_measure, np.nan)
        radial_axis.plot(
            interval_radii,
            positive_measure,
            color="tab:blue",
            lw=1.4,
            label=r"$\Delta\theta(r)$" if interval_index == 0 else None,
        )
    cell_colors = ("#cfe8f5", "#9ecae1")
    for interval_index, (lower, upper) in enumerate(radial_intervals):
        cell_color = cell_colors[interval_index % len(cell_colors)]
        radial_axis.axvspan(lower, upper, color=cell_color, alpha=0.38, lw=0)
        radial_axis.axvline(lower, color="0.52", lw=0.45, alpha=0.8)
    for lower, upper in radial_domains:
        radial_domain_axis.barh(
            0.5,
            upper - lower,
            left=lower,
            height=0.72,
            color=cell_colors[0],
            edgecolor="tab:blue",
            linewidth=0.8,
        )
    shared_boundaries = radial_intervals[:-1, 1][~separated]
    radial_domain_axis.vlines(shared_boundaries, 0.14, 0.86, color="tab:blue", linewidth=0.65)
    radial_axis.axvline(radial_intervals[-1, 1], color="0.52", lw=0.45, alpha=0.8)
    radial_axis.set_ylabel(r"inside angular measure $\Delta\theta(r)$")
    radial_axis.set_yscale("log")
    radial_axis.set_xlim(profile_lower, profile_upper)
    radial_axis.set_title("Angular measure on non-overlapping radial cells")
    radial_axis.grid(alpha=0.2)
    radial_axis.tick_params(axis="x", which="both", labelbottom=False)
    radial_axis.legend(frameon=False, fontsize=8, loc="upper right")

    radial_domain_axis.set_ylim(0.0, 1.0)
    radial_domain_axis.set_yticks([])
    radial_domain_axis.set_xlabel(r"image-plane radius $r$ [$R_E$]")
    radial_domain_axis.set_ylabel("integration\ndomain", rotation=0, ha="right", va="center", fontsize=8)
    radial_domain_axis.grid(False)
    for side in ("left", "right", "top"):
        radial_domain_axis.spines[side].set_visible(False)
    profile_label = "uniform" if limb_darkening == 0.0 else rf"$u_1={limb_darkening:g}$"
    fig.suptitle(
        rf"Maximum residual: $t={time_value:.6g}$, rel. diff $={relative_residual:.3e}$, "
        rf"{profile_label}; $s={s:g}$, $q={q:g}$, $q_3={q3:g}$, $\rho={rho:g}$"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "time": float(time_value),
        "source_real": float(w_center.real),
        "source_imag": float(w_center.imag),
        "relative_residual": float(relative_residual),
        "limb_darkening_u1": float(limb_darkening),
        "n_limb": int(n_limb),
        "s": float(s),
        "q": float(q),
        "q3": float(q3),
        "r3": float(r3),
        "psi": float(psi),
    }
    output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"maximum-residual ICRS output: {output_path}")
    return summary


__all__ = ["plot_triple_boundary_construction"]
