"""Compare a static binary, annual parallax and Keplerian lens motion."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import microjax as mj


def plot_geometry(ax, geometry, index, color):
    """Show the full track and enlarge its approach to the upper cusp."""
    inset = ax.inset_axes([0.62, 0.657, 0.355, 0.32])
    peak = geometry.source[index]
    for panel in (ax, inset):
        geometry.plot(panel, color=color)
        panel.plot(peak.real, peak.imag, "o", color=color, mec="white", ms=6)

    # Put an arrow on the incoming part of the track, clear of the caustic.
    track = geometry.source
    start, end = track[len(track) // 40], track[len(track) // 12]
    ax.annotate(
        "",
        xy=(end.real, end.imag),
        xytext=(start.real, start.imag),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=13),
    )
    ax.set(xlim=(-0.63, 1.15), ylim=(-0.9, 1.08), yticks=[-0.5, 0, 0.5, 1], xlabel=r"$x$ ($\theta_{\rm E}$)")
    ax.tick_params(labelsize=9)
    inset.set(xlim=(-0.385, -0.165), ylim=(0.24, 0.46), xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set_color("#98a3ad")
    ax.indicate_inset_zoom(inset, edgecolor="#768595", lw=0.8)


def main():
    """Plot the three predictions at the same epochs without refitting."""
    jax.config.update("jax_enable_x64", True)
    plt.switch_backend("Agg")

    tref = 8400.0  # HJD - 2450000
    times = tref + jnp.linspace(-80.0, 80.0, 801)
    base = dict(t0=tref, tE=100.0, u0=0.28, q=0.3, s=1.2, alpha=1.6, rho=0.003)
    A_static = mj.binary_lightcurve(base, times, u1=0.5)

    observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=tref)
    sky = dict(base, piEN=0.15, piEE=0.22)
    A_parallax = mj.binary_lightcurve(sky, times, u1=0.5, observer=observer)

    moving = dict(sky, w1=0.001, w2=0.002, w3=0.001, szs=0.3, ar=1.1)
    A_lom = mj.keplerian_binary_lightcurve(
        moving,
        times,
        u1=0.5,
        observer=observer,
        tref=tref,
    )

    days = np.asarray(times - tref)
    fig = plt.figure(figsize=(8.2, 6.95), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.08, 1], hspace=0.10)
    ax = fig.add_subplot(grid[0, :])
    models = [
        ("Static", "#515b67", "--", A_static, mj.binary_lightcurve, base, None),
        ("Parallax", "#087e98", "-.", A_parallax, mj.binary_lightcurve, sky, observer),
        ("Parallax + LOM", "#942942", "-", A_lom, mj.keplerian_binary_lightcurve, moving, observer),
    ]
    for col, (label, color, style, A, curve, params, site) in enumerate(models):
        # For this event the last peak of each model falls after day 20.
        i = np.argmax(np.where(days > 20, A, -np.inf))
        ax.plot(days, A, style, color=color, lw=1.7, label=label)
        ax.plot(days[i], A[i], "o", color=color, mec="white", ms=7, zorder=5)

        geometry = curve.geometry(params, times, observer=site, tref=tref, epoch=times[i])
        plane = fig.add_subplot(grid[1, col])
        plot_geometry(plane, geometry, i, color)
        plane.set_title(f"{label}   +{days[i]:.1f} d", fontsize=11, color=color)
        if col == 0:
            plane.set_ylabel(r"$y$ ($\theta_{\rm E}$)")
        else:
            plane.tick_params(labelleft=False)

    ax.set(xlabel="Days from the reference epoch", ylabel="Magnification", xlim=(-80, 80))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)

    output = Path(__file__).resolve().parents[2] / "results" / "cpu" / "example"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "binary_motion.png", dpi=200)
    plt.close(fig)
    print(f"Saved binary_motion.png to {output}")


if __name__ == "__main__":
    main()
