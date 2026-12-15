"""Compare annual parallax, Keplerian lens motion and xallarap in one binary event."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import microjax as mj

STATIC = "#515b67"
PARALLAX = "#087e98"
XALLARAP = "#942942"


def plot_peaks(ax, plane, days, magnification, peaks, snapshots):
    """Match each peak to the source and caustic at that time in fixed sky axes."""
    track = np.asarray(snapshots[0].source)
    plane.plot(track.real, track.imag, color=XALLARAP, lw=1.8, label="Parallax + xallarap")

    # Mark the direction of motion on the incoming track.
    start, end = track[np.searchsorted(days, [-57, -47])]
    plane.annotate(
        "",
        xy=(end.real, end.imag),
        xytext=(start.real, start.imag),
        arrowprops=dict(arrowstyle="-|>", color=XALLARAP, lw=1.6, mutation_scale=14),
    )

    styles = [("#2768a1", "--", "o"), ("#334356", "-", "s"), ("#79559c", ":", "^")]
    for i, geom, (color, style, marker) in zip(peaks, snapshots, styles):
        c = geom.caustics
        plane.plot(c.real.T, c.imag.T, style, color=color, lw=1.35)
        w = track[i]
        dot = dict(marker=marker, color=color, mec="white", ms=7.5, zorder=4)
        ax.plot(days[i], magnification[i], **dot)
        plane.plot(w.real, w.imag, **dot)

        # Label the caustic line style beside the matching source position.
        plane.plot([-0.94, -0.81], [w.imag, w.imag], style, color=color, lw=1.5)
        plane.text(-0.40, w.imag, f"${days[i]:+.2f}$ d", color=color, ha="right", va="center")

    plane.set(
        aspect="equal",
        xlim=(-1.0, 0.78),
        ylim=(-0.87, 1.055),
        xticks=[-0.5, 0, 0.5],
        yticks=[-0.5, 0, 0.5, 1],
        xlabel=r"$x$ ($\theta_{\rm E}$)",
        ylabel=r"$y$ ($\theta_{\rm E}$)",
    )


def main():
    """Add one effect at a time, keeping all shared parameters fixed."""
    jax.config.update("jax_enable_x64", True)
    plt.switch_backend("Agg")

    tref = 8400.0  # HJD - 2450000
    times = tref + jnp.linspace(-80.0, 80.0, 8001)
    base = dict(t0=tref, tE=100.0, u0=0.28, q=0.3, s=1.2, alpha=1.6, rho=0.003)
    A_static = mj.binary_lightcurve(base, times, u1=0.5)

    observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=tref)
    sky = dict(base, piEN=0.15, piEE=0.22)
    A_parallax = mj.binary_lightcurve(sky, times, u1=0.5, observer=observer)

    curve = mj.keplerian_binary_lightcurve
    moving = dict(sky, w1=0.001, w2=0.002, w3=0.001, szs=0.3, ar=1.1)
    A_lom = curve(moving, times, u1=0.5, observer=observer, tref=tref)

    full = dict(
        moving,
        xi=0.012,
        period=90.0,
        inclination=0.4,
        phase=1.1,
        node=0.0,
    )
    A_full = curve(full, times, u1=0.5, observer=observer, tref=tref)

    days = np.asarray(times - tref)
    static = mj.binary_lightcurve.geometry(base, times).source
    parallax = mj.binary_lightcurve.geometry(sky, times, observer=observer).source

    # Locate the three maxima of the full model on the time grid.
    A = np.asarray(A_full)
    peaks = np.flatnonzero((A[1:-1] > A[:-2]) & (A[1:-1] > A[2:])) + 1
    snapshots = [curve.geometry(full, times, observer=observer, tref=tref, epoch=times[i]) for i in peaks]

    fig, (ax, plane) = plt.subplots(1, 2, figsize=(8.6, 4.5), width_ratios=[1.27, 1], layout="constrained")
    models = [
        ("Static", STATIC, "--", A_static),
        ("Parallax", PARALLAX, "-.", A_parallax),
        ("Parallax + LOM", "#b87329", ":", A_lom),
        ("Parallax + LOM + xallarap", XALLARAP, "-", A_full),
    ]
    for label, color, style, magnification in models:
        ax.plot(days, magnification, style, color=color, lw=1.8, label=label)
    ax.set(xlabel=r"Days from $t_{\rm ref}$", ylabel="Magnification", xlim=(-80, 80), xticks=[-80, -40, 0, 40, 80])
    ax.spines[["top", "right"]].set_visible(False)

    # In fixed sky axes, the two models with parallax but no xallarap share a track.
    plane.plot(static.real, static.imag, "--", color=STATIC, lw=1.8, label="Static")
    plane.plot(parallax.real, parallax.imag, "-.", color=PARALLAX, lw=1.8, label="Parallax")
    plot_peaks(ax, plane, days, A, peaks, snapshots)
    for panel in (ax, plane):
        panel.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, columnspacing=1)

    output = Path(__file__).resolve().parents[2] / "results" / "cpu" / "example"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "binary_motion.png", dpi=200)
    plt.close(fig)
    print(f"Saved binary_motion.png to {output}")


if __name__ == "__main__":
    main()
