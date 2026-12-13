"""Compare a static binary, annual parallax and Keplerian lens motion."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

import microjax as mj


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

    days = times - tref
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    ax.plot(days, A_static, "--", color="#49525c", lw=1.7, label="Static")
    ax.plot(days, A_parallax, "-.", color="#087e98", lw=1.8, label="Parallax")
    ax.plot(days, A_lom, color="#942942", lw=1.7, label="Parallax + LOM")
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
