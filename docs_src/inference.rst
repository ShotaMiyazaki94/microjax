HMC injection–recovery
======================

We simulate 360 flux measurements of the
:ref:`static binary event <setting-up-the-event>` over 60 days, with
a cadence of about four hours and 3% photometric errors. We fit the
seven event parameters with NumPyro's No-U-Turn Sampler (NUTS), a
Hamiltonian Monte Carlo method. The source and blend fluxes are
marginalized analytically.

Example results
---------------

.. figure:: _static/hmc_lightcurve.png
   :alt: Simulated flux measurements and posterior light curves for the full event and the peak, with residuals relative to the injection.
   :width: 100%
   :target: _static/hmc_lightcurve.png

   The grey points are the simulated data and the dashed orange curve
   is the injected model. The blue curve and band show the posterior
   median and central 68% interval of the model flux, including
   uncertainty in :math:`F_s` and :math:`F_b`. Both lower panels show
   :math:`(F-F_{\rm inj})/\sigma` for the data and the fitted model.
   Only the data include measurement noise.

.. figure:: _static/hmc_corner.png
   :alt: Posterior distributions for seven event parameters and two fluxes. The source radius spans nearly two decades.
   :width: 100%
   :target: _static/hmc_corner.png

   Orange lines mark the injected values. The blue contours enclose
   approximately 68% and 95% of each two-dimensional posterior.
   The plot uses :math:`10^3 q`, :math:`\alpha` in degrees and
   :math:`\log_{10}\rho`.

All seven injected values lie within the central 95% posterior
intervals.

.. csv-table:: Event-parameter summaries from this run
   :header: "Parameter", "Injected", "Median", "Central 95% interval", "ESS"
   :widths: 18 14 18 36 14

   ":math:`t_0` [day]", "0", "−0.0109", "[−0.0347, 0.0131]", "617"
   ":math:`t_E` [day]", "10", "9.88", "[9.34, 10.51]", "687"
   ":math:`u_0`", "0.1", "0.1013", "[0.0921, 0.1112]", "671"
   ":math:`q`", "0.001", "1.16×10⁻³", "[8.04×10⁻⁴, 1.47×10⁻³]", "308"
   ":math:`s`", "1", "1.004", "[0.982, 1.017]", "323"
   ":math:`\alpha` [deg]", "50", "49.51", "[47.72, 51.19]", "561"
   ":math:`\rho`", "0.005", "8.47×10⁻⁴", "[1.09×10⁻⁴, 7.05×10⁻³]", "386"

ESS is the effective sample size. These intervals describe one local
solution with :math:`u_0>0`. For this static binary, the reflected
trajectory :math:`(-u_0,-\alpha)` gives the same light curve.
The fit does not exclude other solutions.

This run used microJAX
`0529a12 <https://github.com/ShotaMiyazaki94/microjax/commit/0529a12>`_,
JAX 0.8.0 and NumPyro 0.19.0 in double precision. We retained 1,000
draws from one chain after 500 warm-up steps. No divergences occurred
and no iteration reached the maximum tree depth.

.. _looking-at-one-derivative:

Source radius and cadence
~~~~~~~~~~~~~~~~~~~~~~~~~

The source radius is poorly constrained. Its 95% interval extends
almost to the prior lower bound of :math:`10^{-4}`. The injected
source radius crossing time :math:`t_* = \rho t_E = 1.2` hours is
shorter than the four-hour cadence.

On the 500-point grid of the :ref:`binary example <parameter-derivatives>`,
:math:`\partial A/\partial\rho` reaches its maximum on day −0.671
and its minimum on day −0.581. A small increase in :math:`\rho` raises
the magnification at the first epoch and lowers it at the second.
Only one simulated observation (day −0.585) falls in the 2.2 hours
between these extrema.

Running the example
-------------------

Run the following commands from the root of a
:ref:`local checkout <installing-from-source>`. The script imports
``plot.py`` from ``example/hmc/``.
**Each run replaces** ``results/hmc/binary/``.

.. code-block:: sh

   python -m pip install -e . 'numpyro>=0.19' scipy matplotlib corner
   python example/hmc/injection_recovery.py

Start a new Python process so the script can configure six CPU
devices before importing microJAX. At each model evaluation, it
distributes the 360 observation times among the devices, following the
`microlux example <https://github.com/CoastEgo/microlux/blob/master/example/KB0371.py>`_.
The local fit precedes NUTS. In the run above, the fit took about
10 seconds and NUTS took 190 seconds including compilation and
warm-up. These times exclude posterior light curves and plots.

Data and priors
---------------

Observations are equally spaced from day −30 to day 30. Both the
injection and the fit use linear limb darkening ``u1=0.5`` and the
same flux model,

.. math::

   F(t) = F_s A(t; t_0,t_E,u_0,q,s,\alpha,\rho) + F_b.

The injected fluxes are :math:`F_s=1` and :math:`F_b=0.2`.
The noise is independent and Gaussian with
:math:`\sigma(t)=0.03 F_{\rm inj}(t)`. These errors remain fixed
during the fit.

.. list-table:: Independent priors
   :header-rows: 1

   * - Distribution
     - Parameters and ranges
   * - Uniform
     - :math:`t_0` from −1 to 1 day, :math:`u_0` from 0 to 1,
       :math:`\alpha` from :math:`-\pi` to :math:`\pi` radians
   * - Log-uniform
     - :math:`t_E` from 1 to 100 days, :math:`q` from 10⁻⁴ to 1,
       :math:`s` from 0.5 to 2, :math:`\rho` from 10⁻⁴ to 0.05
   * - Gaussian
     - :math:`F_s` and :math:`F_b`, each with mean zero and standard
       deviation 10 in the chosen flux units

Marginalizing the fluxes
------------------------

For each trial parameter vector :math:`\theta`, form a matrix :math:`M` with columns
:math:`A(t;\theta)` and 1. The flux model is linear in
:math:`\beta=(F_s,F_b)^\mathsf{T}`. With measurement covariance
:math:`V=\mathrm{diag}(\sigma^2)` and prior covariance
:math:`\Lambda=10^2 I`, integrating over :math:`\beta` gives the
likelihood for the observed flux vector :math:`f`,

.. math::

   p(f\mid\theta) = \mathcal{N}\!\left(f;\,0,\,V+M\Lambda M^\mathsf{T}\right).

The function ``flux_terms`` passes the variances ``error**2`` to
:func:`microjax.likelihood.nll_ulens`. This evaluates the marginal
likelihood, including the determinant term, by solving a
:math:`2\times2` system. The NumPyro model adds the result as a log
likelihood.

.. literalinclude:: ../example/hmc/injection_recovery.py
   :language: python
   :start-at: magnification = forward_model(parameters, times)
   :end-at: numpyro.factor("flux", -nll)
   :dedent: 4

For each posterior sample of :math:`\theta`, the script draws both fluxes jointly
from their conditional Gaussian posterior. Its precision is
:math:`B=\Lambda^{-1}+M^\mathsf{T}V^{-1}M` and its mean is
:math:`B^{-1}M^\mathsf{T}V^{-1}f`. Both figures use the resulting
1,000 joint draws.

Initialization and sampling
---------------------------

The script maps each bounded event parameter to a unit interval
using its prior, then takes the logit to obtain unbounded coordinates
:math:`z`. Starting from ``INITIAL``, L-BFGS-B finds a local posterior
mode in these coordinates, including the Jacobian of the transform.

Following `numpyro-inferutils <https://github.com/kemasuda/numpyro-inferutils>`_,
the script estimates a local covariance :math:`C_{\rm fit}` from
the residual Jacobian (``jax.jacfwd``) and the transformed prior curvature.
To reduce correlations, the sampler works in coordinates :math:`w`
defined by

.. math::

   z = z_{\mathrm{fit}} + Lw, \qquad LL^\mathsf{T} = C_{\mathrm{fit}}.

NUTS starts near :math:`w=0` and adapts its dense mass matrix and step
size during warm-up. The transformation stays fixed. The CPU integrator
requires ``forward_mode_differentiation=True``.

Saved output
------------

In ``results/hmc/binary/``, ``run.json`` records the settings and
``summary.json`` gives the parameter intervals and diagnostics.
``samples.npz`` holds the event parameters in physical units with
``alpha`` in radians. In ``curves.npz``, each row of ``flux_draws``
contains the source and blend fluxes for the corresponding row of
``model_flux``. The dense plotting grid adds no data to the fit.

To redraw the figures from the saved arrays, run

.. code-block:: sh

   python example/hmc/plot.py
