HMC injection–recovery
======================

How well can we recover the parameters of the :doc:`binary event <usage>`
with one measurement every four hours?
We simulate 360 observations over 60 days and fit the seven event
parameters with NumPyro's No-U-Turn Sampler (NUTS), a form of Hamiltonian
Monte Carlo. We integrate out the source and blend fluxes analytically.

Example results
---------------

.. figure:: _static/hmc_lightcurve.png
   :alt: Simulated flux measurements and posterior light curves for the full event and the peak, with residuals relative to the injection.
   :width: 100%
   :target: _static/hmc_lightcurve.png

   Grey points show the observations. Orange marks the injected curve.
   Blue shows the posterior median and central 68% interval for the model
   flux, including uncertainty in both flux parameters.

Both lower panels show differences from the **injected curve** in units
of the observational error, :math:`\sigma(t)=0.03 F_{\rm inj}(t)`.
The blue band describes uncertainty in the model. The grey points also
include measurement noise.

.. figure:: _static/hmc_corner.png
   :alt: Posterior distributions for seven event parameters and two fluxes. The source radius spans nearly two decades.
   :width: 100%
   :target: _static/hmc_corner.png

   Orange marks the injected parameters. Blue contours enclose about
   68% and 95% of each pairwise distribution. The source radius is
   plotted on a logarithmic scale.

All seven injected values lie within their central 95% intervals, but
**the source radius remains poorly constrained**. The source moves by
one radius in :math:`\rho t_E = 1.2` hours. Few measurements sample
the sharp feature where the
:doc:`radius derivative <autodiff>` is largest. The lower end of the
interval for :math:`\rho` lies close to its prior cutoff.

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

This run at `0529a12 <https://github.com/ShotaMiyazaki94/microjax/commit/0529a12>`_
used JAX 0.8.0 and NumPyro 0.19.0 in double precision. One chain
produced 1,000 draws after 500 warm-up steps, with no divergences or
tree-depth limit hits. ESS is the effective sample size. The chain
explored the local solution and cannot rule out other modes.

Running the example
-------------------

From a :doc:`local checkout <getting_started>`, run the following commands.
**Each run replaces** ``results/hmc/binary/``.

.. code-block:: sh

   python -m pip install -e . 'numpyro>=0.19' scipy matplotlib corner
   python example/hmc/injection_recovery.py

Start a fresh process so the script can configure six CPU devices
before importing microJAX. They share the observation times within
each model evaluation, following the
`microlux example <https://github.com/CoastEgo/microlux/blob/master/example/KB0371.py>`_.
The local fit runs before the NUTS progress bar
appears. In the run above, the fit took about 10 seconds and NUTS took
190 seconds including compilation and warm-up. Generating the posterior
curves and plots takes additional time.

Data and priors
---------------

Observations are equally spaced from day −30 to day 30. Both the
injection and the fit use linear limb darkening ``u1=0.5`` and the
same flux model,

.. math::

   F(t) = F_s A(t; t_0,t_E,u_0,q,s,\alpha,\rho) + F_b.

The injected fluxes are :math:`F_s=1` and :math:`F_b=0.2`. Each
measurement has independent Gaussian noise with a standard deviation
of 3% of its injected flux. The fit keeps these error bars fixed.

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

The script's ``flux_terms`` function calls :func:`microjax.likelihood.nll_ulens`.
It solves a two-by-two system and includes the determinant term.
Only the seven event parameters enter the sampler. The last three
lines of the NumPyro model add the marginal log likelihood.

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
