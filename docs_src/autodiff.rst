Differentiating a light curve
=============================

For the :ref:`static binary example <setting-up-the-event>`, we
calculate the derivatives of :math:`A(t)` with respect to the seven
event parameters. We use :math:`\partial A/\partial\rho` to identify
the epochs most sensitive to the source radius.

Setting up the event
--------------------

We evaluate the derivatives at :math:`\rho=0.005` on the same
500-point time grid as the light curve.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   times = jnp.linspace(-5.0, 10.0, 500)
   parameters = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.001, s=1.0, rho=0.005,
   )

Calculating the Jacobian
------------------------

The adaptive CPU integrator requires forward-mode differentiation.
By default, ``jax.jacfwd`` differentiates the first argument
(``parameters``) at fixed ``times`` and ``u1``. Use floating-point
values for the parameters.

.. code-block:: python

   jacobian = jax.jacfwd(mj.binary_lightcurve)(parameters, times, u1=0.5)
   print(jacobian["rho"].shape)  # (500,)

For this dictionary input, ``jacobian["rho"][i]`` is
:math:`\partial A(t_i)/\partial\rho`. Each key in ``parameters``
gives one column of the Jacobian. With a
:ref:`parameter vector <lightcurve-vectors>` as input, the result is
a matrix with one row per epoch and one column per parameter.
See :ref:`fitting-motion-parameters` to select the free parameters.

.. _looking-at-one-derivative:

Derivative with respect to the source radius
--------------------------------------------

.. figure:: _static/binary_radius_derivative.png
   :alt: The derivative with respect to source radius is positive near day −0.67 and negative near day −0.58. It is close to zero over most of the event.
   :width: 100%

   A :ref:`larger source <source-radius-comparison>` smooths the rise
   near the peak. It increases the magnification near day −0.67 and
   decreases it near day −0.58.

The maximum and minimum of :math:`\partial A/\partial\rho` are
2.2 hours apart on this grid. The :doc:`HMC example <inference>`
has a four-hour cadence and only one observation between these extrema.
For fixed source and blend fluxes, the corresponding flux derivative
is :math:`\partial F/\partial\rho=F_s\,\partial A/\partial\rho`.

.. code-block:: python

   import matplotlib.pyplot as plt

   A = mj.binary_lightcurve(parameters, times, u1=0.5)
   fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True,
                            layout="constrained")
   axes[0].plot(times, A, color="C0")
   axes[0].set_ylabel("Magnification")
   axes[1].axhline(0, color="0.8", linewidth=0.8)
   axes[1].plot(times, jacobian["rho"], color="C1")
   axes[1].set(xlabel="Time (days)", ylabel=r"$\partial A / \partial\rho$")
   plt.show()

.. _values-and-derivatives-in-one-call:

Magnification and derivatives in one call
-----------------------------------------

In a fit, the residuals and their Jacobian often require the same
model evaluation. With ``has_aux=True``, JAX differentiates the first
copy of ``A`` in ``return A, A`` and returns the second unchanged.

.. code-block:: python

   def with_value(parameters, times):
       A = mj.binary_lightcurve(parameters, times, u1=0.5)
       return A, A

   value_and_jacobian = jax.jit(jax.jacfwd(with_value, has_aux=True))
   jacobian, A = value_and_jacobian(parameters, times)

The :doc:`binary and triple examples <examples/index>` plot all seven
binary or ten triple derivatives. See :doc:`working_with_jax` for
compilation and GPU use.

.. _cpu-crossing-derivatives:
.. _how-the-image-boundaries-move:

Derivatives of image boundary positions
---------------------------------------

In the :doc:`CPU finite-source integral <finite_source_cpu>`, the
integration limits are the intersections of a line or ray with the
image boundaries. Let :math:`\ell` be the distance along the line
or ray and :math:`p` a parameter such as :math:`\rho`. At each
intersection, the lens map :math:`\mathcal L` maps :math:`z(\ell)`
to the limb of the source centred at :math:`w_c`,

.. math::

   H(\ell,p)=|\mathcal L(z(\ell))-w_c|^2-\rho^2=0.

For a simple crossing, ``real_crossings`` in ``line_roots.py``
differentiates this equation implicitly,

.. math::

   \frac{d\ell}{dp}=-\frac{\partial H/\partial p}{\partial H/\partial \ell}.

At a tangency the roots merge and the denominator vanishes.
The CPU differentiates through the selected cuts and panels.
A small parameter change can alter that selection. Near a caustic,
check derivatives against an independent calculation even if the
:ref:`flux integrals have converged <cpu-convergence>`.
