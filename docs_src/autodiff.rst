Differentiating a light curve
=============================

Where would another observation help constrain the source radius?
For the :doc:`binary event <usage>`, the derivative
:math:`\partial A/\partial\rho` measures how strongly the magnification
responds to a small change in radius at each observation time.

Setting up the event
--------------------

Use the same seven parameters and 500 observation times as before.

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

``jax.jacfwd`` differentiates the first argument by default. Here
that means varying the event parameters while holding the observation
times and limb darkening fixed. Use floating-point values for all
parameters you differentiate. The CPU integrator's adaptive loops
require forward mode.

.. code-block:: python

   jacobian = jax.jacfwd(mj.binary_lightcurve)(parameters, times, u1=0.5)
   print(jacobian["rho"].shape)  # (500,)

The derivative dictionary has the same keys as ``parameters``.
For example, ``jacobian["rho"][i]`` gives the change in magnification
per unit change in source radius at ``times[i]``.
If your fitter expects a matrix, :ref:`choose the free parameters
<fitting-motion-parameters>` to get one column for each of them.

Looking at one derivative
-------------------------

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

.. figure:: _static/binary_radius_derivative.png
   :alt: The radius derivative changes sign during the steep rise near day −0.6 and stays close to zero over most of the event.
   :width: 100%

   Increasing the radius raises the magnification near day −0.67
   and lowers it near day −0.58. The sign change reflects the smoothing
   of the sharp rise.

The maximum and minimum are only about two hours apart. The
:doc:`inference` example samples every four hours, so it resolves
little of this structure. For fixed source and blend fluxes, multiply
the derivative by :math:`F_s` to obtain the response in flux units.

.. _values-and-derivatives-in-one-call:

Magnification and derivatives in one call
-----------------------------------------

For repeated fits, evaluate the model once per parameter set.
With ``has_aux=True``, JAX differentiates the first output of
``with_value`` and returns the second unchanged.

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

How the image boundaries move
-----------------------------

In the :doc:`CPU finite-source integral <finite_source_cpu>`, each
cut enters and leaves the images at positions that depend on the
model parameters. Let :math:`\ell` be distance along a cut, and
:math:`p` a parameter such as :math:`\rho`. At each crossing the lens
map :math:`\mathcal L` takes the image point :math:`z(\ell)` to the
source limb, so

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
