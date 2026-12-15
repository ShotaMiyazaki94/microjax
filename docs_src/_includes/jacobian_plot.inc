.. raw:: html

   <details><summary>Plotting code for the light curve and Jacobian (saves lightcurve.png)</summary>

.. literalinclude:: /../example/cpu/lightcurve.py
   :language: python
   :start-at: import matplotlib.pyplot as plt
   :end-before: def main()
   :append: save_plot("lightcurve.png", times, A, obs_times, J, p, u1=0.5)

.. raw:: html

   </details>
