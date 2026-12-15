# Example scripts

From the repository root, install microJAX and Matplotlib with
`python -m pip install -e . matplotlib`. Follow each link for commands,
figures and output files.

| Calculation | Binary lens | Triple lens |
| --- | --- | --- |
| Light curve and Jacobian on CPU | [Seven parameters](cpu/README.md#binary-lens) | [Ten parameters](cpu/README.md#triple-lens) |
| Light curve and Jacobian on GPU | [Binary](gpu/jacobian-binary/README.md) | [Triple](gpu/jacobian-triple/README.md) |
| GPU comparison with VBMicrolensing | [Binary](gpu/compare-binary-vbml/README.md) | [Triple](gpu/compare-triple-vbml/README.md) |

The [HMC example](hmc/README.md) fits simulated binary-lens photometry on
CPU. Install its additional dependencies before running it.
