"""Check whether the optional GPU tests can run on this host."""

try:
    import jax
except Exception:  # pragma: no cover
    jax = None


def has_cuda() -> bool:
    """Return whether JAX can enumerate devices through its GPU or CUDA backend."""
    if jax is None:
        return False
    for backend in ("gpu", "cuda"):
        try:
            return len(jax.devices(backend)) > 0
        except Exception:
            pass
    return False
