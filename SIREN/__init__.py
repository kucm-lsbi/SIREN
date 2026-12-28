"""SIREN RNA–small molecule screening inference."""

from importlib import import_module

__version__ = "0.2.0"
__all__ = ["RNALigandInteractionModel", "SIRENPreprocessor", "SIRENPredictor"]


def __getattr__(name):
    modules = {
        "RNALigandInteractionModel": ".model",
        "SIRENPreprocessor": ".preprocessing",
        "SIRENPredictor": ".prediction",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
