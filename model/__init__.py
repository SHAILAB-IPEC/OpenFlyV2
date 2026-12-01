"""Public AeroBrain model API."""

__all__ = ["AeroBrain", "AeroBrainConfig"]


def __getattr__(name):
    if name == "AeroBrain":
        from .aerobrain import AeroBrain
        return AeroBrain
    if name == "AeroBrainConfig":
        from .configuration import AeroBrainConfig
        return AeroBrainConfig
    raise AttributeError(name)
