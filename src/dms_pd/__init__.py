"""Module téléphone / boisson du système de surveillance du conducteur (DMS)."""
__version__ = "1.0.0"


def __getattr__(name):
    if name == "PhoneDrinkMonitor":
        from .pipeline import PhoneDrinkMonitor
        return PhoneDrinkMonitor
    raise AttributeError(name)
