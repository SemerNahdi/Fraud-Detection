"""Expected failures. The CLI and API turn these into clean messages; anything else is a bug."""


class FraudDetectorError(Exception):
    """Base class for every failure this package raises on purpose."""


class ConfigError(FraudDetectorError):
    """The configuration file or an override is invalid."""


class DataError(FraudDetectorError):
    """Raw or prepared data is missing, malformed, or leaks between splits."""


class TrainingError(FraudDetectorError):
    """Training diverged or a checkpoint cannot be used."""


class BundleError(FraudDetectorError):
    """A trained model bundle or ONNX export is missing, incomplete, or incompatible."""


class InputError(FraudDetectorError):
    """A prediction request is invalid."""
