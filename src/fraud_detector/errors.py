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


class TemporaryError(FraudDetectorError):
    """Something outside the program is unavailable: network, disk space, GPU. Try again later."""


class RunsFailedError(FraudDetectorError):
    """Runs of an experiment crashed for reasons that may not repeat."""


def is_out_of_memory(exc: BaseException) -> bool:
    """On the CPU, PyTorch reports it as a plain RuntimeError."""
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    text = str(exc)
    return isinstance(exc, RuntimeError) and (
        "not enough memory" in text or "can't allocate memory" in text
    )


class AlreadyRunningError(FraudDetectorError):
    """Another process is using the same output directory."""
