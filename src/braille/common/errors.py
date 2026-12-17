class BrailleError(Exception):
    """Base error for expected project failures."""


class ConfigError(BrailleError):
    pass


class DataError(BrailleError):
    pass


class SnapshotError(DataError):
    pass


class SnapshotIntegrityError(SnapshotError):
    pass


class SnapshotMismatch(SnapshotError):
    pass


class ModelPackageError(BrailleError):
    pass


class InputError(BrailleError):
    pass


class TrackingError(BrailleError):
    pass
