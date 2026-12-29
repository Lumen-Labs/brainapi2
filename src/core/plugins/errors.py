class PluginInstallError(Exception):
    pass


class IncompatiblePluginError(PluginInstallError):
    pass


class PluginIntegrityError(PluginInstallError):
    pass


class UnsafePluginArchiveError(PluginIntegrityError):
    pass


class PluginManifestMismatchError(UnsafePluginArchiveError):
    pass


class PluginRegistryUnavailableError(PluginInstallError):
    pass


class PluginDependencyError(PluginInstallError):
    pass
