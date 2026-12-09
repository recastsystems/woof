"""Native cloud-input ABI required by the active F08 derivative image."""
import ctypes

F08_ACTIVE_SHA256 = "f4a957149af98d7c9e163e4984175fa8a0e1da3652a19dabb4a88e78d310b9cf"


def check_tempo_library(manifest, library):
    """Bind a C ABI session to the active image's shadow layout before opening its trajectory."""
    if "training_cloud_onset" in manifest:
        onset = getattr(library, "hexad_cloud_onset_radius_abi", None)
        if onset is None:
            raise ValueError("the named library cannot project the held cloud-onset radius")
        onset.argtypes = []
        onset.restype = ctypes.c_uint32
        if onset() != 1:
            raise ValueError("unsupported native training cloud-onset radius ABI")
    tempo = manifest.get("tempo", {})
    pin = tempo.get("cubin_sha256") or ""
    # Native manifest validation accepts a prefix of at least eight hex digits.
    if tempo.get("mode") != "all" or len(pin) < 8 or not F08_ACTIVE_SHA256.startswith(pin):
        return
    feature = getattr(library, "hexad_tempo_bl_abi", None)
    if feature is not None:
        feature.argtypes = []
        feature.restype = ctypes.c_uint32
        if feature() == 1:
            return
    raise ValueError("The active F08 image requires a libhexad_phys.so with TEMPO cloud-input ABI 1")
