"""The names and words a run may use for an option, checked before anything is built or downloaded."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from difflib import get_close_matches

from .radshared_v842 import OVERLAP

#: The cloud words the RRTMG schemes have (mpas_atmphys_driver_radiation_lw.F:845-863).
CLOUD_WORDS = {"config_radt_cld_overlap": tuple(OVERLAP),
               "config_radt_cld_dcorrlen": ("constant", "latitude_varying")}


def closest(word: str, known: Iterable[str]) -> str:
    """`` Did you mean X?`` for the known spelling nearest ``word``, or nothing when none is near."""
    names = {str(name).casefold(): str(name) for name in known}
    near = get_close_matches(str(word).casefold(), names, n=1, cutoff=0.75)
    return f" Did you mean {names[near[0]]}?" if near else ""


def check_cloud_words(options: Mapping[str, object]) -> None:
    """Refuse a cloud-overlap or decorrelation word the radiation schemes do not have.

    THE BREAKAGE THIS PREVENTS (0.7.13): ``config_radt_cld_overlap=max_random`` became code 0, which gives solar and
    infrared radiation no cloud at all, and the forecast ran to its end without a word about it; ``hrrrv5`` stopped on a
    bare KeyError after its downloads."""
    for key, words in CLOUD_WORDS.items():
        value = str(options.get(key, words[0])).strip()
        if value not in words:
            raise ValueError(f"{key}={value!r} is not a choice; use one of {', '.join(words)}.{closest(value, words)}")


#: Settings hex itself reads from a namelist, which no MPAS Registry has.
HEX_OPTIONS = ("config_numerics", "config_physics_mode", "config_physics_correct_skip", "config_radt_mcica_seed",
               "config_tempo_version", "config_tempo_hailhyperaware")
#: Its own group, and the stochastic physics group of NOAA's namelists, which no Registry declares and hex reads
#: (woof.hex.stochastic.resolve_options).
HEX_GROUPS = ("hex_mpasphys", "nam_stochy")


def check_namelist_names(root, namelist: Mapping[str, Mapping[str, object]]) -> None:
    """Refuse a namelist group or option the suite's MPAS Registry (``root``) does not have, as native MPAS does.

    THE BREAKAGE THIS PREVENTS (0.7.13): ``config_rayleigh_dampu = true``, ``config_zdd = 5000.0`` and
    ``config_number_of_substeps = 6`` were stored under their own names and never read, so the forecast ran with no
    upper damping, the old damping height and four acoustic steps, and said nothing."""
    groups = {record.get("name").casefold(): {option.get("name").casefold(): option.get("name")
                                              for option in record.findall("nml_option")}
              for record in root.iter("nml_record")}
    owners = {key: (name, group) for group, options in groups.items() for key, name in options.items()}
    wrong = []
    for group, options in namelist.items():
        if group.casefold() in HEX_GROUPS:
            continue
        known = groups.get(group.casefold())
        if known is None:
            wrong.append(f"there is no namelist group &{group}.{closest(group, groups)}")
            continue
        for option in options:
            key = option.casefold()
            if key in known or key in HEX_OPTIONS:
                continue
            if key in owners:
                wrong.append(f"{owners[key][0]} belongs in &{owners[key][1]}, not in &{group}.")
            else:
                wrong.append(f"&{group} has no option {option}.{closest(option, [*known.values(), *owners])}")
    if wrong:
        raise ValueError("The namelist names settings this suite does not have: " + " ".join(wrong))
