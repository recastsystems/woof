#!/usr/bin/env bash
# The renderer alone was once built here from a list of patches of its own, which fell behind the wheel's. One recipe
# builds every map program: tools/build_s2s_diagnostics.sh ENGINE_SOURCE BUILD_OUTPUT.
exec bash "$(dirname "${BASH_SOURCE[0]}")/build_s2s_diagnostics.sh" "$@"
