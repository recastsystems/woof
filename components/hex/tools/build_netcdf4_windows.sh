#!/usr/bin/env bash
# The static netCDF-C (HDF5, zlib) the Windows programs link: the sources and the options of build_netcdf4_static.sh,
# compiled for x86_64-windows-gnu with zig's C compiler.
#
#   tools/build_netcdf4_windows.sh PREFIX
#
# Writes PREFIX/lib/libnetcdf.a, one archive as on Linux.
set -euo pipefail
prefix=$(mkdir -p "${1:?PREFIX}" && cd "$1" && pwd)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work="$prefix/build-work"; rm -rf "$work"; mkdir -p "$work/bin"; cd "$work"
export SOURCE_DATE_EPOCH=1738886400
jobs=${CARGO_BUILD_JOBS:-8}
# The pinned versions, sums and the fetch with its retries come from the Linux recipe.
eval "$(sed -n -e '/^zlib_version=/,/^netcdf_sha256=/p' -e '/^fetch() {/,/^}/p' -e '/^fetch zlib/,/^fetch netcdf/p' "$here/build_netcdf4_static.sh")"
tar -xzf zlib.tar.gz && tar -xzf hdf5.tar.gz && tar -xzf netcdf.tar.gz
zig=${ZIG:-"python3 -m ziglang"}
for tool in cc ar ranlib; do printf '#!/bin/sh\nexec %s %s "$@"\n' "$zig" "$tool" >"bin/$tool"; done
# netCDF names its build date (__DATE__, which SOURCE_DATE_EPOCH fixes), and hands a `struct stat` to _wstat64, the
# same layout once off_t has 64 bits (_FILE_OFFSET_BITS=64, as MinGW builds of it set) but another type to clang.
printf '#!/bin/sh\nexec %s cc -target x86_64-windows-gnu -D_FILE_OFFSET_BITS=64 -Wno-date-time -Wno-incompatible-pointer-types "$@"\n' "$zig" >bin/cc
printf '#!/bin/sh\nexec %s c++ -target x86_64-windows-gnu "$@"\n' "$zig" >bin/c++      # netCDF's project() asks for C++
# zlib gives its DLL a version resource with windres' options (-o OUT -i IN), which zig's rc does not take.  Only the
# static archive is kept (the DLL is deleted below), so the resource is an empty object.
cat >bin/rc <<EOF
#!/bin/sh
out=; while [ \$# -gt 0 ]; do [ "\$1" = -o ] && { out=\$2; shift; }; shift; done
printf '' | $zig cc -target x86_64-windows-gnu -x c -c - -o "\$out"
EOF
chmod +x bin/*
cat >windows.cmake <<EOF
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_C_COMPILER $work/bin/cc)
set(CMAKE_CXX_COMPILER $work/bin/c++)
set(CMAKE_AR $work/bin/ar CACHE FILEPATH "")
set(CMAKE_RANLIB $work/bin/ranlib CACHE FILEPATH "")
set(CMAKE_RC_COMPILER $work/bin/rc)
set(CMAKE_FIND_ROOT_PATH $work/deps)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
EOF
step() { "$@" >"$work/step.log" 2>&1 || { tail -60 "$work/step.log"; exit 1; }; }
build() { # NAME SOURCE OPTIONS...
  local name=$1 source=$2; shift 2
  step cmake -S "$source" -B "build-$name" -DCMAKE_TOOLCHAIN_FILE="$work/windows.cmake" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$work/deps" -DBUILD_SHARED_LIBS=OFF "$@"
  step cmake --build "build-$name" -j"$jobs"
  step cmake --install "build-$name"
  echo "$name built"
}
build zlib "zlib-$zlib_version" -DZLIB_BUILD_EXAMPLES=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
rm -f deps/lib/libzlib.dll.a deps/bin/*.dll; [ -f deps/lib/libz.a ] || mv deps/lib/libzlibstatic.a deps/lib/libz.a
# The run-time questions HDF5's configure asks, answered for x86-64 Windows: long double is the x87 type of 16 bytes.
runs=(); for q in H5_LDOUBLE_TO_LONG_SPECIAL H5_LONG_TO_LDOUBLE_SPECIAL H5_LDOUBLE_TO_LLONG_ACCURATE \
  H5_LLONG_TO_LDOUBLE_CORRECT H5_DISABLE_SOME_LDOUBLE_CONV H5_LDOUBLE_TO_INTEGER_WORKS; do
  runs+=("-D${q}_RUN=1" "-D${q}_RUN__TRYRUN_OUTPUT="); done
build hdf5 "hdf5-$hdf5_version" -DHDF5_BUILD_HL_LIB=ON -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF \
  -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_CPP_LIB=OFF -DBUILD_TESTING=OFF -DHDF5_ENABLE_Z_LIB_SUPPORT=ON \
  -DHDF5_ENABLE_SZIP_SUPPORT=OFF -DZLIB_INCLUDE_DIR="$work/deps/include" -DZLIB_LIBRARY="$work/deps/lib/libz.a" \
  -DHDF5_USE_ZLIB_STATIC=ON "${runs[@]}"
# HDF5's exported static target names zlib as the target ZLIB::ZLIB, which netCDF's symbol checks (try_compile) do not
# define, so the configure stops; the archive itself is what they mean.
sed -i "s#ZLIB::ZLIB#$work/deps/lib/libz.a#g" "$work"/deps/cmake/*.cmake
ls deps/lib
build netcdf "netcdf-c-$netcdf_version" -DNETCDF_ENABLE_NETCDF_4=ON -DNETCDF_ENABLE_HDF5=ON -DNETCDF_ENABLE_DAP=OFF \
  -DNETCDF_ENABLE_BYTERANGE=OFF -DNETCDF_ENABLE_LIBXML2=OFF -DNETCDF_ENABLE_NCZARR=OFF -DNETCDF_ENABLE_S3=OFF \
  -DNETCDF_ENABLE_TESTS=OFF -DNETCDF_ENABLE_EXAMPLES=OFF -DNETCDF_ENABLE_PLUGINS=OFF -DNETCDF_BUILD_UTILITIES=OFF \
  -DNETCDF_ENABLE_FILTER_TESTING=OFF -DHDF5_ROOT="$work/deps" -DHDF5_USE_STATIC_LIBRARIES=ON \
  -DHDF5_DIR="$work/deps/cmake" -DZLIB_INCLUDE_DIR="$work/deps/include" -DZLIB_LIBRARY="$work/deps/lib/libz.a"
mkdir -p "$prefix/lib" "$prefix/include"; cp deps/include/netcdf*.h "$prefix/include/"
{ echo "create $prefix/lib/libnetcdf.a"; for a in netcdf hdf5_hl hdf5 z; do echo "addlib $work/deps/lib/lib$a.a"; done
  echo save; echo end; } | bin/ar -M
bin/ranlib "$prefix/lib/libnetcdf.a"; ls -l "$prefix/lib"
rm -rf "$work"
