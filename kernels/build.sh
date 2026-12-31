#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p target/oxide
cd target/oxide
# One build at a time, since cargo may start several.
if command -v flock >/dev/null; then
    exec 9>lock
    flock 9
fi
oxide="${1:-$HOME/.cargo/cuda-oxide/librustc_codegen_cuda.so}"
# Which compiler this is, by size and date. Another one compiles everything again, also an older one.
compiler=$(stat -L -c '%s %Y' "$oxide")
export RUSTC_BOOTSTRAP=1 CUDA_OXIDE_DEVICE_ARCH=sm_75
rustc +1.99.1 --crate-name cuda_device --crate-type lib --edition 2024 -O ../../kernels/src/intrinsics.rs
# The files compile side by side, each in its own folder, since the compiler uses fixed file names.
one() { # name, source, options
    mkdir -p "$1"
    cd "$1"
    # Up to date already? rustc lists the files that it read, one a line at the end.
    if [ -s "$1.ptx" ] && [ -s "$1.d" ] && [ "$(cat compiler 2>/dev/null)" = "$compiler" ]; then
        used=$(sed -n 's/^\(\.\..*\):$/\1/p' "$1.d")
        # shellcheck disable=SC2086
        if [ -n "$used" ] && new=$(find $used ../../../kernels/build.sh ../../../kernels/src/intrinsics.rs -newer "$1.ptx") && [ -z "$new" ]; then return; fi
    fi
    name=$1 source=$2
    shift 2
    rustc +1.99.1 --crate-name "$name" --extern cuda_device=../libcuda_device.rlib --crate-type lib --edition 2024 -O "$@" --emit=link,dep-info \
        -Zcodegen-backend="$oxide" "../../../kernels/src/$source.rs"
    # A barrier that the compiler copied into both arms of a branch would hang the GPU.
    calls=$(grep -c 'barrier();' "../../../kernels/src/$source.rs" || true)
    bars=$(grep -c 'bar\.sync' "$name.ptx" || true)
    if { [ "$source" = relay ] || [ "$source" = residual ] || [ "$source" = latent ]; } && [ "$bars" -ne "$calls" ]; then
        rm "$name.ptx"
        echo "error: $source.rs has $calls barriers, but $bars once compiled" >&2
        return 1
    fi
    case "$name" in
        *_pascal)
            if grep -q 'mma\.sync' "$name.ptx"; then
                rm "$name.ptx"
                echo "error: $name.ptx contains mma.sync unsupported on sm_61" >&2
                return 1
            fi
            sed -i 's/\.target sm_[0-9a-z]*/.target sm_61/; s/\.version [0-9.]*/.version 6.5/' "$name.ptx"
            ;;
    esac
    echo "$compiler" >compiler
}
jobs=
start() { one "$@" & jobs="$jobs $!"; }
start device device
start vector vector
start tiles_few tiles --cfg few
start tiles_many tiles
start trellis_few trellis --cfg few
start trellis_many trellis
start relay relay
start residual residual
start panels panels
start image image
start latent latent
start small small
# Pascal (sm_61) without tensor cores: warp-shuffle and dp4a fallbacks.
start vector_pascal vector --cfg pascal
start tiles_few_pascal tiles --cfg few --cfg pascal
start tiles_many_pascal tiles --cfg pascal
start trellis_few_pascal trellis --cfg few --cfg pascal
start trellis_many_pascal trellis --cfg pascal
start panels_pascal panels --cfg pascal
start image_pascal image --cfg pascal
start small_pascal small --cfg pascal
# Once more with products of 16 columns, which `src/gpu/driver.rs` takes for data centre cards.
export CUDA_OXIDE_DEVICE_ARCH=sm_80
start vector_deep vector --cfg deep
start tiles_few_deep tiles --cfg few --cfg deep
start tiles_many_deep tiles --cfg deep
start trellis_few_deep trellis --cfg few --cfg deep
start trellis_many_deep trellis --cfg deep
start panels_deep panels --cfg deep
start image_deep image --cfg deep
start small_deep small --cfg deep
# And products of E4M3, for RTX 40 and later.
export CUDA_OXIDE_DEVICE_ARCH=sm_89
start small_fp8 small --cfg deep --cfg fp8
for job in $jobs; do wait "$job"; done
