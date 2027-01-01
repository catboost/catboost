#!/bin/sh
# Host linker driver for Cargo build scripts and proc-macros.
set -eu
root=${RUST_HOST_LINKER_ROOT:-$(CDPATH= cd -- "${0%/*}/.." && pwd)}
clang_root=${RUST_CLANG_ROOT:?RUST_CLANG_ROOT must point to the clang resource}
IFS= read -r host < "$root/host.txt"
tool=${0##*/}
case "$tool" in c++) compiler=clang++;; ld.lld) compiler=ld.lld;; *) compiler=clang;; esac
binary="$clang_root/bin/$compiler"

if [ "$tool" != ld.lld ]; then
case "$host" in
    x86_64-unknown-linux-gnu)
        for gcc_dir in "$root/runtime/usr/lib/gcc/x86_64-pc-linux-gnu/"*; do break; done
        set -- --target="$host" --sysroot="$root/runtime" \
            --gcc-install-dir="$gcc_dir" \
            "$@"
        static=no
        for arg in "$@"; do
            case "$arg" in -static|-static-pie) static=yes;; esac
        done
        # Native tools invoked by build.rs must run directly. Rust host artifacts
        # are loaded through the resource's runtime and must be relocatable.
        if [ "$static" = no ] && [ -z "${RUST_HOST_LINKER_ROOT:-}" ]; then
            set -- "$@" \
                "-Wl,--dynamic-linker=$root/runtime/usr/lib/ld-linux-x86-64.so.2" \
                "-Wl,-rpath,$root/runtime/usr/lib" \
                "-Wl,-rpath,$root/lib/rustlib/$host/lib"
        fi
        ;;
    aarch64-unknown-linux-gnu)
        for gcc_dir in "$root/host-sdk/usr/lib/gcc/aarch64-linux-gnu/"*; do break; done
        set -- --target="$host" --sysroot="$root/host-sdk" \
            --gcc-install-dir="$gcc_dir" "$@"
        ;;
    *-apple-darwin)
        set -- --target="$host" --sysroot="$root/host-sdk" "$@"
        ;;
esac
case "$host" in *-apple-darwin) linker=ld64.lld;; *) linker=ld.lld;; esac
if [ "$host" = x86_64-unknown-linux-gnu ]; then
    linker_path="$root/bin/ld.lld"
else
    linker_path="$clang_root/bin/$linker"
fi
# Put this after Rust's own -fuse-ld option, so the resource path wins.
set -- "$@" -fuse-ld=lld "--ld-path=$linker_path"
fi

if [ "$host" = x86_64-unknown-linux-gnu ]; then
    loader="$root/runtime/usr/lib/ld-linux-x86-64.so.2"
    if "$loader" --verify "$binary" 2>/dev/null; then
        exec "$loader" --library-path "$root/runtime/usr/lib:$clang_root/lib" \
            --argv0 "$binary" "$binary" "$@"
    fi
fi
exec "$binary" "$@"
