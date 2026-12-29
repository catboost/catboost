CatBoost Rust Package
======================

### Prerequisites

The minimal supported Rust version is 1.64.0 .

1. CatBoost Rust package uses `catboost-sys` crate inside that is a wrapper around [`libcatboostmodel` library](https://catboost.ai/docs/en/concepts/c-plus-plus-api_dynamic-c-pluplus-wrapper) with an exposed C API.
In order to build it some environment setup is necessary. Modern versions of CatBoost use CMake build system, build environment setup for CMake is described [here](https://catboost.ai/docs/en/installation/build-environment-setup-for-cmake), CatBoost versions before 1.2 used Ya Make build system, build environment setup for YaMake is described [here](https://catboost.ai/docs/en/installation/build-environment-setup-for-ya-make).

2. This package uses [bindgen](https://rust-lang.github.io/rust-bindgen/introduction.html) to generate bindings that has [its own requirements](https://rust-lang.github.io/rust-bindgen/requirements.html).

3. If you run into issues on Windows like `stdbool.h not found` you should set up the environment for the appropriate version of Microsoft Visual Studio C++ toolset before running `cargo` so `bindgen` can find this header.

    It can be done with these commands (in PowerShell):

    ```
    Import-Module "<VSDiskDrive>:\Program Files\Microsoft Visual Studio\<VSVersion>\<Edition>\Common7\Tools\Microsoft.VisualStudio.DevShell.dll
    Enter-VsDevShell -VsInstallPath "<VSDiskDrive>:\Program Files\Microsoft Visual Studio\<VSVersion>\<Edition>" -DevCmdArguments "-vcvars_ver=<VCVars>"
    ```

    where
     - `<VSDiskDrive>` is the disk drive where Visual Studio is installed, e.g. `C`
     - `<VSVersion>` is the version of Visual Studio, e.g. `2022`
     - `<Edition>` is the edition of Visual Studio, e.g. `Community`, `Enterprise`
     - `<VCVars>` is the version of Visual C++ toolset, e.g. `14.40`.

     Using the same toolset that has been used for building `libcatboostmodel` library mentioned above is recommended for consistency.

### Building

```
cargo build
```

#### GPU support

[CUDA](https://developer.nvidia.com/cuda) support is available for Linux and Windows target platforms.

Inference on CUDA GPUs is currently supported only for models with exclusively numerical features.

It is disabled by default and can be enabled by adding `gpu` to cargo's features list, for example:

```
cargo build --features "gpu"
```

CUDA architectures to generate device code for are specified using [`CMAKE_CUDA_ARCHITECTURES` variable](https://cmake.org/cmake/help/v3.24/variable/CMAKE_CUDA_ARCHITECTURES.html), although the default value is non-standard, [specified in `cuda.cmake`](https://github.com/catboost/catboost/blob/5fb7b9def07f4ea2df6dcc31b5cd1e81a8b00217/cmake/cuda.cmake#L7). The default value is intended to provide broad GPU compatibility and supported only when building with CUDA 11.8.
The most convenient way to override the default value is to use [`CUDAARCHS` environment variable](https://cmake.org/cmake/help/v3.24/envvar/CUDAARCHS.html).


### Basic usage example

1. Add a dependency to your Cargo.toml

```
[dependencies]
catboost = { git = "https://github.com/catboost/catboost" }
```

You can choose from linking to shared and static versions of the library by specifying `CATBOOSTMODEL_STATIC` and `CATBOOSTMODEL_DYNAMIC` environment variables.

#### Dynamic linking

It is the default setting.

You can also explicitly set an environment variable `CATBOOSTMODEL_DYNAMIC=1` before running `cargo`.

#### Static linking

Set an environment variable `CATBOOSTMODEL_STATIC=1` before running `cargo`.

Alternatively, you can enable static linking by adding `static-link` feature to `catboost` dependency in your `Cargo.toml` but this approach is less flexible, especially for library crates, as features are additive globally.

```
[dependencies]
catboost = { git = "https://github.com/catboost/catboost", features = ["static-link"] }
```

Windows-specific issues of static linking:

  - Note that the underlying `catboostmodel` library only supports static linking to CRT library on Windows for now. See https://github.com/catboost/catboost/issues/3312.
    It is not the default setting for Rust builds in general, you have to enable [target feature `crt-static`](https://rust-lang.github.io/rfcs/1721-crt-static.html#specifying-dynamicstatic-c-runtime-linkage).

  - Rust builds always link with the Release version of CRT library on Windows. See https://github.com/rust-lang/libs-team/issues/211 and https://github.com/rust-lang/rust/issues/39016

    Debug builds of `catboostmodel` library are incompatible with linking to the Release version of CRT library on Windows, hence `catboostmodel` library will always be built in `Release` mode itself in this configuration.


2. Now you can apply pretrained model in your code:
```rust
// Bring catboost module into the scope
use catboost;

fn main() {
    // Load the trained model
    let model = catboost::Model::load("tmp/model.bin").unwrap();

    println!("Number of cat features {}", model.get_cat_features_count());
    println!("Number of float features {}", model.get_float_features_count());

    // Apply the model
    let prediction = model
        .calc_model_prediction(
            vec![
                vec![-10.0, 5.0, 753.0],
                vec![30.0, 1.0, 760.0],
                vec![40.0, 0.1, 705.0],
            ],
            vec![
                vec![String::from("north")],
                vec![String::from("south")],
                vec![String::from("south")],
            ],
        )
        .unwrap();
    println!("Prediction {:?}", prediction);
}
```

### Documentation
Run `cargo doc --open` in `catboost/rust-package` directory.

### Tests

Run `cargo test` in `catboost/rust-package` directory.

Tests with GPU can be enabled by adding `gpu` to cargo's features list, for example:

```
cargo test --features "gpu"
```

### Selecting the CatBoost library

An explicit environment setting overrides the additive `static-link` feature.
Use either `CATBOOSTMODEL_STATIC=1` or `CATBOOSTMODEL_DYNAMIC=0` for static
linkage. The inverse selects dynamic linkage. If both are set they must
be opposites. With neither set, the feature decides.

Set `CARGO_CATBOOSTMODEL_LIB_SOURCE` to one of the following values.

* `BUILD` (default) compiles the checkout. For example, run
  `CATBOOSTMODEL_STATIC=1 cargo build --release --target aarch64-unknown-linux-gnu`
  with a configured Rust linker, target headers, Clang, CMake and Conan.
  Linux cross builds use the matching CatBoost toolchain and Conan profile.
  Override them with `CATBOOSTMODEL_CMAKE_TOOLCHAIN` and
  `CATBOOSTMODEL_CONAN_PROFILE`. macOS maps arm64 and x86_64.
  Linux to Android additionally requires `ANDROID_NDK_ROOT` or `ANDROID_NDK_HOME`.
  A platform mapping does not provision a compiler or sysroot.
* `SYSTEM` skips compilation and downloads. Set `CATBOOSTMODEL_LIB_DIR`
  to an absolute directory of ABI-compatible target libraries or rely on
  the linker's search path. Static builds require both the regular and
  global archives. Use this mode for offline builds with local artifacts.
* `BINARY_RELEASE` uses Python 3 to query the official CatBoost GitHub
  release API. It supports dynamic CPU builds for GNU Linux x86_64 and
  AArch64, macOS x86_64 and arm64, and Windows MSVC x86_64.
  `CATBOOSTMODEL_RELEASE` defaults to `latest`. Set it to a stable tag
  such as `v1.2.10` for a repeatable version. Use `CATBOOSTMODEL_DYNAMIC=1`
  if a dependency enables static linking. The helper selects target assets,
  checks SHA-256 before replacing cached files and rejects missing digests.
  GitHub supplies both files and digests, so this checks integrity and does
  not provide an independent signature. The API is queried when the build
  script runs. Cargo may reuse an unchanged build. To refresh latest,
  clean the catboost-sys package or change the tag.

All modes use bindgen with this checkout's headers. Match the library to the
API you use and provide the shared library at runtime. Downloaded files are
under `OUT_DIR/binary-release/<tag>`.

### Rust CI

The Rust CatBoost workflow runs configuration and downloader tests, checks
failure cases, and loads the example model using both release and system
libraries. Use the manual source_builds option for native shared, native
static and AArch64 static builds with QEMU. For offline checks run these
commands from catboost-sys.

```sh
rustc --edition 2018 --test tests/config.rs -o /tmp/catboost-config
/tmp/catboost-config
python3 -m unittest discover -s tests -v
```
