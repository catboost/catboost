extern crate bindgen;

mod build_config;
use build_config::{link_static, platform, source, Source};
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn setting(name: &str) -> Option<String> {
    println!("cargo:rerun-if-env-changed={}", name);
    match env::var(name) {
        Ok(value) if !value.trim().is_empty() => Some(value),
        Err(env::VarError::NotPresent) => None,
        _ => panic!("{} must be nonempty UTF-8", name),
    }
}

fn run(cmd: &mut Command) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("Cannot run {:?}: {}", cmd, e));
    assert!(status.success(), "{:?} failed with {}", cmd, status);
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let host = env::var("HOST").unwrap();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let abi = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let stat = link_static(
        setting("CATBOOSTMODEL_STATIC").as_deref(),
        setting("CATBOOSTMODEL_DYNAMIC").as_deref(),
        cfg!(feature = "static-link"),
    );
    let mode = source(setting("CARGO_CATBOOSTMODEL_LIB_SOURCE").as_deref());
    let msvc_static = stat && os == "windows" && abi == "msvc";
    if msvc_static && mode == Source::Build {
        assert!(
            env::var("CARGO_CFG_TARGET_FEATURE")
                .unwrap_or_default()
                .split(',')
                .any(|f| f == "crt-static"),
            "Static CatBoost on MSVC requires -C target-feature=+crt-static"
        );
    }
    let headers = Path::new("../../libs/model_interface")
        .canonicalize()
        .unwrap();
    let directory = match mode {
        Source::System => setting("CATBOOSTMODEL_LIB_DIR").map(|dir| {
            let path = PathBuf::from(dir);
            assert!(
                path.is_absolute() && path.is_dir(),
                "CATBOOSTMODEL_LIB_DIR must be an existing absolute directory"
            );
            path
        }),
        Source::Release => {
            assert!(
                !stat && !cfg!(feature = "gpu"),
                "BINARY_RELEASE requires dynamic linking without gpu. Use BUILD or SYSTEM instead."
            );
            let tag = setting("CATBOOSTMODEL_RELEASE").unwrap_or_else(|| "latest".into());
            let dir = out.join("binary-release");
            let result = Command::new("python")
                .arg("download_model.py")
                .arg(&target)
                .arg(&dir)
                .arg(tag)
                .stderr(std::process::Stdio::inherit())
                .output()
                .expect("Cannot run download_model.py");
            assert!(
                result.status.success(),
                "CatBoost release installation failed"
            );
            let release = std::str::from_utf8(&result.stdout).unwrap().trim();
            println!("cargo:warning=Using CatBoost release {}", release);
            Some(dir.join(release))
        }
        Source::Build => {
            let mut cmd = Command::new("python");
            let root = out.join(if stat {
                "native-static"
            } else {
                "native-dynamic"
            });
            std::fs::create_dir_all(&root).unwrap();
            cmd.arg("../../../build/build_native.py")
                .arg("--build-root-dir")
                .arg(&root)
                .arg(if stat {
                    "--targets=catboostmodel_static"
                } else {
                    "--targets=catboostmodel"
                })
                .arg(if !msvc_static && env::var("DEBUG").unwrap() == "true" {
                    "--build-type=Debug"
                } else {
                    "--build-type=Release"
                });
            if cfg!(feature = "gpu") {
                cmd.arg("--have-cuda");
            }
            if host != target {
                let toolchain = setting("CATBOOSTMODEL_CMAKE_TOOLCHAIN");
                let profile = setting("CATBOOSTMODEL_CONAN_PROFILE");
                let custom = toolchain.is_some() && profile.is_some();
                let name = platform(&host, &os, &arch, &abi, &target, custom);
                if let Some(cpu) = name.strip_prefix("linux-") {
                    let root = Path::new("../../..");
                    let cmake = root.join(format!("build/toolchains/cross-build.host.linux.target.{}-linux-gnu.clang.toolchain",cpu));
                    let conan = root.join(format!("cmake/conan-profiles/linux.{}.profile", cpu));
                    assert!((toolchain.is_some() || cmake.is_file()) && (profile.is_some() || conan.is_file()),
                        "Missing CatBoost cross tools for {}. Supply CATBOOSTMODEL_CMAKE_TOOLCHAIN and CATBOOSTMODEL_CONAN_PROFILE or use SYSTEM.",target);
                }
                cmd.arg(format!("--target-platform={}", name));
                if let Some(path) = toolchain {
                    cmd.arg("--cmake-target-toolchain").arg(path);
                }
                if let Some(path) = profile {
                    cmd.arg("--conan-host-profile").arg(path);
                }
                if os == "android" {
                    let ndk = setting("ANDROID_NDK_ROOT")
                        .or_else(|| setting("ANDROID_NDK_HOME"))
                        .expect("Android builds require ANDROID_NDK_ROOT or ANDROID_NDK_HOME");
                    let android_abi = match arch.as_str() {
                        "aarch64" => "arm64-v8a",
                        "arm" => "armeabi-v7a",
                        other => other,
                    };
                    cmd.arg("--android-ndk-root-dir")
                        .arg(ndk)
                        .arg(format!("-DANDROID_ABI={}", android_abi));
                }
            }
            run(&mut cmd);
            let dir = root.join("catboost/libs/model_interface");
            Some(if stat { dir.join("static") } else { dir })
        }
    };
    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        // bindgen 0.59 generates null dereferences in layout tests for this unused libc type.
        .blocklist_type("max_align_t")
        .clang_arg(format!("-I{}", headers.display()))
        .size_t_is_usize(true)
        .rustfmt_bindings(true);
    if stat {
        builder = builder.clang_arg("-DCATBOOST_API_STATIC_LIB");
    }
    builder
        .generate()
        .expect("Unable to generate bindings")
        .write_to_file(out.join("bindings.rs"))
        .unwrap();
    if let Some(dir) = directory {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    if stat {
        println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=catboostmodel_static.global");
        println!("cargo:rustc-link-lib=static:-bundle=catboostmodel_static");
        if os == "linux" {
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=dl");
        }
    } else {
        println!("cargo:rustc-link-lib=dylib=catboostmodel");
    }
}
