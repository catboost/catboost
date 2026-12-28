extern crate bindgen;

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;


#[derive(Debug, PartialEq)]
enum CrtType {
    Static,
    Dynamic,
}


// will return None for non msvc builds
fn get_crt_type() -> Option<CrtType> {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if target_os == "windows" && target_env == "msvc" {
        let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        Some(
            if features.split(',').any(|f| f == "crt-static") {
                CrtType::Static
            } else {
                CrtType::Dynamic
            }
        )
    } else {
        None
    }
}


#[derive(Debug, PartialEq)]
enum LinkingType {
    Static,
    Dynamic,
}

fn parse_env_var_as_flag(name: &str) -> Option<bool> {
    match env::var(name).ok()?.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "no" | "n" | "off" => Some(false),
        value => panic!("Invalid value for boolean flag environment variable '{name}': {:?}", value),
    }
}

fn get_linking_type() -> LinkingType {
    let mut linking_type : Option<LinkingType> = None;
    match (parse_env_var_as_flag("CATBOOSTMODEL_STATIC"), parse_env_var_as_flag("CATBOOSTMODEL_DYNAMIC")) {
        (Some(true), Some(false) | None) => linking_type = Some(LinkingType::Static),
        (Some(false) | None, Some(true)) => linking_type = Some(LinkingType::Dynamic),
        (Some(false), None) => linking_type = Some(LinkingType::Dynamic),
        (None, Some(false)) => linking_type = Some(LinkingType::Static),
        (None, None) => (),
        _ =>
            panic!(
                "Invalid combination of environment variables 'CATBOOSTMODEL_STATIC'={:?} and 'CATBOOSTMODEL_DYNAMIC'={:?}",
                env::var("CATBOOSTMODEL_STATIC").unwrap(),
                env::var("CATBOOSTMODEL_DYNAMIC").unwrap()
            ),
    }

    if cfg!(feature = "static-link") {
        match linking_type {
            Some(LinkingType::Dynamic) => panic!("Linking type 'dynamic' set through env variables conflicts with feature 'static-link'"),
            _ => linking_type = Some(LinkingType::Static),
        }
    } else {
        // default linking type is dynamic
        match linking_type {
            None => linking_type = Some(LinkingType::Dynamic),
            _ => (),
        }
    }
    linking_type.unwrap()
}


fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let debug = env::var("DEBUG").unwrap();

    println!("cargo:rerun-if-env-changed=CATBOOSTMODEL_STATIC");
    println!("cargo:rerun-if-env-changed=CATBOOSTMODEL_DYNAMIC");
    let linking_type = get_linking_type();

    let crt_type = get_crt_type();

    let cb_model_interface_root = Path::new("../../libs/model_interface/")
        .canonicalize()
        .unwrap();

    let mut build_native_args = vec![
        "../../../build/build_native.py",
        "--build-root-dir",
        out_dir.to_str().unwrap(),
    ];

    match linking_type {
        LinkingType::Static => {
            match crt_type {
                Some(CrtType::Dynamic) =>
                    panic!(
                        "Linking with Dynamic CRT is not currently supported. See https://github.com/catboost/catboost/issues/3312"
                    ),
                _ => (),
            };

            build_native_args.push("--targets=catboostmodel_static");
        }
        LinkingType::Dynamic => build_native_args.push("--targets=catboostmodel"),
    }

    // With static linking CRT type used by Rust and by 'catboostmodel' build must be the same
    // Rust always uses Release CRT version, even for Debug builds
    // See https://github.com/rust-lang/libs-team/issues/211
    //    https://github.com/rust-lang/rust/issues/39016
    // and CMake's build type Debug is also incompatible with Release CRT even if the latter is forced using
    // CMAKE_MSVC_RUNTIME_LIBRARY
    if (debug == "true") && ((linking_type == LinkingType::Dynamic) || (crt_type == None)) {
        build_native_args.push("--build-type=Debug");
    } else {
        build_native_args.push("--build-type=Release");
    }

    #[cfg(feature = "gpu")]
    build_native_args.push("--have-cuda");

    let build_cmd_status = Command::new("python")
        .args(&build_native_args)
        .status()
        .unwrap_or_else(|e| {
            panic!("Failed to run build_native.py : {}", e);
        });

    if !build_cmd_status.success() {
        panic!("Building with build_native.py failed");
    }

    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", cb_model_interface_root.display()))
        .size_t_is_usize(true)
        .rustfmt_bindings(true);

    if linking_type == LinkingType::Static {
        builder = builder.clang_arg("-DCATBOOST_API_STATIC_LIB");
    }

    let bindings = builder
        .generate()
        .expect("Unable to generate bindings.");

    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("Couldn't write bindings.");

    match linking_type {
        LinkingType::Static => {
            println!("cargo:rustc-link-search={}", out_dir.join("catboost/libs/model_interface/static").display());
            println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=catboostmodel_static.global");
            println!("cargo:rustc-link-lib=static:-bundle=catboostmodel_static");

            let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
            if target_os == "linux" {
                println!("cargo:rustc-link-lib=dylib=pthread");
                println!("cargo:rustc-link-lib=dylib=dl");
            }
        }
        LinkingType::Dynamic => {
            println!("cargo:rustc-link-search={}", out_dir.join("catboost/libs/model_interface").display());
            println!("cargo:rustc-link-lib=dylib=catboostmodel");
        }
    }
}
