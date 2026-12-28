extern crate bindgen;

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let debug = env::var("DEBUG").unwrap();
    let cb_model_interface_root = Path::new("../../libs/model_interface/")
        .canonicalize()
        .unwrap();

    let mut build_native_args = vec![
        "../../../build/build_native.py",
        "--build-root-dir",
        out_dir.to_str().unwrap(),
    ];

    #[cfg(feature = "static-link")]
    build_native_args.push("--targets=catboostmodel_static");

    #[cfg(not(feature = "static-link"))]
    build_native_args.push("--targets=catboostmodel");

    if debug == "true" {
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

    #[cfg(feature = "static-link")]
    {
        builder = builder.clang_arg("-DCATBOOST_API_STATIC_LIB");
    }

    let bindings = builder
        .generate()
        .expect("Unable to generate bindings.");

    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("Couldn't write bindings.");

    #[cfg(feature = "static-link")]
    {
        println!("cargo:rustc-link-search={}", out_dir.join("catboost/libs/model_interface/static").display());
        println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=catboostmodel_static.global");
        println!("cargo:rustc-link-lib=static:-bundle=catboostmodel_static");

        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "linux" {
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
        }
    }

    #[cfg(not(feature = "static-link"))]
    {
        println!("cargo:rustc-link-search={}", out_dir.join("catboost/libs/model_interface").display());
        println!("cargo:rustc-link-lib=dylib=catboostmodel");
    }
}
