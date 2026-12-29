#[derive(Debug, PartialEq)]
pub enum Source {
    Build,
    Release,
    System,
}

pub fn source(value: Option<&str>) -> Source {
    match value.unwrap_or("BUILD") {
        "BUILD" => Source::Build,
        "SYSTEM" => Source::System,
        "BINARY_RELEASE" => Source::Release,
        _ => panic!("CARGO_CATBOOSTMODEL_LIB_SOURCE must be BUILD, SYSTEM or BINARY_RELEASE"),
    }
}

fn flag(value: &str) -> bool {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "on" => true,
        "0" | "false" | "no" | "n" | "off" => false,
        _ => panic!(
            "Expected boolean CATBOOSTMODEL_STATIC or CATBOOSTMODEL_DYNAMIC, got {:?}",
            value
        ),
    }
}

pub fn link_static(stat: Option<&str>, dynamic: Option<&str>, feature: bool) -> bool {
    match (stat.map(flag), dynamic.map(flag)) {
        (Some(s), Some(d)) if s == d => {
            panic!("CATBOOSTMODEL_STATIC and CATBOOSTMODEL_DYNAMIC must be opposites")
        }
        (Some(s), _) => s,
        (_, Some(d)) => !d,
        _ => feature,
    }
}

/// Native builds skip this translation completely. For cross builds use the
/// target names understood by build_native.py and its Conan profiles.
pub fn platform(host: &str, os: &str, arch: &str, abi: &str, target: &str, custom: bool) -> String {
    let linux = host.contains("-linux-");
    let mac = host.ends_with("-apple-darwin");
    let mapped = match (os, arch) {
        ("macos", "aarch64") => "arm64",
        ("android", "aarch64") => "arm64",
        ("android", "arm") if target.starts_with("armv7-") => "armv7",
        ("linux", "powerpc64") if target.starts_with("powerpc64le-") => "ppc64le",
        _ => arch,
    };
    let system = if os == "macos" { "darwin" } else { os };
    let supported = match os {
        "linux" => {
            linux
                && !host.starts_with(&format!("{}-", mapped))
                && (custom || (abi == "gnu" && target.ends_with("-linux-gnu")))
        }
        "android" => linux && matches!(mapped, "arm64" | "armv7" | "x86" | "x86_64"),
        "macos" => mac && matches!(mapped, "arm64" | "x86_64"),
        _ => false,
    };
    assert!(supported, "No configured CatBoost toolchain for {} -> {}. Use CARGO_CATBOOSTMODEL_LIB_SOURCE=SYSTEM with target libraries.",host,target);
    format!("{}-{}", system, mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precedence() {
        for feature in [false, true] {
            assert_eq!(link_static(None, None, feature), feature);
            for (s, d, expected) in [("ON", "off", true), ("0", "1", false), ("yes", "No", true)] {
                assert_eq!(link_static(Some(s), None, feature), expected);
                assert_eq!(link_static(None, Some(d), feature), expected);
                assert_eq!(link_static(Some(s), Some(d), feature), expected);
            }
        }
    }
    #[test]
    fn invalid_settings() {
        for pair in [("1", "1"), ("false", "0"), ("invalid", "1")] {
            assert!(
                std::panic::catch_unwind(|| link_static(Some(pair.0), Some(pair.1), false))
                    .is_err()
            );
        }
        assert!(std::panic::catch_unwind(|| source(Some("bad"))).is_err());
    }
    #[test]
    fn sources() {
        assert_eq!(source(None), Source::Build);
        assert_eq!(source(Some("BUILD")), Source::Build);
        assert_eq!(source(Some("BINARY_RELEASE")), Source::Release);
        assert_eq!(source(Some("SYSTEM")), Source::System);
    }
    #[test]
    fn cross_platforms() {
        let linux = "x86_64-unknown-linux-gnu";
        assert_eq!(
            platform(
                linux,
                "linux",
                "aarch64",
                "gnu",
                "aarch64-unknown-linux-gnu",
                false
            ),
            "linux-aarch64"
        );
        assert_eq!(
            platform(
                "x86_64-apple-darwin",
                "macos",
                "aarch64",
                "",
                "aarch64-apple-darwin",
                false
            ),
            "darwin-arm64"
        );
        assert_eq!(
            platform(
                "aarch64-apple-darwin",
                "macos",
                "x86_64",
                "",
                "x86_64-apple-darwin",
                false
            ),
            "darwin-x86_64"
        );
        for (arch, target, expected) in [
            ("arm", "armv7-linux-androideabi", "armv7"),
            ("aarch64", "aarch64-linux-android", "arm64"),
            ("x86", "i686-linux-android", "x86"),
            ("x86_64", "x86_64-linux-android", "x86_64"),
        ] {
            assert_eq!(
                platform(linux, "android", arch, "", target, false),
                format!("android-{}", expected)
            );
        }
        assert_eq!(
            platform(
                linux,
                "linux",
                "riscv64",
                "gnu",
                "riscv64gc-unknown-linux-gnu",
                true
            ),
            "linux-riscv64"
        );
    }
    #[test]
    #[should_panic(expected = "SYSTEM")]
    fn no_silent_host_fallback() {
        platform(
            "x86_64-unknown-linux-gnu",
            "linux",
            "aarch64",
            "musl",
            "aarch64-unknown-linux-musl",
            false,
        );
    }
}
