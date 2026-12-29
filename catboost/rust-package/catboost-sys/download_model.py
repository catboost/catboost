"""Resolve a CatBoost release and install verified assets for Cargo's TARGET."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.request import Request, urlopen

REPOSITORY = "catboost/catboost"


def release(tag):
    if tag != "latest" and not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)+", tag):
        raise ValueError("CATBOOSTMODEL_RELEASE must be latest or a stable tag such as v1.2.10")
    endpoint = "latest" if tag == "latest" else "tags/" + tag
    request = Request(f"https://api.github.com/repos/{REPOSITORY}/releases/{endpoint}",
                      headers={"Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:
        data = json.load(response)
    if (data["draft"] or data["prerelease"] or
            not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)+", data["tag_name"]) or
            tag not in ("latest", data["tag_name"])):
        raise ValueError("Unexpected CatBoost release metadata")
    return data


def assets(target, data):
    tag = data["tag_name"]
    version = tag[1:]
    if target in ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"):
        cpu = target.split("-")[0]
        files = {f"libcatboostmodel-linux-{cpu}-{version}.so": "libcatboostmodel.so"}
    elif target in ("x86_64-apple-darwin", "aarch64-apple-darwin"):
        files = {f"libcatboostmodel-darwin-universal2-{version}.dylib": "libcatboostmodel.dylib"}
    elif target == "x86_64-pc-windows-msvc":
        files = {f"catboostmodel-windows-x86_64-{version}.{ext}": f"catboostmodel.{ext}"
                 for ext in ("lib", "dll")}
    else:
        raise ValueError(f"No BINARY_RELEASE mapping for {target}. Use BUILD or SYSTEM.")
    result = []
    for name, filename in files.items():
        matches = [a for a in data["assets"] if a["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {name} in {tag}")
        asset = matches[0]
        url = asset["browser_download_url"]
        if url != f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}":
            raise ValueError(f"Unexpected download URL for {name}")
        digest = asset.get("digest") or ""
        if not re.fullmatch("sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"Missing or invalid SHA-256 digest for {name}")
        result.append((filename, url, digest.split(":")[1]))
    return result


def copy_and_hash(stream, output=None):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        if output is not None:
            output.write(block)
    return digest.hexdigest()


def install(dest, url, expected):
    if dest.is_file():
        with dest.open("rb") as cached:
            if copy_and_hash(cached) == expected:
                return
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / dest.name
        with urlopen(url, timeout=90) as response, tmp.open("wb") as stream:
            if copy_and_hash(response, stream) != expected:
                raise ValueError(f"SHA-256 mismatch for {dest.name}")
        os.replace(tmp, dest)


def main(target, root, tag):
    data = release(tag)
    files = assets(target, data)
    dest = Path(root) / data["tag_name"]
    dest.mkdir(parents=True, exist_ok=True)
    for filename, url, expected in files:
        install(dest / filename, url, expected)
    print(data["tag_name"])


if __name__ == "__main__":
    main(*sys.argv[1:])
