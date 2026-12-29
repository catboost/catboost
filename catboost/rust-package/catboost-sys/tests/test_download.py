import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import download_model as model


def metadata(tag="v9.8.7"):
    assets = []
    for template in ("libcatboostmodel-linux-aarch64-{}.so", "libcatboostmodel-linux-x86_64-{}.so",
                     "libcatboostmodel-darwin-universal2-{}.dylib",
                     "catboostmodel-windows-x86_64-{}.lib", "catboostmodel-windows-x86_64-{}.dll"):
        name = template.format(tag[1:])
        assets.append(dict(name=name, digest="sha256:" + hashlib.sha256(name.encode()).hexdigest(),
                           browser_download_url=f"https://github.com/catboost/catboost/releases/download/{tag}/{name}"))
    return dict(tag_name=tag, draft=False, prerelease=False, assets=assets)


class DownloadTests(unittest.TestCase):
    def test_endpoints(self):
        for tag, endpoint in (("latest", "latest"), ("v9.8.7", "tags/v9.8.7")):
            with patch.object(model, "urlopen", return_value=io.BytesIO(json.dumps(metadata()).encode())) as get:
                self.assertEqual(model.release(tag), metadata())
                self.assertTrue(get.call_args.args[0].full_url.endswith("/releases/" + endpoint))

    def test_invalid_release(self):
        for tag, key in (("v2.0", "draft"), ("latest", "draft"), ("latest", "prerelease"),
                         ("../foo", "draft"), ("v1.0", None)):
            data = metadata()
            if key:
                data[key] = True
            with patch.object(model, "urlopen", return_value=io.BytesIO(json.dumps(data).encode())):
                with self.assertRaises(ValueError):
                    model.release(tag)

    def test_platforms(self):
        for target, suffix in (("x86_64-unknown-linux-gnu", "linux-x86_64"),
                               ("aarch64-unknown-linux-gnu", "linux-aarch64"),
                               ("aarch64-apple-darwin", "darwin-universal2"),
                               ("x86_64-apple-darwin", "darwin-universal2"),
                               ("x86_64-pc-windows-msvc", "windows-x86_64")):
            selected = model.assets(target, metadata("v10.2"))
            self.assertEqual(len(selected), 2 if "windows" in target else 1)
            for filename, url, digest in selected:
                self.assertIn(suffix + "-10.2.", url)
                self.assertEqual(len(digest), 64)
        with self.assertRaises(ValueError):
            model.assets("aarch64-unknown-linux-musl", metadata())

    def test_reject_bad_metadata(self):
        for key, value in (("name", "missing"), ("digest", None), ("digest", "sha256:invalid"),
                           ("browser_download_url", "https://example.com/file"), ("duplicate", True)):
            data = metadata()
            if key == "duplicate":
                data["assets"].append(data["assets"][0])
            else:
                data["assets"][0][key] = value
            with self.assertRaises(ValueError):
                model.assets("aarch64-unknown-linux-gnu", data)

    def test_verified_cache_and_atomic_replacement(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "lib.so"
            checksum = hashlib.sha256(b"good").hexdigest()
            with patch.object(model, "urlopen", side_effect=[io.BytesIO(b"good"), io.BytesIO(b"bad")]) as get:
                model.install(dest, "mock", checksum)
                model.install(dest, "mock", checksum)
                self.assertEqual(get.call_count, 1)
                self.assertEqual(dest.read_bytes(), b"good")
                dest.write_bytes(b"stale")
                with self.assertRaises(ValueError):
                    model.install(dest, "mock", checksum)
                self.assertEqual(dest.read_bytes(), b"stale")
                self.assertEqual(list(Path(tmp).iterdir()), [dest])
