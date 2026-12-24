"""The scripts that write into git what a run made and what the author
decided, each on a run in a folder of its own."""

import datetime
import io
import json
import sys
import tarfile
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path as File

import pytest

ROOT = File(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
import run
from fonts import EBGI, SPECTRAL
from test_generate import SPEC, fake_adapter, quiet

pytestmark = pytest.mark.skipif(not (File(EBGI).exists() and File(SPECTRAL.format(weight="SemiBold")).exists()),
                                reason="no fonts: run bin/fonts")


def script(name: str):
    """A script in bin/, which has no .py to import it by."""
    loader = SourceFileLoader(f"bin_{name}", str(ROOT / "bin" / name))
    module = module_from_spec(spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


@pytest.fixture
def made(tmp_path):
    (tmp_path / "runs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "t" / "spec.toml").write_text(SPEC)
    spec = run.load("t", tmp_path)
    spec["letters"], spec["attempts"] = "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=tmp_path, log=quiet,
                schemas={("fake", "ebgi-2026-10-30"): {"owner/app": b"{}"}})
    return spec, tmp_path


def test_a_run_packs_to_the_same_bytes_and_packed_again_keeps_its_copies(made):
    spec, root = made
    archive = script("archive")
    day = datetime.date(2026, 12, 24)
    entry, new = archive.pack(spec, root, day)
    assert new and entry["name"] == "t-2026-12-24.tar" and entry["copies"] == []
    data = (root / "out/archives" / entry["name"]).read_bytes()
    assert archive.sha(data) == entry["sha256"] and len(data) == entry["bytes"]
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        names = t.getnames()
        manifest = json.load(t.extractfile("t/manifest.json"))
    assert len(names) == entry["files"] == len(manifest) + 1
    assert {"t/records.jsonl", "t/spec.toml", "t/images/whole-ebgi-F-01.png"} <= set(names)
    assert sum(n.endswith(".json") and "inputs/sha256" in n for n in names) == 1      # the schema it names

    log = root / "runs/t/archives.json"
    entries = json.loads(log.read_text())
    entries[0]["copies"] = ["a shelf elsewhere"]                    # the author's, written in by hand
    log.write_text(json.dumps(entries, indent=1) + "\n")
    (root / "out/archives" / entry["name"]).unlink()
    again, new = archive.pack(spec, root, datetime.date(2026, 12, 25))
    assert not new and again["copies"] == ["a shelf elsewhere"]
    assert json.loads(log.read_text()) == entries
    assert (root / "out/archives" / entry["name"]).read_bytes() == data

    with open(root / "runs/t/records.jsonl", "a") as f:             # the run went on: another archive, beside
        f.write(json.dumps({"event": "abandoned", "request": "nobody", "at": "2026-12-24T00:00:00+00:00"}) + "\n")
    later, new = archive.pack(spec, root, day)
    assert new and later["name"] == "t-2026-12-24-2.tar"
    assert [e["copies"] for e in json.loads(log.read_text())] == [["a shelf elsewhere"], []]


def test_a_picture_or_an_input_that_is_not_the_recorded_one_is_not_packed(made):
    spec, root = made
    archive = script("archive")
    kept = sorted((root / "out/runs/t/inputs/sha256").glob("*.png"))[0]
    was = kept.read_bytes()
    kept.write_bytes(was + b"x")
    with pytest.raises(SystemExit, match="not the one sent"):
        archive.pack(spec, root)
    kept.write_bytes(was)
    (root / "out/runs/t/images/whole-ebgi-F-01.png").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not the one the record says was made"):
        archive.pack(spec, root)
    assert not (root / "runs/t/archives.json").exists()
