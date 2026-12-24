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

import re

import pytest
from PIL import Image, ImageDraw

ROOT = File(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
import run
from canvas import png
from finish import BUDGET, FINISH, LADDER
from fonts import EBGI, SPECTRAL
from model import Result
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


def busy_then_plain(model, **params):
    """The first picture a ground of small squares, far over the budget
    whatever the refit; every one after it EB Garamond Initials' F."""
    plain, n = fake_adapter(model, **params), []

    def draw(req):
        n.append(req)
        if len(n) > 1:
            return plain(req)
        pic = Image.new("L", (1024, 1024), 255)
        d = ImageDraw.Draw(pic)
        for x in range(24, 1000, 24):
            for y in range(24, 1000, 24):
                d.rectangle((x, y, x + 13, y + 13), 0)
        return Result(png(pic), request_id="req_busy", seconds=0.0)
    return draw


def export(folder: File, kind: str, docs: dict) -> File:
    """A page's database as exported: KIND/ID.json."""
    (folder / kind).mkdir(parents=True, exist_ok=True)
    for f in (folder / kind).glob("*.json"):
        f.unlink()
    for i, d in docs.items():
        (folder / kind / f"{i}.json").write_text(json.dumps(d))
    return folder


@pytest.fixture
def judged(tmp_path):
    """A run of two whole Fs, the first over the budget and the second
    within it, finished."""
    (tmp_path / "runs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "t" / "spec.toml").write_text(SPEC)
    spec = run.load("t", tmp_path)
    spec["letters"], spec["routes"] = "F", ["whole"]
    run.execute(spec, {"fake": busy_then_plain}, go=True, root=tmp_path, log=quiet)
    rows = {r["id"]: r for r in run.finish(spec, tmp_path)}
    over, within = "whole-ebgi-F-01", "whole-ebgi-F-02"
    assert rows[over]["path_bytes"] > BUDGET >= rows[within]["path_bytes"]
    return spec, tmp_path, rows, over, within


AT = "2026-12-24T00:00:00.000Z"


def test_the_curation_page_holds_every_initial_and_its_decisions_come_back_the_same(judged):
    spec, root, rows, over, within = judged
    page, n = script("curate").page(spec, root)
    assert n == 2 and not re.findall(r"__[A-Z_]+__", page)
    assert all(f'"id": "{i}"' in page for i in rows) and "const Bench" in page and "Whole initials" in page

    verdicts = script("verdicts")
    src = export(root / "export", "verdicts", {over: {"verdict": "keep", "at": AT}, within: {"verdict": "keep", "at": AT}})
    export(src, "sets", {"whole": {"judgment": "partly", "note": "one is all squares", "at": AT}})
    out, lines = verdicts.write(spec, src, root)
    assert [x["kind"] for x in lines] == ["initial", "initial", "set"] and lines[0]["id"] == over
    first = out.read_bytes()
    verdicts.write(spec, src, root)
    assert out.read_bytes() == first                                    # the same decisions, the same file
    assert run.verdicts(spec, root) == {over: "keep", within: "keep"}

    refused = [
        ({over: {"verdict": "keep", "at": AT}}, None, "have no verdict"),
        ({over: {"verdict": "keep", "at": AT}, within: {"verdict": "keep", "at": AT},
          "whole-ebgi-F-09": {"verdict": "keep", "at": AT}}, None, "has not saved"),
        ({over: {"verdict": "maybe", "at": AT}, within: {"verdict": "keep", "at": AT}}, None, "neither keep nor reject"),
        (None, {"ornament": {"judgment": "yes", "at": AT}}, "routes the run does not have"),
        (None, {"whole": {"judgment": "fine", "at": AT}}, "neither yes, partly nor no"),
    ]
    good = {over: {"verdict": "keep", "at": AT}, within: {"verdict": "keep", "at": AT}}
    for vs, sets, why in refused:
        export(src, "verdicts", vs or good)
        export(src, "sets", sets or {})
        with pytest.raises(SystemExit, match=why):
            verdicts.write(spec, src, root)
    assert out.read_bytes() == first                                    # a refusal writes nothing


def test_the_sweeps_cut_at_a_tolerance_is_finishings_and_the_choices_come_back(judged):
    spec, root, rows, over, within = judged
    out = root / "out/runs/t"
    src = export(root / "export", "verdicts", {over: {"verdict": "keep", "at": AT}, within: {"verdict": "keep", "at": AT}})
    script("verdicts").write(spec, export(src, "sets", {}), root)

    sweep = script("sweep")
    assert sweep.tolerances("3.0,8,2.5") == [2, 2.5, 3, 8]                 # the ladder's whole numbers, and the fixed one
    swept = sweep.sweep_run(spec, sweep.tolerances(",".join(map(str, LADDER))), root, log=quiet)
    assert len(swept) == 2 * len(LADDER) and {r["verdict"] for r in swept} == {"keep"}
    for i, m in rows.items():
        fixed, fit = FINISH["tolerance"], m["fit_tolerance"]
        assert (out / f"sweep/t{fixed}/{i}.svg").read_bytes() == (out / f"finished/{i}.svg").read_bytes()
        assert (out / f"sweep/t{fit}/{i}.svg").read_bytes() == (out / f"finished/fitted/{i}.svg").read_bytes()

    compare = script("compare")
    page, items = compare.page(spec, root)
    fit = rows[over]["fit_tolerance"]
    assert [x["id"] for x in items] == [over]                              # only what was kept and is over budget
    assert [v["t"] for v in items[0]["versions"]] == [t for t in LADDER if t <= fit]
    assert not re.findall(r"__[A-Z_]+__", page) and f"All at tolerance {FINISH['tolerance']}<" in page
    stale = json.loads((out / "sweep/measures.json").read_text())
    (out / "sweep/measures.json").write_text(json.dumps([r | {"path_bytes": r["path_bytes"] + 1} for r in stale]))
    with pytest.raises(SystemExit, match="not of this finishing"):
        compare.page(spec, root)

    choices = script("choices")
    export(src, "choices", {over: {"verdict": "keep", "tolerance": fit, "at": AT}})
    path, chosen, _, site = choices.write(spec, src, root)
    assert [(x["id"], x["tolerance"]) for x in chosen] == [(over, fit)]
    assert site == {over: fit, within: FINISH["tolerance"]}                # the site's set: each kept one at its tolerance
    first = path.read_bytes()
    for docs, why in (({}, "have no choice"),
                      ({over: {"verdict": "keep", "tolerance": fit, "at": AT},
                        within: {"verdict": "keep", "tolerance": 2, "at": AT}}, "not kept or not over budget"),
                      ({over: {"verdict": "keep", "tolerance": 7, "at": AT}}, "not a tolerance the page showed"),
                      ({over: {"verdict": "reject", "tolerance": fit, "at": AT}}, "yet names a tolerance"),
                      ({over: {"verdict": "perhaps", "tolerance": None, "at": AT}}, "neither kept nor dropped")):
        export(src, "choices", docs)
        with pytest.raises(SystemExit, match=why):
            choices.write(spec, src, root)
    assert path.read_bytes() == first
    export(src, "choices", {over: {"verdict": "reject", "tolerance": None, "at": AT}})
    assert choices.write(spec, src, root)[3] == {within: FINISH["tolerance"]}
