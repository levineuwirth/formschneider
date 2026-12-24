"""The generation side, with no model and no network: a fake adapter and a
fake OpenAI client stand in, so what is sent, what is recorded and what is
finished can be checked exactly."""

import base64
import json
import re
import sys
from pathlib import Path as File
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(File(__file__).resolve().parent.parent / "lib"))
import env
import run
from canvas import letter_canvas, png, put_back
from fonts import EBGI, SPECTRAL
from glyph import glyph
from letter import capital
from model import Lost, Request, Result
from model import error_fields as model_error_fields
from openai_images import OpenAIImages
from raster import bare_svg, rasterize

pytestmark = pytest.mark.skipif(not (File(EBGI).exists() and File(SPECTRAL.format(weight="SemiBold")).exists()),
                                reason="no fonts: run bin/fonts")

SPEC = """\
letters = "FW"
attempts = 2
routes = ["whole", "ornament"]
max_requests = 10
[letter]
weight = "SemiBold"
cap = 0.82
grow = 10
[refs]
letters = "D"
[[model]]
provider = "fake"
model = "ebgi-2026-10-30"
name = "ebgi"
sizes = [[256, 256], [384, 256]]
params = { quality = "low" }
est_usd = 0.01
terms = "Test terms."
[prompt]
whole = "the letter {letter}"
ornament = "around the letter {letter}"
"""


def test_env_reads_values_and_never_comments():
    got = env.parse('A=1\n# B=2\nC=    # a note\nD="x y"\nexport E=3  # note\nF=a#b\n')
    assert got == {"A": "1", "D": "x y", "E": "3", "F": "a#b"}


def test_the_letter_and_its_halo_are_kept_and_put_back():
    path, box = capital(SPECTRAL.format(weight="SemiBold"), "F")
    canvas, editable, lay = letter_canvas(path, box, (256, 256), grow=10)
    letter = np.asarray(canvas) < 128
    assert not editable[letter].any() and editable.mean() > 0.5
    halo = ~editable & ~letter
    assert halo.any()
    back = np.asarray(put_back(Image.new("L", (512, 512), 0), canvas, editable, lay))
    up = np.asarray(Image.fromarray(editable).resize((512, 512), Image.Resampling.NEAREST))
    assert (back[up] == 0).all()                          # the model's picture where it may draw
    kept = np.asarray(canvas.resize((512, 512), Image.Resampling.LANCZOS))[~up]
    assert (back[~up] == kept).all()                      # the canvas everywhere else


class FakeImages:
    def __init__(self):
        self.calls = []

    @property
    def with_raw_response(self):
        return self

    def _reply(self):
        data = base64.b64encode(png(Image.new("L", (8, 8), 255))).decode()
        return SimpleNamespace(headers={"x-request-id": "req_fake"},
                               parse=lambda: SimpleNamespace(
                                   data=[SimpleNamespace(b64_json=data, revised_prompt=None)],
                                   usage=None, created=1))

    def generate(self, **kw):
        self.calls.append(("generate", kw))
        return self._reply()

    def edit(self, **kw):
        self.calls.append(("edit", kw))
        return self._reply()


def test_openai_generates_without_inputs_and_edits_with_them():
    client = SimpleNamespace(images=FakeImages())
    ai = OpenAIImages("gpt-image-test", client=client, quality="high")
    res = ai(Request("p", (1536, 1024)))
    kind, kw = client.images.calls[-1]
    assert kind == "generate" and kw["size"] == "1536x1024" and kw["quality"] == "high"
    assert res.request_id == "req_fake"

    editable = np.zeros((4, 6), bool)
    editable[:, 3:] = True
    ref = ("D", Image.new("L", (6, 4), 255))
    ai(Request("p", (6, 4), Image.new("L", (6, 4), 255), editable, [ref]))
    kind, kw = client.images.calls[-1]
    assert kind == "edit"
    assert [name for name, _, _ in kw["image"]] == ["canvas.png", "ref-D.png"]
    alpha = np.asarray(Image.open(__import__("io").BytesIO(kw["mask"][1])))[..., 3]
    assert (alpha[editable] == 0).all() and (alpha[~editable] == 255).all()


def test_an_openai_answer_that_cannot_be_read_is_lost_with_its_request_id():
    class Garbled(FakeImages):
        def _reply(self):
            def parse():
                raise ValueError("not JSON")
            return SimpleNamespace(headers={"x-request-id": "req_fake"}, parse=parse)
    with pytest.raises(Lost) as e:
        OpenAIImages("gpt-image-test", client=SimpleNamespace(images=Garbled()))(Request("p", (1024, 1024)))
    # answered, so done and likely billed: no status, and the id to look it up by
    assert model_error_fields(e.value) == {"class": "Lost", "request_id": "req_fake"}


def fake_adapter(model, **params):
    """Draws EB Garamond Initials' F, whatever it is asked."""
    path, box = glyph(EBGI, "F")

    def draw(req: Request) -> Result:
        pic = rasterize(bare_svg(path, box), req.size[1]).resize(req.size)
        return Result(png(pic), request_id="req_fake", seconds=0.0, usage={"tokens": 1})
    return draw


def test_the_openai_client_never_retries_on_its_own(monkeypatch):
    made = {}

    class FakeOpenAI:
        def __init__(self, **kw):
            made.update(kw)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    OpenAIImages("m")
    assert made == {"max_retries": 0}


def test_an_error_is_recorded_without_its_message():
    class APIStatusError(Exception):
        status_code = 403
        request_id = "req_abc123"
        body = {"error": {"message": "Organization org-Secret42 must be verified",
                          "type": "invalid_request_error", "code": "org-Secret42"}}
    fields = model_error_fields(APIStatusError("Organization org-Secret42 must be verified"))
    assert fields == {"class": "APIStatusError", "status": 403, "request_id": "req_abc123",
                      "type": "invalid_request_error"}


@pytest.fixture
def spec(tmp_path):
    (tmp_path / "runs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "t" / "spec.toml").write_text(SPEC)
    return run.load("t", tmp_path), tmp_path


quiet = lambda *a: None


def saved(spec, root):
    return [r for r in run.requests(spec, root).values() if r["state"] == "saved"]


def test_a_run_plans_breadth_first_records_resumes_and_finishes(spec):
    spec, root = spec
    jobs = run.plan(spec)
    assert len(jobs) == 8
    assert [j.id for j in jobs[:2]] == ["whole-ebgi-F-01", "ornament-ebgi-F-01"]
    run.execute(spec, {"fake": fake_adapter}, go=False, root=root, log=quiet)
    assert run.events(spec, root) == []
    assert Image.open(root / "out/runs/t/inputs/W-canvas.png").size == (384, 256)

    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    assert [e["event"] for e in run.events(spec, root)[:3]] == ["sent", "returned", "saved"]
    recs = saved(spec, root)
    assert len(recs) == 8
    orn = next(r for r in recs if r["route"] == "ornament")
    assert orn["model"] == "ebgi-2026-10-30" and orn["terms"] == "Test terms."
    assert {"canvas", "editable", "refs", "block", "box"} <= set(orn["inputs"])
    assert run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet) == []

    rows = run.finish(spec, root)
    assert len(rows) == 8 and all(r["path_bytes"] > 0 for r in rows)
    svg = (root / "out/runs/t/finished" / f"{orn['id']}.svg").read_text()
    assert "Spectral SemiBold" in svg and "Test terms." in svg
    # the kept letter's own outline, and the cuts grown from it, so a Draft shows the letter alone
    cuts = re.findall(r'<path class="initial-cut[^"]*"[^>]*>', svg)
    outline = [c for c in cuts if "initial-outline" in c]
    assert len(outline) == 1 and 'vector-effect="non-scaling-stroke"' in outline[0]
    grown = [c for c in cuts if c not in outline]
    assert grown and all("initial-growth" in c and 'vector-effect="non-scaling-stroke"' in c for c in grown)
    whole = next(r for r in recs if r["route"] == "whole")
    plain = (root / "out/runs/t/finished" / f"{whole['id']}.svg").read_text()
    assert "initial-outline" not in plain and "initial-growth" not in plain and 'class="initial-cut"' in plain


def test_the_kept_letter_must_be_the_one_sent(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["ornament"], "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    (rec,) = saved(spec, root)
    out = root / "out/runs/t"
    assert run.letter_outline(out, rec, (1000, 1000))
    cap = rec["inputs"]["cap"]
    for changed in (0.6, cap + 0.003):  # a small change in the letter is still a different letter
        rec["inputs"]["cap"] = changed
        with pytest.raises(SystemExit):
            run.letter_outline(out, rec, (1000, 1000))
    # a halo wide enough to differ on the fixture's 256 px canvas (10 and 11 units draw the same)
    rec["inputs"]["cap"], rec["inputs"]["grow"] = cap, rec["inputs"]["grow"] + 5
    with pytest.raises(SystemExit):
        run.letter_outline(out, rec, (1000, 1000))


def test_finishing_uses_the_inputs_sent_not_the_spec_as_it_is_now(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["ornament"], "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    before = (run.finish(spec, root)[0], )
    spec["letter"]["grow"], spec["letter"]["weight"] = 30, "Bold"
    assert run.finish(spec, root)[0] == before[0]
    (rec,) = saved(spec, root)
    kept = root / "out/runs/t/inputs/sha256" / f"{rec['inputs']['editable']}.png"
    Image.new("1", Image.open(kept).size, 1).save(kept)
    with pytest.raises(SystemExit):
        run.finish(spec, root)


class HTTPError(Exception):
    status_code = 400


def raising(e):
    def adapter(model, **params):
        def call(req):
            raise e
        return call
    return adapter


def test_an_answered_error_is_recorded_stops_the_run_and_is_planned_again(spec):
    spec, root = spec
    with pytest.raises(HTTPError):
        run.execute(spec, {"fake": raising(HTTPError("org-Secret42 said no"))}, go=True,
                    root=root, log=quiet)
    (rec,) = run.requests(spec, root).values()
    assert rec["state"] == "failed" and rec["error"] == {"class": "HTTPError", "status": 400}
    assert "Secret42" not in (root / "runs/t/records.jsonl").read_text()
    spec["max_requests"] = 9
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    assert len(saved(spec, root)) == 8


def test_a_timeout_leaves_the_outcome_unknown_until_abandoned(spec):
    spec, root = spec
    spec["max_requests"] = 9
    with pytest.raises(TimeoutError):
        run.execute(spec, {"fake": raising(TimeoutError("read timed out"))}, go=True,
                    root=root, log=quiet)
    (rec,) = run.requests(spec, root).values()
    assert rec["state"] == "unknown" and rec["error"] == {"class": "TimeoutError"}
    with pytest.raises(SystemExit, match="outcome is unknown"):
        run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    assert [e["event"] for e in run.events(spec, root)] == ["sent", "unknown"]
    run.execute(spec, {"fake": fake_adapter}, go=True, abandon=True, root=root, log=quiet)
    states = [r["state"] for r in run.requests(spec, root).values()]
    assert states.count("abandoned") == 1 and states.count("saved") == 8


def test_a_negative_limit_is_refused_before_anything_is_done(spec):
    spec, root = spec
    with pytest.raises(SystemExit, match="--limit"):
        run.execute(spec, {"fake": fake_adapter}, go=True, limit=-1, root=root, log=quiet)
    assert run.events(spec, root) == [] and not (root / "out").exists()


def test_a_picture_that_cannot_be_read_is_still_accounted_for(spec):
    spec, root = spec
    spec["max_requests"] = 8

    def garbled(model, **params):
        return lambda req: Result(b"not a picture", request_id="req_x", seconds=0.0)
    with pytest.raises(Exception):
        run.execute(spec, {"fake": garbled}, go=True, root=root, log=quiet)
    assert [e["event"] for e in run.events(spec, root)] == ["sent", "returned", "failed"]
    (rec,) = run.requests(spec, root).values()
    assert rec["request_id"] == "req_x"
    # it counts against the ceiling, and its job is planned again
    with pytest.raises(SystemExit):
        run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)


def test_a_request_never_heard_of_again_stops_the_run_until_abandoned(spec):
    spec, root = spec

    def vanishing(model, **params):
        def gone(req):
            raise KeyboardInterrupt  # the process stops between sending and hearing back
        return gone
    with pytest.raises(KeyboardInterrupt):
        run.execute(spec, {"fake": vanishing}, go=True, limit=1, root=root, log=quiet)
    with pytest.raises(SystemExit, match="never heard of again"):
        run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    run.execute(spec, {"fake": fake_adapter}, go=True, abandon=True, root=root, log=quiet)
    states = [r["state"] for r in run.requests(spec, root).values()]
    assert states.count("abandoned") == 1 and states.count("saved") == 8


def test_a_returned_picture_on_disk_is_not_asked_for_again(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["whole"], "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    f = root / "runs/t/records.jsonl"
    f.write_text("".join(line + "\n" for line in f.read_text().splitlines()[:2]))  # lost "saved"
    assert run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet) == []
    assert [e["event"] for e in run.events(spec, root)] == ["sent", "returned", "saved"]


def test_a_run_will_not_pass_its_request_ceiling(spec):
    spec, root = spec
    spec["max_requests"] = 3
    with pytest.raises(SystemExit):
        run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    assert run.events(spec, root) == []


def test_a_picture_that_is_not_the_recorded_one_is_refused(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["whole"], "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    (rec,) = saved(spec, root)
    Image.new("L", (256, 256), 0).save(root / "out/runs/t" / rec["output"]["file"])
    with pytest.raises(SystemExit):
        run.finish(spec, root)


def test_a_wide_block_fills_its_canvas_when_the_spec_says_so(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["ornament"], "W", 1
    job = run.plan(spec)[0]
    req, lay = run.request(spec, job, [])
    assert lay.block[0] > 0 and req.editable[:, 0].all()   # unfilled: an editable margin
    spec["letter"]["fill"] = True
    req, lay = run.request(spec, job, [])
    assert lay.block == (0, 0, 384, 256) and lay.box == (1500, 1000)
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    (rec,) = saved(spec, root)
    assert rec["inputs"]["fill"] is True and rec["inputs"]["box"] == [1500, 1000]
    assert run.letter_outline(root / "out/runs/t", rec, (1000, 667))   # redrawn as sent


def test_a_margin_outside_the_block_is_not_drawn_in_when_filling():
    path, box = capital(SPECTRAL.format(weight="SemiBold"), "W")
    _, editable, lay = letter_canvas(path, box, (384, 256), grow=10, fill=True)
    x0, _, x1, _ = lay.block
    assert x0 > 0 and not editable[:, :x0].any() and not editable[:, x1:].any()
    assert editable[:, x0:x1].any()


def test_a_whole_initial_is_cropped_to_its_ink_when_the_run_says_so(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["whole"], "F", 1
    spec["finish"] = {"crop": "ink"}

    def framed(model, **params):
        def draw(req):
            pic = Image.new("L", req.size, 255)
            block = Image.new("L", (200, 200), 0)
            block.paste(255, (60, 60, 140, 140))   # a block with a white counter
            pic.paste(block, (28, 28))
            pic.putpixel((2, 2), 0)   # a speck in the margin holds nothing open
            return Result(png(pic), request_id="req_fake", seconds=0.0, usage=None)
        return draw
    run.execute(spec, {"fake": framed}, go=True, root=root, log=quiet)
    (rec,) = saved(spec, root)
    assert rec["crop"] == "ink"
    assert run.picture(root / "out/runs/t", rec).size == (200, 200)
    (row,) = run.finish(spec, root)
    assert row["box"] == [1000, 1000]
    assert "cropped to its ink" in (root / "out/runs/t/finished" / f"{rec['id']}.svg").read_text()


def test_a_request_records_its_code_seed_rates_and_cost(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["whole"], "F", 1
    spec["model"][0]["usd_per_mtok"] = {"text_input": 5, "image_input": 8, "image_output": 30}

    def priced(model, **params):
        draw = fake_adapter(model, **params)

        def call(req):
            res = draw(req)
            res.usage = {"input_tokens_details": {"text_tokens": 200, "image_tokens": 6000},
                         "output_tokens_details": {"text_tokens": 0, "image_tokens": 2000}}
            return res
        return call
    run.execute(spec, {"fake": priced}, go=True, root=root, log=quiet)
    (rec,) = saved(spec, root)
    assert rec["usd"] == pytest.approx(0.001 + 0.048 + 0.06)
    assert rec["seed"] is None and len(rec["code"]["commit"]) == 40
    assert isinstance(rec["code"]["dirty"], bool) and "packages" in rec["code"]
    assert run.usd({"output_tokens_details": {"text_tokens": 5}}, {"image_output": 30}) is None


def test_dirty_reads_the_code_and_the_runs_spec_and_never_its_record(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       cwd=tmp_path, check=True, capture_output=True)
    for f in ("lib/a.py", "bin/b", "runs/t/spec.toml", "runs/t/records.jsonl", "runs/u/spec.toml", "pyproject.toml"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "a")
    dirty = lambda name="t": run._code({"name": name}, tmp_path)["dirty"]
    assert len(run._code({"name": "t"}, tmp_path)["commit"]) == 40 and dirty() is False
    (tmp_path / "runs/t/records.jsonl").write_text("x\ny\n")      # every request changes it
    (tmp_path / "runs/u/spec.toml").write_text("y\n")              # another run's spec
    (tmp_path / "notes.txt").write_text("x\n")
    assert dirty() is False
    (tmp_path / "runs/new").mkdir()
    (tmp_path / "runs/new/spec.toml").write_text("x\n")            # a new run's spec, not yet in git
    assert dirty("new") is True and dirty() is False and dirty("u") is True
    (tmp_path / "lib/c.py").write_text("x\n")                      # new code, not yet in git
    assert dirty() is True
    (tmp_path / "lib/c.py").unlink()
    (tmp_path / "runs/t/spec.toml").write_text("y\n")
    assert dirty() is True


def test_finishing_says_what_it_cut_with(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["whole"], "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    run.finish(spec, root)
    told = json.loads((root / "out/runs/t/finished/tools.json").read_text())
    assert set(told) == {"python", "pillow", "numpy", "scipy", "fonttools", "potrace", "rsvg-convert"}
    assert told["potrace"].startswith("potrace ") and "rsvg-convert" in told["rsvg-convert"]
    assert all(isinstance(v, str) and v for v in told.values())


def test_the_credit_reads_as_words():
    r = {"model": "m", "provider": "p", "route": "whole", "letter": "F", "id": "x",
         "at": {"sent": "2026-11-11T00:00:00+00:00"}, "terms": "T."}
    c = run.credit({"name": "t"}, r)
    assert "Cut: width 2048, median 3, speck 20, tolerance 2." in c and "{" not in c
    # the tolerance it was cut at, read the same whether the caller holds 3 or 3.0
    assert run.credit({"name": "t"}, r, 3) == run.credit({"name": "t"}, r, 3.0)
    assert "tolerance 3." in run.credit({"name": "t"}, r, 3.0) and "tolerance 2.5." in run.credit({"name": "t"}, r, 2.5)


def test_finishing_names_the_picture_it_refuses(spec):
    spec, root = spec
    spec["routes"], spec["letters"], spec["attempts"] = ["whole"], "F", 1

    def blank(model, **params):
        return lambda req: Result(png(Image.new("L", req.size, 255)), request_id="req_blank", seconds=0.0)
    run.execute(spec, {"fake": blank}, go=True, root=root, log=quiet)
    with pytest.raises(SystemExit, match="whole-ebgi-F-01: the cut found no ink"):
        run.finish(spec, root)


def test_the_helpers_every_script_reads_a_run_by(spec):
    spec, root = spec
    spec["letters"], spec["attempts"] = "F", 1
    assert run.saved(spec, root) == [] and run.verdicts(spec, root) == {}
    with pytest.raises(SystemExit, match="no verdicts"):
        run.verdicts(spec, root, must=True)
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    made = run.saved(spec, root)
    assert [r["id"] for r in made] == ["whole-ebgi-F-01", "ornament-ebgi-F-01"]      # the record's order
    out = root / "out/runs/t"
    assert run.made(out, made[0]) == (out / made[0]["output"]["file"]).read_bytes()
    (root / "runs/t/verdicts.jsonl").write_text(
        '{"kind": "initial", "id": "whole-ebgi-F-01", "verdict": "keep"}\n'
        '{"kind": "set", "route": "whole", "judgment": "yes"}\n')
    assert run.verdicts(spec, root) == {"whole-ebgi-F-01": "keep"}
    gray, cut, letter = run.cuts(out, made[1])
    assert letter and cut.box == (1000, 1000) and gray.mode == "L"


def test_a_page_names_the_routes_as_the_run_has_them():
    from specimens import routes
    both = routes({"routes": ["ornament", "whole"], "letter": {"weight": "Bold"}})
    assert [r["key"] for r in both] == list(run.ROUTES)                       # the runner's order
    assert both[1]["note"] == "Spectral Bold's capital kept; the model drew the rest."
    assert [r["key"] for r in routes({"routes": ["whole"]})] == ["whole"]


def test_registration_reads_where_the_model_drew_the_letter():
    from canvas import registration
    from scipy.ndimage import binary_dilation
    path, box = capital(SPECTRAL.format(weight="SemiBold"), "F")
    canvas, editable, lay = letter_canvas(path, box, (512, 512), grow=10)
    same = registration(canvas, canvas, lay, 10)
    assert same["letter_iou"] == 1 and same["band"] == 0 and same["drift"] == 0 and same["stretch"] == 0
    moved = Image.new("L", canvas.size, 255)
    moved.paste(canvas.crop((0, 0, 492, 512)), (20, 0))          # 20 px right: about 39 units
    m = registration(moved, canvas, lay, 10)
    assert m["drift_xy"][0] == pytest.approx(20 * 1000 / 512, abs=3) and abs(m["drift_xy"][1]) < 3
    assert m["letter_iou"] < 0.9 and m["band"] > 0.05
    heavy = Image.fromarray(np.where(binary_dilation(np.asarray(canvas) < 128, iterations=12), 0, 255)
                            .astype(np.uint8))
    h = registration(heavy, canvas, lay, 10)
    assert h["band"] > 0.5 and h["drift"] < 3                       # heavier, not moved
    wide = registration(canvas.resize((768, 512)), canvas, lay, 10)
    assert wide["stretch"] == pytest.approx(0.405, abs=0.01)


def test_a_picture_sent_back_transparent_lies_on_white():
    # OpenAI answered pilot-ornament-prompt (2026-12-04) in RGBA: black
    # everywhere, its drawing in the alpha. Gray alone reads it all as ink.
    from canvas import registration
    path, box = capital(SPECTRAL.format(weight="SemiBold"), "F")
    canvas, editable, lay = letter_canvas(path, box, (512, 512), grow=10)
    rgba = np.zeros((512, 512, 4), np.uint8)
    rgba[..., 3] = 255 - np.asarray(canvas)                       # opaque black where the letter is
    sent = Image.fromarray(rgba, "RGBA")
    assert registration(sent, canvas, lay, 10)["band"] == 0
    back = np.asarray(put_back(sent, canvas, editable, lay))
    assert back.mean() > 128                                       # the ground is white, not black


def test_a_fal_request_is_priced_by_its_billable_units():
    assert run.usd({"billable_units": "1.5"}, None, 0.048) == pytest.approx(0.072)
    assert run.usd({"billable_units": None}, None, 0.048) is None
    assert run.usd({"inference_time": 3.5}, None, 0.048) is None
    assert run.usd({"billable_units": "n/a"}, None, 0.048) is None


def test_finishing_reports_the_registration_of_an_ornament_initial(spec):
    spec, root = spec
    spec["letters"], spec["attempts"] = "F", 1
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    rows = {r["route"]: r for r in run.finish(spec, root)}
    assert {"letter_iou", "band", "drift", "stretch"} <= set(rows["ornament"])
    assert "letter_iou" not in rows["whole"]
    json.dumps(rows["ornament"])
