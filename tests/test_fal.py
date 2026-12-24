"""fal's queue with no network and no key: a stand-in queue answers, so what
is sent, what comes back and what goes into the record can be checked."""

import io
import json
import sys
from pathlib import Path as File

import httpx
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(File(__file__).resolve().parent.parent / "lib"))
import run
from canvas import png
from fal_images import ENDPOINTS, SCHEMA, FalError, FalImages, FalLost, check, check_schema, describe
from model import NotSent, Request, Result, error_fields
from test_generate import SPEC, fake_adapter, quiet, saved

QUEUED = "https://queue.fal.run/owner/app/requests/r-1"
PIC = "https://v3.fal.media/files/out.png"
WHITE = png(Image.new("L", (8, 8), 255))


class Queue:
    """Answers as fal's queue does; `answers` overrides any URL's answer."""

    def __init__(self, polls: int = 1, **answers):
        self.seen: list[httpx.Request] = []
        self.polls, self.answers = polls, answers

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        url = str(request.url)
        if request.method == "POST":
            if "post" in self.answers:
                return self.answers["post"](request)
            return httpx.Response(200, json={"request_id": "r-1", "status_url": f"{QUEUED}/status",
                                             "response_url": QUEUED, "queue_position": 0})
        if url.endswith("/status"):
            if "status" in self.answers:
                return self.answers["status"](request)
            self.polls -= 1
            if self.polls > 0:
                return httpx.Response(202, json={"status": "IN_PROGRESS", "request_id": "r-1"})
            return httpx.Response(200, json={"status": "COMPLETED", "metrics": {"inference_time": 3.5}})
        if url == QUEUED:
            if "result" in self.answers:
                return self.answers["result"](request)
            return httpx.Response(200, headers={"x-fal-billable-units": "1"}, json={
                "seed": 7, "description": "not for the record",
                "images": [{"url": PIC, "width": 8, "height": 8, "content_type": "image/png"}]})
        if url == PIC and "picture" in self.answers:
            return self.answers["picture"](request)
        return httpx.Response(200, content=WHITE)

    def posted(self) -> tuple[str, dict]:
        (post,) = [r for r in self.seen if r.method == "POST"]
        return post.url.path.lstrip("/"), json.loads(post.content)


def fal(model: str, queue: Queue, **params) -> FalImages:
    uploads = []

    def upload(data: bytes) -> str:
        uploads.append(data)
        return f"https://up.example/{uploads.index(data)}.png"
    ai = FalImages(model, client=httpx.Client(transport=httpx.MockTransport(queue)), upload=upload,
                   key="k3y", sleep=lambda s: None, **params)
    ai.uploads = uploads
    return ai


REF = ("D", Image.new("L", (6, 4), 200))


def canvas() -> tuple[Image.Image, np.ndarray]:
    editable = np.zeros((4, 6), bool)
    editable[:, 3:] = True
    return Image.new("L", (6, 4), 255), editable


def test_a_request_goes_through_the_queue_once_refusing_retries_and_fallbacks():
    q = Queue(polls=2)
    res = fal("google/nano-banana-2.1/edit", q, resolution="1K")(Request("p", (1536, 1024), refs=[REF], seed=5))
    path, body = q.posted()
    assert path == "google/nano-banana-2.1/edit"
    assert body == {"prompt": "p", "resolution": "1K", "aspect_ratio": "3:2", "seed": 5,
                    "image_urls": ["https://up.example/0.png"]}
    post = next(r for r in q.seen if r.method == "POST")
    assert post.headers["authorization"] == "Key k3y"
    assert post.headers["x-fal-no-retry"] == "1" and post.headers["x-app-fal-disable-fallback"] == "true"
    assert json.loads(post.headers["x-fal-object-lifecycle-preference"])["expiration_duration_seconds"] > 0
    assert [str(r.url) for r in q.seen[1:]] == [f"{QUEUED}/status"] * 2 + [QUEUED, PIC]
    assert "authorization" not in q.seen[-1].headers    # the key goes to the queue alone
    assert res.png == WHITE and res.request_id == "r-1"
    assert res.usage == {"billable_units": "1", "inference_time": 3.5}
    assert res.meta == {"endpoint": path, "seed": 7, "width": 8, "height": 8, "content_type": "image/png"}


def test_each_endpoint_takes_its_images_and_its_size_its_own_way():
    image, editable = canvas()
    q = Queue()
    ai = fal("bytedance/seedream/v5/pro/edit", q, watermark=False)
    ai(Request("p", (6, 4), image, editable, [REF]))
    path, body = q.posted()
    assert path == "bytedance/seedream/v5/pro/edit" and body["watermark"] is False
    sent = [ai.uploads[int(u[-5])] for u in body["image_urls"]]
    assert sent == [png(image), png(REF[1])]                # the canvas first
    assert body["image_size"] == {"width": 6, "height": 4} and "mask_url" not in body

    q = Queue()
    ai = fal("fal-ai/ideogram/v3", q)
    ai(Request("p", (1024, 1024), refs=[REF]))
    path, body = q.posted()
    assert path == "fal-ai/ideogram/v3" and body["image_size"] == {"width": 1024, "height": 1024}

    q = Queue()
    ai = fal("fal-ai/ideogram/v3", q)
    ai(Request("p", (6, 4), image, editable, [REF]))
    path, body = q.posted()
    assert path == "fal-ai/ideogram/v3/edit" and "image_size" not in body
    assert len(body["image_urls"]) == 1 and body["image_url"] != body["mask_url"] != body["image_urls"][0]
    mask = Image.open(io.BytesIO(ai.uploads[int(body["mask_url"][-5])]))
    assert mask.size == image.size and mask.mode == "L"
    assert (np.asarray(mask)[editable] == 255).all() and (np.asarray(mask)[~editable] == 0).all()


def test_an_image_is_uploaded_once():
    q = Queue(polls=-99)
    ai = fal("alibaba/qwen-image-3/edit", q)
    for _ in range(2):
        ai(Request("p", (6, 4), refs=[REF]))
    assert len(ai.uploads) == 1


def test_too_much_for_an_endpoint_is_not_sent():
    q = Queue()
    with pytest.raises(NotSent):
        fal("alibaba/qwen-image-3/edit", q)(Request("p", (6, 4), refs=[(str(k), Image.new("L", (6, 4), k))
                                                                        for k in range(4)]))
    with pytest.raises(NotSent):
        fal("blackforestlabs/flux-3/edit-image", q)(Request("p", (6, 4), refs=[REF], seed=1))
    assert not q.seen


def test_an_error_keeps_its_status_and_type_and_not_its_message():
    answer = lambda r: httpx.Response(422, json={"detail": [{"loc": ["body"], "msg": "acct-42 says no",
                                                             "type": "value_error.missing"}]})
    with pytest.raises(FalError) as e:
        fal("alibaba/qwen-image-3/edit", Queue(post=answer))(Request("p", (6, 4), refs=[REF]))
    assert error_fields(e.value) == {"class": "FalError", "status": 422, "type": "value_error.missing"}

    answer = lambda r: httpx.Response(500, json={"detail": "acct-42 broke", "error_type": "runner_server_error"})
    with pytest.raises(FalError) as e:
        fal("alibaba/qwen-image-3/edit", Queue(result=answer))(Request("p", (6, 4), refs=[REF]))
    # the request was taken and ran: the status is the fetch's, not the request's
    assert error_fields(e.value) == {"class": "FalError", "result_status": 500, "request_id": "r-1",
                                     "type": "runner_server_error"}


def test_no_answer_to_a_submission_is_not_tried_again():
    def timeout(request):
        raise httpx.ReadTimeout("no answer")
    q = Queue(post=timeout)
    with pytest.raises(httpx.ReadTimeout) as e:
        fal("alibaba/qwen-image-3/edit", q)(Request("p", (6, 4), refs=[REF]))
    assert len(q.seen) == 1 and "status" not in error_fields(e.value)


def test_a_request_taken_and_lost_is_recorded_with_its_id():
    req = Request("p", (6, 4), refs=[REF])
    model = "alibaba/qwen-image-3/edit"
    with pytest.raises(FalLost) as e:                                   # no result by the deadline
        fal(model, Queue(), deadline=-1)(req)
    assert error_fields(e.value) == {"class": "FalLost", "request_id": "r-1"}

    answer = lambda r: httpx.Response(404, json={"status": "NOT_FOUND"})
    with pytest.raises(FalLost):                                        # the queue no longer knows it
        fal(model, Queue(status=answer))(req)
    with pytest.raises(FalLost):                                        # done, but no picture to fetch
        fal(model, Queue(picture=lambda r: httpx.Response(404)))(req)
    with pytest.raises(FalLost):                                        # an answer with no picture in it
        fal(model, Queue(result=lambda r: httpx.Response(200, json={"images": []})))(req)


def test_an_answer_that_cannot_be_read_is_a_request_lost_with_its_id():
    req = Request("p", (6, 4), refs=[REF])
    model = "alibaba/qwen-image-3/edit"
    taken = {"request_id": "r-1", "status_url": f"{QUEUED}/status", "response_url": QUEUED}
    page = lambda r: httpx.Response(200, content=b"<html>")
    cases = [
        # the submission's answer is not JSON, or names no request: the id is in its headers, if anywhere
        ("r-h", Queue(post=lambda r: httpx.Response(200, headers={"x-fal-request-id": "r-h"}, content=b"<html>"))),
        (None, Queue(post=lambda r: httpx.Response(200, json={"queue_position": 0}))),
        # taken, and then an answer of another shape
        ("r-1", Queue(post=lambda r: httpx.Response(200, json={k: taken[k] for k in ("request_id", "response_url")}))),
        ("r-1", Queue(status=page)),
        ("r-1", Queue(result=page)),
    ]
    for rid, q in cases:
        with pytest.raises(FalLost) as e:
            fal(model, q)(req)
        fields = error_fields(e.value)
        assert "status" not in fields and fields.get("request_id") == rid
        assert sum(r.method == "POST" for r in q.seen) == 1


def test_what_the_endpoint_says_a_request_cost_is_kept_and_prices_it():
    told = {"input_tokens": 1800, "output_text_tokens": 0, "output_image_tokens": 1290, "cost": 0.0531,
            "note": "acct-42"}
    answer = lambda r: httpx.Response(200, headers={"x-fal-billable-units": "0.0531"}, json={
        "usage": told, "images": [{"url": PIC, "width": 8, "height": 8}]})
    res = fal("google/nano-banana-2.1/edit", Queue(result=answer))(Request("p", (6, 4), refs=[REF]))
    assert res.usage["reported"] == {k: v for k, v in told.items() if k != "note"}    # numbers only
    assert run.usd(res.usage, None, 1.0) == pytest.approx(0.0531)
    assert run.usd(res.usage, None, None) == pytest.approx(0.0531)          # its own figure, whatever the spec holds
    plain = fal("alibaba/qwen-image-3/edit", Queue())(Request("p", (6, 4), refs=[REF]))
    assert "reported" not in plain.usage and run.usd(plain.usage, None, 0.04) == pytest.approx(0.04)


def schema(name: str, **props) -> dict:
    """An endpoint's schema in the shape fal publishes."""
    return {"openapi": "3.0.4", "components": {"schemas": {
        "QueueStatus": {"properties": {}},
        f"{name}Input": {"properties": {"prompt": {"type": "string"}, **props}},
        f"{name}Output": {"properties": {}}}}}


QWEN = schema("QwenImage3Edit", image_urls={"type": "array"}, seed={"anyOf": [{"type": "integer"}, {"type": "null"}]},
              image_size={"anyOf": [{"$ref": "#/components/schemas/ImageSize"}, {"enum": ["square"]}]},
              output_format={"type": "string", "enum": ["jpeg", "png"], "default": "png"},
              enable_prompt_expansion={"type": "boolean", "default": True},
              num_images={"type": "integer", "default": 1})


def test_an_endpoints_schema_is_read_without_the_key_and_the_same_schema_is_the_same_bytes():
    seen = []

    def answer(request):
        seen.append(request)
        body = json.dumps(QWEN if len(seen) == 1 else dict(reversed(QWEN.items())))
        return httpx.Response(200, content=body)
    client = httpx.Client(transport=httpx.MockTransport(answer))
    first = describe("alibaba/qwen-image-3/edit", client)
    assert list(first) == ["alibaba/qwen-image-3/edit"]
    assert str(seen[0].url) == f"{SCHEMA}?endpoint_id=alibaba%2Fqwen-image-3%2Fedit"
    assert "authorization" not in seen[0].headers
    assert describe("alibaba/qwen-image-3/edit", client) == first        # key order does not matter
    assert list(describe("fal-ai/ideogram/v3", client)) == ["fal-ai/ideogram/v3", "fal-ai/ideogram/v3/edit"]
    down = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(SystemExit, match="nothing was sent"):
        describe("alibaba/qwen-image-3/edit", down)


def test_a_specs_settings_are_held_to_the_schema_read_that_day():
    model = "alibaba/qwen-image-3/edit"
    kept = {model: json.dumps(QWEN).encode()}
    fine = {"model": model, "seeded": True, "params": {"output_format": "png", "num_images": 1}}
    check_schema(fine, kept)
    for params, why in (({"negative_prompt": ""}, "takes no negative_prompt"),       # an input it does not have
                        ({"output_format": "webp"}, "not one of")):                  # a value it does not list
        with pytest.raises(SystemExit, match=why):
            check_schema(fine | {"params": params}, kept)
    # what the adapter itself sends must be there too: here the endpoint has dropped its seed
    unseeded = {k: v for k, v in QWEN["components"]["schemas"]["QwenImage3EditInput"]["properties"].items()
                if k != "seed"}
    with pytest.raises(SystemExit, match="takes no seed"):
        check_schema(fine, {model: json.dumps(schema("QwenImage3Edit", **unseeded)).encode()})
    few = QWEN["components"]["schemas"]["QwenImage3EditInput"]["properties"] | {"image_urls": {"maxItems": 2}}
    with pytest.raises(SystemExit, match="2 images at most"):
        check_schema(fine, {model: json.dumps(schema("QwenImage3Edit", **few)).encode()})
    with pytest.raises(SystemExit, match="not of the shape"):
        check_schema(fine, {model: b"{}"})
    # a canvas goes elsewhere with a mask: both endpoints must take every setting
    ideo = {"image_urls": {}, "seed": {}, "rendering_speed": {"enum": ["TURBO", "QUALITY"]}}
    both = {"fal-ai/ideogram/v3": json.dumps(schema("IdeogramV3", image_size={}, negative_prompt={}, **ideo)).encode(),
            "fal-ai/ideogram/v3/edit": json.dumps(schema("IdeogramV3Edit", image_url={}, mask_url={}, **ideo)).encode()}
    m = {"model": "fal-ai/ideogram/v3", "seeded": True, "params": {"rendering_speed": "QUALITY"}}
    check_schema(m, both)
    with pytest.raises(SystemExit, match="v3/edit: takes no negative_prompt"):
        check_schema(m | {"params": {"negative_prompt": ""}}, both)


def test_reading_is_tried_again_since_it_costs_nothing():
    down = iter([True, False])

    def flaky(request):
        if next(down):
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"status": "COMPLETED"})
    q = Queue(status=flaky)
    assert fal("alibaba/qwen-image-3/edit", q)(Request("p", (6, 4), refs=[REF])).request_id == "r-1"
    assert sum(r.method == "POST" for r in q.seen) == 1


def test_the_key_is_not_sent_where_the_queue_did_not_say():
    answer = lambda r: httpx.Response(200, json={"request_id": "r-1", "status_url": "https://elsewhere.example/s",
                                                 "response_url": QUEUED})
    q = Queue(post=answer)
    with pytest.raises(FalLost):
        fal("alibaba/qwen-image-3/edit", q)(Request("p", (6, 4), refs=[REF]))
    assert len(q.seen) == 1


def test_a_spec_is_checked_against_its_endpoint():
    fine = {"model": "alibaba/qwen-image-3/edit", "max_images": 3}
    check(fine, 6)
    for wrong in ({"model": "nobody/nothing"}, {"model": "alibaba/qwen-image-3/edit"},
                  {"model": "blackforestlabs/flux-3/edit-image", "params": {"resolution": "1k"}, "seeded": True},
                  {"model": "blackforestlabs/flux-3/edit-image"}):
        with pytest.raises(SystemExit):
            check(wrong, 6)


@pytest.mark.parametrize("name,count", [("matched-rinceau", 288), ("pilot-ornament-prompt", 12),
                                        ("pilot-ornament-open", 12), ("pilot-fal", 10)])
def test_the_runs_prepared_fit_their_endpoints_and_their_ceilings(name, count):
    spec = run.load(name)
    for m in spec["model"]:
        if m["provider"] == "fal":
            check(m, len(spec["refs"]["letters"]))
    jobs = run.plan(spec)
    assert len(jobs) == count == len({j.id for j in jobs}) and count <= spec["max_requests"]
    assert {m["model"] for m in spec["model"] if m["provider"] == "fal"} <= set(ENDPOINTS)


def test_the_fal_pilot_is_the_matched_run_in_small():
    # the pilot's findings (prices, Ideogram's mask, sizes) are only the matched
    # run's if the two ask the same thing: a correction to one goes into both
    pilot, matched = run.load("pilot-fal"), run.load("matched-rinceau")
    fal_models = lambda spec: [m for m in spec["model"] if m["provider"] == "fal"]
    assert pilot["model"] == fal_models(pilot) == fal_models(matched)
    for part in ("prompt", "letter", "refs", "finish", "idiom", "routes"):
        assert pilot[part] == matched[part], part
    assert set(pilot["letters"]) <= set(matched["letters"])
    mine = {j.id: j for j in run.plan(matched)}
    refs = run.references(run.EBGI, pilot["refs"]["letters"])
    for j in run.plan(pilot):                       # each of its requests is one the matched run makes
        a, b = run.request(pilot, j, refs)[0], run.request(matched, mine[j.id], refs)[0]
        assert (a.prompt, a.size, [n for n, _ in a.refs]) == (b.prompt, b.size, [n for n, _ in b.refs])
        assert (a.image is None) == (b.image is None)
        if a.image is not None:
            assert png(a.image) == png(b.image) and (a.editable == b.editable).all()


@pytest.fixture
def small(tmp_path):
    (tmp_path / "runs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "t" / "spec.toml").write_text(SPEC.replace('letters = "D"', 'letters = "DGL"'))
    spec = run.load("t", tmp_path)
    spec["letters"], spec["attempts"] = "F", 1
    return spec, tmp_path


def test_a_model_of_few_images_takes_the_first_references_and_a_seed_follows_from_the_job(small):
    spec, root = small
    spec["model"][0] |= {"max_images": 2, "seeded": True}
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    recs = {r["route"]: r for r in saved(spec, root)}
    assert list(recs["whole"]["inputs"]["refs"]) == ["D", "G"]
    assert list(recs["ornament"]["inputs"]["refs"]) == ["D"]
    assert recs["whole"]["seed"] != recs["ornament"]["seed"]
    job = next(j for j in run.plan(spec) if j.route == "whole")
    again, _ = run.request(spec, job, [])
    assert again.seed == recs["whole"]["seed"]


def test_a_request_that_never_left_is_a_failure_and_not_an_unknown(small):
    spec, root = small

    def unsent(model, **params):
        def call(req):
            raise NotSent("an upload failed")
        return call
    with pytest.raises(NotSent):
        run.execute(spec, {"fake": unsent}, go=True, root=root, log=quiet)
    assert [e["event"] for e in run.events(spec, root)] == ["sent", "failed"]
    assert run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)  # no --abandon needed


def test_a_result_that_cannot_be_fetched_waits_for_the_author(small):
    spec, root = small
    spec["routes"] = ["whole"]
    broken = lambda r: httpx.Response(502, json={"detail": "acct-42", "error_type": "bad_gateway"})
    with pytest.raises(FalError):
        run.execute(spec, {"fake": lambda model, **p: fal("alibaba/qwen-image-3/edit", Queue(result=broken))},
                    go=True, root=root, log=quiet)
    sent, lost = run.events(spec, root)
    # fal took it and ran it: done, likely billed, and not to be asked for again unseen
    assert lost["event"] == "unknown"
    assert lost["error"] == {"class": "FalError", "result_status": 502, "request_id": "r-1", "type": "bad_gateway"}
    with pytest.raises(SystemExit, match="--abandon"):
        run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet)
    assert run.execute(spec, {"fake": fake_adapter}, go=True, abandon=True, root=root, log=quiet)


def test_a_seed_is_the_runs_and_the_jobs_so_two_runs_do_not_repeat_each_other(small):
    spec, root = small
    spec["model"][0]["seeded"] = True
    job = run.plan(spec)[0]
    here, _ = run.request(spec, job, [])
    there, _ = run.request(spec | {"name": "another"}, job, [])
    assert here.seed != there.seed and 0 <= here.seed < 2 ** 31
    # the pilot and the matched run share job ids, models, prompts and inputs: not their seeds
    seeds = {}
    for name in ("matched-rinceau", "pilot-fal"):
        s = run.load(name)
        refs = run.references(run.EBGI, s["refs"]["letters"])
        seeds[name] = {j.id: run.request(s, j, refs)[0].seed for j in run.plan(s)
                       if run._model(s, j).get("seeded")}
    shared = seeds["matched-rinceau"].keys() & seeds["pilot-fal"].keys()
    assert shared and all(seeds["matched-rinceau"][i] != seeds["pilot-fal"][i] for i in shared)


def test_a_request_names_its_spec_its_idiom_and_the_schema_read_that_day(small):
    spec, root = small
    spec["routes"] = ["whole"]
    spec["idiom"] = "rinceau"
    kept = json.dumps(QWEN, sort_keys=True).encode()
    run.execute(spec, {"fake": fake_adapter}, go=True, root=root, log=quiet,
                schemas={("fake", "ebgi-2026-10-30"): {"owner/app": kept}})
    (rec,) = saved(spec, root)
    import hashlib
    assert rec["spec_sha256"] == hashlib.sha256((root / "runs/t/spec.toml").read_bytes()).hexdigest()
    assert rec["idiom"] == "rinceau"
    assert rec["schema"] == {"owner/app": hashlib.sha256(kept).hexdigest()}
    assert (root / "out/runs/t/inputs/sha256" / f"{rec['schema']['owner/app']}.json").read_bytes() == kept


def test_a_picture_is_named_for_what_it_is_and_finished_all_the_same(small):
    spec, root = small
    spec["routes"] = ["whole"]

    def jpeg(model, **params):
        draw = fake_adapter(model, **params)

        def call(req):
            buf = io.BytesIO()
            Image.open(io.BytesIO(draw(req).png)).save(buf, "JPEG")
            return Result(buf.getvalue(), request_id="req_j", seconds=0.0)
        return call
    run.execute(spec, {"fake": jpeg}, go=True, root=root, log=quiet)
    (rec,) = saved(spec, root)
    assert rec["output"]["file"].endswith(".jpg")
    assert run.finish(spec, root)[0]["path_bytes"] > 0

    f = root / "runs/t/records.jsonl"
    f.write_text("".join(line + "\n" for line in f.read_text().splitlines()[:2]))  # lost "saved"
    assert run.execute(spec, {"fake": jpeg}, go=True, root=root, log=quiet) == []
    assert saved(spec, root)[0]["output"]["file"].endswith(".jpg")
