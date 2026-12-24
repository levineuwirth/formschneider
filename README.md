# formschneider

A *Formschneider* cut the woodblock from a drawing someone else had made.
This repository does that job for ornamental initials: image models
draw, and formschneider cuts what they draw into outlines that
[levineuwirth.org](https://levineuwirth.org) can draw in, shade and ink.
It is also the bench for a matched trial of those models, whose write-up
will live on the site.

## The trial

Two routes to a machine-made initial are compared on the same six
letters (A, F, I, O, S, W), the same style references and the same
number of attempts, and each result goes through the same cut:

- **whole initial**: the model draws letter and ornament together;
- **ornament only**: the letter is Spectral's capital, fixed and
  masked, and the model draws only the ground around it.

Each is measured four ways: whether the letter is right, whether the six
read as one set, what the outlines cost against EB Garamond Initials'
own, and how many attempts it takes to get one worth keeping. Rinceau
(vine scrolls on open ground, EB Garamond Initials' own idiom) comes
first; criblé (a dotted ground) second. Every generated picture keeps
its provenance (model, version, date, prompt, seed, mask, cost and terms)
from the moment it is made.

## What the site takes

A set: a directory with one SVG per capital (`F.svg`), which a page
names in its frontmatter (`initials: /initials/eb-garamond`). Each SVG
holds its outlines three times, as a hairline shade, as cuts drawn in
one by one, and as the ink that fills them (`lib/initial.py`; the
site's `MARKS.md` §2.6 is the contract). `tests/test_cut.py` holds the
code to EB Garamond Initials' ten letters exactly as the site has them.

Nothing here writes a set yet. A run ends in initials judged one by one
(see Judging), several to a letter; the step that picks one for each
capital and writes `F.svg` and its siblings waits for the matched run.

## Calibration

`make calibrate` draws EB Garamond Initials' A, F and O as pictures at
512, 1024 and 2048 px and traces them back over a grid of potrace's
settings. Each trace is scored on what it costs and on how much of the
original's ink it keeps (IoU at 1000 px). A clean picture of 1024 px or
more traces back at 1.0–1.2 times the original's path data with an IoU
of 0.98 (the F, with the finest vines, needs 2048 px). So the budget can
be met when the cut is given a clean picture.

## Scans

`make scans` tries the cut on real woodcut initials: nine scans from
Wikimedia Commons, recorded with their sources and licenses in
`corpus/scans.json` (`bin/corpus` adds and fetches them). They cover
rinceau at low resolution and in photographs of a page, criblé, dense
hatching and a black ground.

Traced as they are, the six scans of 639 px or more cost 4 to 62 times
the budget; the three of 519 px or less, with few pixels for an edge to
wobble over, cost 0.7 to 1.2. Most of the cost is that wobble of a
printed edge, which potrace follows faithfully.
So the cut refits each contour with fewer curves within a tolerance
(`lib/simplify.py`). Fidelity is measured as deviation, the 95th
percentile of distance between the trace's outline and the scan's in
both directions, in units of a thousand along the initial's long side.
An initial is shown at most about 230 device pixels tall, so 2 units is
under half a pixel.

Cost is then the scan's edge length, a fact of the design, times bytes
per unit of edge, a fact of the cut. With a refit within 2 units, the
cut spends 0.6 to 1.2 bytes per unit on rinceau. EB Garamond Initials' F,
drawn by hand, spends 0.62. What remains is edge length. The F has about
29,000 units of edge. The rinceau scans run from 33,000 to 80,000 and come
in at 1.1 to 5.5 times the budget. Criblé (94,000) comes in at 6 to 10
times, and hatching (116,000 to 134,000) at 10 to 22 times. The budget is
therefore a limit on how much edge an initial may have, and it can be
measured on a picture before anything is traced.

## Generating

A run is a directory under `runs/`. `spec.toml` says what is asked of
which models: letters, attempts, routes, sizes, prompts, references, and
the kept letter. OpenAI's model is named by its dated snapshot, so every
request in a run goes to the same one. fal's endpoints have no dated
versions: with `--go` each one's public schema, which holds every input's
default, is read first, the spec's settings are held to it, and it is kept
with the run's inputs; the spec sends the defaults that bear on the
picture, so they do not move with the endpoint. `records.jsonl` is an
append-only log of each request's events:

- **sent:** written to disk before the request goes out, with the prompt,
  the settings, the seed (from the run's name and the job, so a retry
  repeats it and another run does not; null for a model that takes none),
  a checksum of every input, of the spec file and of each schema read,
  the idiom, the terms, the prices the spec records, the commit and client
  libraries that sent it (and whether the code or the run's spec had
  changes not committed), and the time;
- **returned:** the request id, usage, its cost (the endpoint's own figure
  where it gives one, else the usage at those prices), and the checksum of
  what came back, written before the picture is touched;
- **saved:** the picture written and read back;
- **failed:** the provider answered the request with an error: its class,
  status, request id and provider code, but never its message, which can
  name an account;
- **unknown:** no answer at all (a timeout, a lost connection), or a
  request the provider took whose result could not be read or fetched, so
  whether it was done, and billed, is unknown.

The client never retries on its own, so every request is on record before
it can cost anything, and none is repeated silently. A request that was
sent and never heard of again, or whose outcome is unknown, stops the run
until the author has checked the provider's usage and passes `--abandon`.
Requests go out breadth first, so `--limit` samples every route and
letter. Both files are in git.
The pictures, and every input under its checksum, go to `out/runs/NAME/`.
Finishing reads only the record and the files it names, checked, so
editing the spec after a run cannot change what the run's pictures are
finished with, and it writes the versions of what it cut with to
`finished/tools.json`. `bin/archive` packs a run's pictures and kept
inputs with its record into one archive, built the same way every time,
and writes its checksum to `runs/NAME/archives.json`, so any copy kept
elsewhere can be checked against git; where the copies are is the
author's to write into that file, and packing an unchanged run again
leaves it as it is.

- **Ornament only:** Spectral SemiBold's capital is set in its block on a
  canvas of the provider's size, and the model may draw everywhere but the
  letter and a thin halo around it. Some providers honor a mask only
  loosely, so the letter and halo are put back from the canvas afterwards.
  With `fill` (the matched run), a wide letter's block is widened to its
  canvas (W's to 1500 × 1000 on 1536 × 1024), so the ornament a model draws
  to the canvas's edges is not cropped off at the block's. The plan writes
  `LETTER-halo.png` beside each canvas: the letter, and in red what is kept
  white around it.
- **References:** EB Garamond Initials' D, G, L, N, Q and T, none of the
  trial's letters, so no reference can be copied.
- **Finishing:** every picture gets the same fixed finishing, the setting
  fixed on the scans before any generated picture was seen, after the
  picture is laid on white (a model may answer with a transparent
  ground: OpenAI did in pilot-ornament-prompt, not in the pilot). With
  `[finish] crop = "ink"` (the matched run, recorded with each request),
  a whole initial is first cut to its ink, as the ornament route is cut to
  its block: the pilot's whole initials left about 5% white on every side.
  The cut takes as ink what is strictly darker than the gray level that
  best splits the picture (Otsu's). A pixel at the level itself could as
  well be ink, and on the three pilots' 72 pictures that one gray level in
  255 moves a cut's path data by 0.7% at the median and 1.8% at most, as
  often down as up; it takes three cuts across the budget and changes the
  fitted tolerance of six. The rule stays as it was fixed (2026-12-24), and
  the budget's line is no finer than that: an initial within about 2% of
  it takes its fitted tolerance by chance.
- **Providers:** OpenAI directly, and through fal.ai the endpoints
  `lib/fal_images.py` knows, each with its own way of taking images and a
  size. fal's queue is called over plain HTTP, refusing its retries and its
  fallbacks to other endpoints, because fal's client library retries on its
  own with no way to turn that off. fal has no dated snapshots of its models,
  so the date in the record is all that says which version answered.

```sh
bin/generate pilot-openai        # plan only: what would be sent, and its inputs in out/
bin/generate pilot-openai --go --limit 4   # send four (keys from .env); stops at an error
bin/finish pilot-openai          # put back, cut, measure: out/runs/pilot-openai/finished/
bin/archive pilot-openai         # pictures, inputs and record in one checked archive
```

Finishing also reports, for each ornament-only initial, how the model's own
picture of the letter sat on the kept one before it was put back:
`letter_iou` over the letter and its halo, `band` (the share of a thin
ring outside the halo the model inked, which shows as a dark band once the
kept letter is put back), `drift` (how far the model moved the letter, in
units) and `stretch` (for a model that chose its own size). In the OpenAI
pilot, with a mask, the model kept the A where it was and redrew the O
smaller and off center. Since 2026-11-11 a model's cost is recorded with
each request: the endpoint's own figure where its answer gives one, else
its usage at `usd_per_mtok` (OpenAI) or the billable units fal reports at
`usd_per_unit`. The 48 requests of `pilot-openai`, made before that, carry
their usage and no cost; at the same rates they come to $5.05.
`runs/pilot-fal` tries each fal model once per route before the matched
run.

`runs/smoke-openai` is the first picture: one request of 2026-10-30, made
before the runner existed, its record written afterwards from the note kept
with it.

## Judging

What the author decides is made on two pages and kept in git beside the
record.

```sh
bin/curate pilot-openai          # a curation page to publish: keep or reject each, judge each set
bin/verdicts pilot-openai DIR    # its decisions into runs/pilot-openai/verdicts.jsonl
bin/sweep pilot-openai           # every picture refit at each tolerance on the fit's ladder
bin/compare pilot-openai         # a page of the kept initials over budget, at each tolerance up to the fitted one
bin/choices pilot-openai DIR     # its choices into runs/pilot-openai/choices.jsonl
```

`bin/curate` sets every finished initial as the dropcap of a paragraph
from the site, at the site's size and with its drawing-in, beside Keep
and Reject, and asks of each route whether it reads as one set. A kept
initial that is over the budget at the fixed finishing's tolerance is
then cut at each looser tolerance on the ladder (2, 3, 4, 5, 6, 8) up to
the tightest that fits, by `bin/sweep`, with how far each refit moves the
outline; `bin/compare` shows those versions in place and enlarged, and the
author keeps the initial at one of them, the fitted one or a tighter one
over budget where smoothing damaged the drawing, or finds it no longer a
keeper. `bin/choices` prints which initials the site would take, each at
its tolerance.

Each page is published as an artifact and keeps the decisions in that
artifact's database, which only its owner can write: `verdicts/<id>` and
`sets/<route>` for the curation page, `choices/<id>` for the comparison
page. `bin/verdicts` and `bin/choices` take them as files, one JSON
document per id in a folder named for its collection
(`DIR/verdicts/<id>.json`); reading them out of the database into that
shape is not scripted here. Both check every document against the record
before writing anything (a verdict for every saved picture and for no
other, a choice for every kept initial over budget at a tolerance its
page showed), and write a sorted file, so the same decisions are always
the same bytes.

## Running

Python 3.12 or later through [uv](https://docs.astral.sh/uv/), at the
package versions `uv.lock` holds, with `potrace` and `rsvg-convert` from
the system. The fonts come from the
sources `fonts.json` records, checked against its checksums: EB Garamond
Initials from CTAN, and Spectral from the Google Fonts revision
levineuwirth.org pins, so the kept letter is the one the site sets.

```sh
bin/fonts        # the fonts, into out/fonts/
make test        # the cut against known outlines
make calibrate   # out/calibrate/: results.md, results.json, sheet.png, svg/
bin/corpus fetch # the scans corpus/scans.json records, into out/corpus/
make scans       # out/scans/: the same, for the scans
uv run --extra openai --extra fal bin/generate NAME   # see Generating
```

## CI

GitHub runs `make test` on every push (`.github/workflows/tests.yml`),
with the fonts from `bin/fonts` and the EB Garamond set from
levineuwirth.org's repository. A test that skips there fails the run.

## License

Copyright (C) 2026 Levi Neuwirth.

The code is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the
Free Software Foundation, either version 3 of the License, or (at your
option) any later version (`LICENSE`). It is distributed in the hope
that it will be useful, but WITHOUT ANY WARRANTY; without even the
implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

Commits through `04cbda3` were released under the MIT License, and
copies taken from them stay under it.

Fonts are not copied into the repository. A generated initial carries
its own terms, recorded with it, which depend on the model that drew it.
