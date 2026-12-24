# Plain Python 3 scripts; `uv` supplies what the system lacks, at the
# versions uv.lock holds (--locked refuses a lock that pyproject.toml has
# moved past). potrace and rsvg-convert come from the system.
.PHONY: test calibrate scans
test:
	uv run --locked --extra dev python -m pytest
calibrate:
	uv run --locked bin/calibrate
scans:
	uv run --locked bin/corpus fetch
	uv run --locked bin/scans
