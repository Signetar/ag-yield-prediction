.PHONY: setup check
setup:
	uv sync --python 3.11

check:
	.venv/bin/python -m pytest -q
