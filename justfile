venv:
    uv venv --allow-existing
    maturin develop --uv -G test

test: venv
    uv run --no-sync pytest -vv
