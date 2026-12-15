venv:
    uv venv --allow-existing
    maturin develop --uv -G test

test-rs:
    cargo test --all-targets

test-py: venv
    uv run --no-sync pytest -vv

test: test-rs test-py

docs:
    uv run --only-group doc sphinx-build -M html docs docs/_build -W
