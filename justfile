venv:
    uv venv --allow-existing
    maturin develop --uv -G test,doc

test-rs:
    cargo test --all-targets

test-py: venv
    uv run --no-sync pytest -vv

test: test-rs test-py

docs: venv
    uv run --no-sync sphinx-build -M html docs docs/_build -W
