venv:
    uv venv --allow-existing
    maturin develop --uv -G test

test-rs:
    cargo test --all-targets

test-py: venv
    uv run --no-sync pytest -vv

test: test-rs test-py
