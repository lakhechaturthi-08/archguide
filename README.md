# archguide

A zero-dependency Python CLI that scans a local repository (respecting `.gitignore`), constructs a compact file tree and multi-language symbol summary, runs a **200K token-count preflight check** with directory-level cost attribution and exclusions, and calls xAI's long-context endpoint (`https://api.x.ai/v1`) to generate an `ARCHITECTURE.md` onboarding guide.

## Features

- **Hierarchical `.gitignore` Support**: Honors root `.gitignore`, `.git/info/exclude`, and nested `.gitignore` files (including negations `!`, directory-only rules `dir/`, anchored paths, and `**` globs), while skipping binary files, noisy lockfiles, and credential files (`.env`, `.pem`, `.key`).
- **Compact File Tree & Multi-Language Symbol Summary**:
  - Uses Python's `ast` module and `tomllib` for Python source and `pyproject.toml`.
  - Extracts imports, classes, interfaces, structs, traits, functions, methods, entry points, and manifest metadata across TypeScript/JavaScript, Go, Rust, Java/Kotlin/C#, C/C++, Markdown, `package.json`, `Cargo.toml`, `go.mod`, `Dockerfile`, and `Makefile`.
- **200K Long-Context Pricing Preflight Check**:
  - Estimates prompt tokens locally (or verifies exact counts via `POST https://api.x.ai/v1/tokenize-text` with `--exact-tokens`).
  - Warns before crossing xAI's **200,000-token** long-context pricing threshold (where rates double) and shows top token-heavy directories.
  - Supports excluding directories via `--exclude` / `-x`, switching to `--symbols-only`, or interactively excluding directories when prompted in a terminal.
- **xAI Long-Context Generation**:
  - Supports both `POST https://api.x.ai/v1/chat/completions` (default) and `POST https://api.x.ai/v1/responses` (`--endpoint responses`), with built-in context/pricing awareness for `grok-4.7`, `grok-4.6`, `grok-4.5`, `grok-4.3`, `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning`, and `grok-4-0709`.

## Usage

Run directly with Python 3.10+ (no external packages required):

```bash
export XAI_API_KEY="your-xai-api-key"

# Preview file tree, symbol summary, and 200K preflight check without calling the API
python -m archguide /path/to/repo --dry-run --show-tree --show-symbols

# Generate ARCHITECTURE.md using xAI (interactive exclusion prompt if >= 200K tokens)
python -m archguide /path/to/repo

# Exclude heavy directories upfront
python -m archguide /path/to/repo --exclude docs --exclude tests/fixtures

# Use compact tree + symbol summary only (omit raw source bodies)
python -m archguide /path/to/repo --symbols-only

# Verify exact token counts via /v1/tokenize-text and use Grok 4.20 (1M context)
python -m archguide /path/to/repo --exact-tokens --model grok-4.20-0309-reasoning

# Non-interactive CI mode (allow crossing 200K threshold explicitly)
python -m archguide /path/to/repo --yes -o docs/ARCHITECTURE.md
```

Or install the `archguide` script when `setuptools` is available:

```bash
pip install -e .
archguide /path/to/repo --dry-run
```

## Testing

```bash
python -m unittest discover -s tests -v
```
