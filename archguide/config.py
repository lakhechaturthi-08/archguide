"""Configuration, model pricing tiers, and scanner defaults for archguide."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-4.7"
DEFAULT_OUTPUT_FILE = "ARCHITECTURE.md"
DEFAULT_MAX_OUTPUT_TOKENS = 8_192
DEFAULT_MAX_FILE_BYTES = 256 * 1024  # 256 KiB per file

# xAI doubles token rates when prompt context reaches or exceeds 200,000 tokens.
LONG_CONTEXT_THRESHOLD = 200_000
APPROACHING_THRESHOLD_RATIO = 0.90


@dataclass(frozen=True)
class ModelPricing:
    """Pricing and context-window metadata for an xAI model (USD per 1M tokens)."""

    model_id: str
    context_window: int
    input_per_m: float
    output_per_m: float
    long_input_per_m: float
    long_output_per_m: float
    known: bool = True


MODEL_PRICING: dict[str, ModelPricing] = {
    "grok-4.7": ModelPricing(
        model_id="grok-4.7",
        context_window=500_000,
        input_per_m=2.00,
        output_per_m=6.00,
        long_input_per_m=4.00,
        long_output_per_m=12.00,
    ),
    "grok-4.7-fast": ModelPricing(
        model_id="grok-4.7-fast",
        context_window=500_000,
        input_per_m=4.00,
        output_per_m=12.00,
        long_input_per_m=6.00,
        long_output_per_m=18.00,
    ),
    "grok-4.6": ModelPricing(
        model_id="grok-4.6",
        context_window=500_000,
        input_per_m=2.00,
        output_per_m=6.00,
        long_input_per_m=4.00,
        long_output_per_m=12.00,
    ),
    "grok-4.5": ModelPricing(
        model_id="grok-4.5",
        context_window=500_000,
        input_per_m=2.00,
        output_per_m=6.00,
        long_input_per_m=4.00,
        long_output_per_m=12.00,
    ),
    "grok-4.3": ModelPricing(
        model_id="grok-4.3",
        context_window=1_000_000,
        input_per_m=1.25,
        output_per_m=2.50,
        long_input_per_m=2.50,
        long_output_per_m=5.00,
    ),
    "grok-4.20-0309-reasoning": ModelPricing(
        model_id="grok-4.20-0309-reasoning",
        context_window=1_000_000,
        input_per_m=1.25,
        output_per_m=2.50,
        long_input_per_m=2.50,
        long_output_per_m=5.00,
    ),
    "grok-4.20-0309-non-reasoning": ModelPricing(
        model_id="grok-4.20-0309-non-reasoning",
        context_window=1_000_000,
        input_per_m=1.25,
        output_per_m=2.50,
        long_input_per_m=2.50,
        long_output_per_m=5.00,
    ),
    "grok-4-0709": ModelPricing(
        model_id="grok-4-0709",
        context_window=256_000,
        input_per_m=3.00,
        output_per_m=15.00,
        long_input_per_m=6.00,
        long_output_per_m=30.00,
    ),
    "grok-build-0.1": ModelPricing(
        model_id="grok-build-0.1",
        context_window=256_000,
        input_per_m=1.00,
        output_per_m=2.00,
        long_input_per_m=2.00,
        long_output_per_m=4.00,
    ),
}

_FALLBACK_PRICING = ModelPricing(
    model_id="custom",
    context_window=500_000,
    input_per_m=2.00,
    output_per_m=6.00,
    long_input_per_m=4.00,
    long_output_per_m=12.00,
    known=False,
)


def get_model_pricing(model: str) -> ModelPricing:
    """Return pricing and context metadata for a model ID, with prefix/fallback support."""
    normalized = model.strip().lower()
    if normalized in MODEL_PRICING:
        return MODEL_PRICING[normalized]
    # Match versioned snapshots such as "grok-4.7-2026..."
    for key in sorted(MODEL_PRICING, key=len, reverse=True):
        if normalized.startswith(key):
            base = MODEL_PRICING[key]
            return ModelPricing(
                model_id=model,
                context_window=base.context_window,
                input_per_m=base.input_per_m,
                output_per_m=base.output_per_m,
                long_input_per_m=base.long_input_per_m,
                long_output_per_m=base.long_output_per_m,
                known=True,
            )
    return ModelPricing(
        model_id=model,
        context_window=_FALLBACK_PRICING.context_window,
        input_per_m=_FALLBACK_PRICING.input_per_m,
        output_per_m=_FALLBACK_PRICING.output_per_m,
        long_input_per_m=_FALLBACK_PRICING.long_input_per_m,
        long_output_per_m=_FALLBACK_PRICING.long_output_per_m,
        known=False,
    )


ALWAYS_IGNORED_DIRS: frozenset[str] = frozenset({".git"})

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".tiff",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".a",
        ".lib",
        ".o",
        ".obj",
        ".pyc",
        ".pyo",
        ".pyd",
        ".class",
        ".jar",
        ".war",
        ".ear",
        ".wasm",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".mp3",
        ".mp4",
        ".mov",
        ".avi",
        ".wav",
        ".flac",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".bin",
        ".dat",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".safetensors",
        ".onnx",
        ".npy",
        ".npz",
        ".parquet",
        ".arrow",
    }
)

NOISY_LOCKFILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "bun.lock",
        "cargo.lock",
        "poetry.lock",
        "pipfile.lock",
        "uv.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "flake.lock",
        "pdm.lock",
    }
)

SENSITIVE_BASENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        ".env.test",
        ".env.staging",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
    }
)

SENSITIVE_EXTENSIONS: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".jks"})

MANIFEST_FILENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "package.json",
        "tsconfig.json",
        "cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "gemfile",
        "composer.json",
        "makefile",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yml",
        "compose.yaml",
    }
)

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "jsx",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".cs": "csharp",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".md": "markdown",
    ".mdx": "markdown",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
}
