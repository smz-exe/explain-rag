from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Configuration
    anthropic_api_key: SecretStr = SecretStr("")
    claude_model: str = "claude-sonnet-5"
    claude_max_tokens: int = 4096
    claude_timeout: float = 120.0  # Timeout in seconds for Claude API calls
    claude_max_retries: int = 2  # Max retries for transient failures

    # Defer faithfulness verification to a background task so /query returns
    # as soon as the answer is generated (verification dominates latency)
    deferred_verification: bool = True

    # HTTP hardening
    max_request_body_bytes: int = 1_048_576  # Reject request bodies larger than 1 MiB

    # Research Atlas: the stored coordinates can come from older clustering code
    # or miss papers another process ingested, so the app recomputes them once
    # per process and whenever the papers with embeddings change. This starts
    # the first recompute in the background at startup instead of on the first
    # Atlas request.
    recompute_coordinates_on_startup: bool = True
    # Minimum seconds between two checks of the database for papers the Atlas
    # does not show. The check runs on public read paths, so this caps its
    # database load whatever the traffic.
    atlas_staleness_check_interval_seconds: float = 30.0

    # Embedding Configuration (FastEmbed with ONNX Runtime)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"  # FastEmbed format

    # Retrieval Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    default_top_k: int = 10
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # FastEmbed format

    # Storage Configuration
    # Research Atlas cache. Production keeps it on the Fly volume (fly.toml),
    # so a restart serves the last Atlas instead of waiting for UMAP.
    sqlite_db_path: str = "./data/queries.db"

    # Database Configuration (Supabase / PostgreSQL) — required
    # Format: postgresql://user:password@host:port/database
    database_url: str = ""
    database_pool_min: int = 2
    database_pool_max: int = 10
    # Without these a stalled connection or exhausted pool hangs the request forever.
    database_command_timeout: float = 30.0  # Max seconds for a single statement
    database_acquire_timeout: float = 10.0  # Max seconds waiting for a connection
    # Every checkout is pinged first; one that does not answer within this many
    # seconds is replaced. Catches sockets left dead by a long Fly suspend.
    database_ping_timeout: float = Field(default=2.0, gt=0)

    # Model Loading Configuration
    preload_models: bool = True  # Preload models at startup to avoid cold start
    hf_offline_mode: bool = False  # Use only locally cached HuggingFace models
    hf_token: SecretStr = SecretStr("")  # HuggingFace token for higher rate limits
    # None defers to the library default; the Dockerfile points HF_HOME at the volume.
    model_cache_dir: str | None = None

    # Visualization Configuration (UMAP)
    umap_n_neighbors: int = 15  # Number of neighbors for UMAP
    umap_min_dist: float = 0.1  # Minimum distance between points in low-dimensional space

    # Clustering Configuration (UMAP projection, then HDBSCAN)
    # Clustering runs on its own UMAP projection, separate from the 3D display:
    # mean-of-chunk paper embeddings all sit near the corpus centroid, so HDBSCAN
    # on the raw 384-d vectors merged 119 of 128 papers into a single cluster.
    # The projection shares umap_n_neighbors and the cosine metric with the display.
    cluster_umap_n_components: int = 10  # Dimensionality of the clustering projection
    cluster_umap_min_dist: float = 0.0  # 0 packs neighbors tightly, which suits clustering
    hdbscan_min_cluster_size: int = 3  # Floor for the minimum cluster size
    hdbscan_min_cluster_fraction: float = 0.05  # Minimum cluster size as a share of papers
    hdbscan_min_samples: int = 1  # Higher values collapsed to 2 clusters on some seeds
    # Largest cluster as a share of papers. Without it, some UMAP seeds put about
    # 110 of 128 papers in one cluster.
    hdbscan_max_cluster_fraction: float = 0.3

    # Server Configuration
    # Note: the listen address and port are set by the Dockerfile's uvicorn
    # command, not from here — a setting nothing reads would only mislead.
    cors_origins: list[str] = ["http://localhost:3000"]
    environment: Literal["development", "production"] = "development"

    # Rate Limiting Configuration
    rate_limit_query: str = "10/minute"  # Rate limit for /query endpoint
    rate_limit_login: str = "5/minute"  # Rate limit for /auth/login (brute force)
    rate_limit_enabled: bool = True  # Enable/disable rate limiting
    # Header carrying the real client IP when running behind a trusted proxy.
    # Left unset by default: reading a client-supplied header would let anyone
    # forge their rate-limit identity. Set it only in a deployment where the
    # proxy overwrites the header (on Fly: CLIENT_IP_HEADER=Fly-Client-IP).
    client_ip_header: str | None = None

    # Auth Configuration
    jwt_secret_key: SecretStr = SecretStr("")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440  # 24 hours
    admin_username: str = "admin"
    admin_password_hash: SecretStr = SecretStr("")  # bcrypt hash

    # Capability token granting read access to a single stored query.
    # Short-lived: it only has to outlive the session that asked the question.
    query_token_expire_minutes: int = 120

    @property
    def secure_cookies(self) -> bool:
        """Use secure cookies in production (requires HTTPS)."""
        return self.environment == "production"

    @model_validator(mode="after")
    def validate_required_secrets(self) -> "Settings":
        """Validate required secrets are configured properly."""
        # Validate JWT secret
        jwt_value = self.jwt_secret_key.get_secret_value()
        if not jwt_value or len(jwt_value) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must be set and at least 32 characters. "
                'Generate with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )

        # Validate Anthropic API key
        if not self.anthropic_api_key.get_secret_value():
            raise ValueError(
                "ANTHROPIC_API_KEY is required. "
                "Get your API key from https://console.anthropic.com/"
            )

        # Validate database URL (PostgreSQL/pgvector is the only vector store)
        if not self.database_url:
            raise ValueError(
                "DATABASE_URL is required (PostgreSQL with pgvector). "
                "For local development, run 'supabase start' and use the local URL."
            )

        # The chunker may pull a boundary back to start + chunk_size // 2 to land on a
        # sentence end; an overlap that large leaves the next start at or behind this one.
        if self.chunk_overlap >= self.chunk_size // 2:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be less than half of "
                f"CHUNK_SIZE ({self.chunk_size}), otherwise chunking cannot make "
                "reliable forward progress."
            )

        # Validate admin password hash
        if not self.admin_password_hash.get_secret_value():
            raise ValueError(
                "ADMIN_PASSWORD_HASH is required. "
                "Generate with: python -c \"import bcrypt; print(bcrypt.hashpw(b'password', bcrypt.gensalt(12)).decode())\""
            )

        return self
