"""Deploy settings that production availability depends on.

Fly's proxy stops routing to a machine whose service check fails. When the
check pointed at /health, which reads from PostgreSQL, a paused free-tier
database failed the check and took the whole API offline, /live included:
the frontend saw timeouts instead of error responses it could explain. The
service check must only ask whether the process is up.
"""

import tomllib
from pathlib import Path

FLY_TOML = Path(__file__).resolve().parents[1] / "fly.toml"


def _service_check_paths() -> list[str]:
    config = tomllib.loads(FLY_TOML.read_text())
    return [check["path"] for check in config["http_service"]["checks"]]


def test_fly_service_check_does_not_touch_the_database():
    assert _service_check_paths() == ["/live"]


def test_the_atlas_and_numba_caches_survive_a_restart():
    """Only the mounted volume outlives a restart or deploy.

    With the Atlas cache on the image's own disk, every new process rebuilt
    the Atlas from nothing, and visitors waited for it: 212 s after the
    2026-12-07 deploy. numba's JIT cache belongs there too, or every boot
    recompiles UMAP before the server can start.
    """
    config = tomllib.loads(FLY_TOML.read_text())
    volume = config["mounts"]["destination"].rstrip("/") + "/"

    assert config["env"]["SQLITE_DB_PATH"].startswith(volume)
    assert config["env"]["NUMBA_CACHE_DIR"].startswith(volume)
