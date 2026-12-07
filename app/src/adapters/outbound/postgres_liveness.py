"""Hand out only pooled connections that still answer.

A pooled connection can die without the pool noticing. The case that prompted
this: the Fly machine suspends when idle and freezes the pool's sockets with
it. After a long enough pause the database side has dropped them, so on resume
the first query went into a socket nothing answers. asyncpg then waited out the
full command timeout, the reset on release waited again, and the request hung
for about a minute before failing.

asyncpg's idle timer cannot catch this: it never closes the pool's minimum
connections, and the suspend freezes its timers along with everything else.
So every checkout is pinged first, with a timeout far shorter than a query's
(the idea behind SQLAlchemy's pool_pre_ping). The cost is one round trip per
checkout.

A database that is merely slow to answer looks the same as a dead one, so a
stall longer than the ping timeout also recycles the pool. That costs at most
one reconnect per pooled connection, which this deployment's small pools
absorb; a ping timeout well above the normal round trip keeps it rare.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg

logger = logging.getLogger(__name__)

# How a connection that is gone shows up on the client: no answer in time, a
# closed or reset socket, or the server's own notice that it ended the session.
_DEAD_CONNECTION_ERRORS = (
    TimeoutError,
    OSError,
    asyncpg.InterfaceError,
    asyncpg.PostgresError,
)


async def _answers(conn: asyncpg.Connection, ping_timeout: float) -> bool:
    """Whether the connection completes a trivial query within the timeout."""
    try:
        await conn.fetchval("SELECT 1", timeout=ping_timeout)
    except _DEAD_CONNECTION_ERRORS as exc:
        logger.warning(
            "A pooled database connection did not answer a liveness check (%s: %s); "
            "replacing it and expiring the rest of the pool",
            type(exc).__name__,
            exc,
        )
        return False
    return True


@asynccontextmanager
async def acquire_live_connection(
    pool: asyncpg.Pool, *, ping_timeout: float, acquire_timeout: float
) -> AsyncIterator[asyncpg.Connection]:
    """Check out a connection from `pool`, replacing it if it does not answer.

    A connection that fails the ping is terminated, not closed: a polite close
    would wait on the same dead socket. The rest of the pool is expired as
    well, because whatever killed one idle connection has usually killed them
    all. The replacement is opened fresh, so it is not pinged again; if the
    database itself is unreachable, opening it fails and that error reaches
    the caller.

    `acquire_timeout` bounds each wait for a connection, including opening a
    new one, so an exhausted pool fails the request instead of hanging it.

    Errors raised by the caller's own queries pass through untouched and are
    never retried.
    """
    async with pool.acquire(timeout=acquire_timeout) as conn:
        try:
            alive = await _answers(conn, ping_timeout)
        except BaseException:
            # Interrupted mid-ping, typically cancelled because the client went
            # away. The connection's state is unknown, and handing it back
            # politely could wait out the command timeout on a dead socket.
            conn.terminate()
            raise
        if alive:
            yield conn
            return
        conn.terminate()

    await pool.expire_connections()
    async with pool.acquire(timeout=acquire_timeout) as conn:
        yield conn
