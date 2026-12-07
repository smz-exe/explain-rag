"""Tests for replacing pooled connections that no longer answer.

Production runs on a Fly machine that suspends when idle. The pool's sockets
are frozen with it, and after a long enough pause the far end has forgotten
them: on resume the first query was written into a dead socket and hung for
the full command timeout (then the reset on release hung again), so the
first visitor after a quiet hour waited about a minute for an error.

Every checkout is now pinged with a short timeout. A connection that does not
answer is dropped, and because a suspend stales every pooled connection at
once, the rest of the pool is expired too.
"""

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest

from src.adapters.outbound.postgres_liveness import acquire_live_connection
from src.adapters.outbound.postgres_query_storage import PostgresQueryStorage
from src.adapters.outbound.postgres_vector_store import PostgresVectorStore

PING_TIMEOUT = 0.5
ACQUIRE_TIMEOUT = 7.0


class FakeConnection:
    """Stands in for a pooled asyncpg connection; only the ping is scripted."""

    def __init__(self, name: str, ping_error: BaseException | None = None):
        self.name = name
        self.ping_error = ping_error
        self.pings: list[float | None] = []
        self.terminated = False

    async def fetchval(self, query: str, *, timeout: float | None = None):
        self.pings.append(timeout)
        if self.ping_error is not None:
            raise self.ping_error
        return 1

    def terminate(self) -> None:
        self.terminated = True


class FakePool:
    """Hands out scripted checkouts in order and records expiries.

    A checkout is a connection, or an exception that acquiring raises.
    """

    def __init__(self, *checkouts: FakeConnection | BaseException):
        self._checkouts = list(checkouts)
        self.handed_out: list[FakeConnection] = []
        self.acquire_timeouts: list[float | None] = []
        self.expired = 0

    def acquire(self, *, timeout: float | None = None):
        checkout = self._checkouts.pop(0)
        self.acquire_timeouts.append(timeout)

        @asynccontextmanager
        async def acquired():
            if isinstance(checkout, BaseException):
                raise checkout
            self.handed_out.append(checkout)
            yield checkout

        return acquired()

    async def expire_connections(self) -> None:
        self.expired += 1


def _checkout(pool: FakePool):
    return acquire_live_connection(pool, ping_timeout=PING_TIMEOUT, acquire_timeout=ACQUIRE_TIMEOUT)


class TestAcquireLiveConnection:
    """The checkout logic, with the pool and connections faked."""

    async def test_a_connection_that_answers_is_used_as_is(self):
        live = FakeConnection("live")
        pool = FakePool(live)

        async with _checkout(pool) as conn:
            assert conn is live

        assert live.pings == [PING_TIMEOUT]
        assert not live.terminated
        assert pool.expired == 0
        assert pool.acquire_timeouts == [ACQUIRE_TIMEOUT], "an exhausted pool must not hang"

    @pytest.mark.parametrize(
        "ping_error",
        [
            pytest.param(TimeoutError(), id="no answer"),
            pytest.param(asyncpg.ConnectionDoesNotExistError("closed"), id="closed"),
            pytest.param(ConnectionResetError(), id="reset"),
            pytest.param(asyncpg.AdminShutdownError("shutdown"), id="server dropped it"),
        ],
    )
    async def test_a_dead_connection_is_replaced(self, ping_error, caplog):
        dead = FakeConnection("dead", ping_error=ping_error)
        fresh = FakeConnection("fresh")
        pool = FakePool(dead, fresh)

        with caplog.at_level(logging.WARNING):
            async with _checkout(pool) as conn:
                assert conn is fresh

        assert dead.terminated, "a dead socket must be aborted, not closed politely"
        assert pool.expired == 1, "the rest of the pool was frozen with it"
        assert fresh.pings == [], "a connection opened after the expiry needs no ping"
        assert pool.acquire_timeouts == [ACQUIRE_TIMEOUT, ACQUIRE_TIMEOUT]
        assert "did not answer" in caplog.text

    async def test_a_ping_interrupted_by_cancellation_drops_the_connection(self):
        # A client that disconnects mid-ping cancels the request. Handing the
        # connection back politely could wait out the command timeout on a
        # dead socket, so it is terminated and the cancellation goes on.
        interrupted = FakeConnection("interrupted", ping_error=asyncio.CancelledError())
        pool = FakePool(interrupted)

        with pytest.raises(asyncio.CancelledError):
            async with _checkout(pool):
                pytest.fail("no connection should have been handed out")

        assert interrupted.terminated
        assert pool.expired == 0, "a cancellation says nothing about the other connections"

    async def test_an_error_from_the_callers_own_query_is_not_retried(self):
        live = FakeConnection("live")
        pool = FakePool(live)

        with pytest.raises(asyncpg.UniqueViolationError):
            async with _checkout(pool):
                raise asyncpg.UniqueViolationError("duplicate key")

        assert pool.handed_out == [live]
        assert pool.expired == 0
        assert not live.terminated

    async def test_a_failure_to_replace_it_reaches_the_caller(self):
        dead = FakeConnection("dead", ping_error=TimeoutError())
        pool = FakePool(dead, ConnectionRefusedError("database is down"))

        with pytest.raises(ConnectionRefusedError):
            async with _checkout(pool):
                pytest.fail("no connection should have been handed out")

        assert dead.terminated


OUTBOUND_ADAPTERS = Path(__file__).resolve().parents[1] / "src" / "adapters" / "outbound"
BARE_CHECKOUT = re.compile(r"pool\.acquire\(")


def test_every_adapter_checkout_goes_through_the_liveness_check():
    """A bare pool.acquire() hands out connections a suspend may have killed."""
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(OUTBOUND_ADAPTERS.glob("*.py"))
        if path.name != "postgres_liveness.py"
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if BARE_CHECKOUT.search(line)
    ]

    assert not offenders, f"check out through acquire_live_connection instead: {offenders}"


# The relay tests need a real server; they follow the same rule as
# test_postgres_adapters.py and only run against the local test database.
DATABASE_URL = os.environ.get("DATABASE_URL", "")
needs_database = pytest.mark.skipif(
    not DATABASE_URL or "127.0.0.1:54322" not in DATABASE_URL,
    reason="Requires local Supabase database (DATABASE_URL not set or not local)",
)


class FreezableRelay:
    """A TCP relay between the adapters and Postgres that can go silent.

    freeze() stops relaying on every connection open at that moment, without
    closing either side: the client still sees an open socket that never
    answers, which is what a pooled connection looks like after the machine
    resumes. Connections opened later relay normally, as new sockets do after
    a resume.
    """

    def __init__(self, host: str, port: int):
        self._target = (host, port)
        self._links: list[dict] = []
        self._writers: list[asyncio.StreamWriter] = []
        self._handlers: set[asyncio.Task] = set()
        self._server: asyncio.Server | None = None

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        return self._server.sockets[0].getsockname()[1]

    def freeze(self) -> None:
        for link in self._links:
            link["frozen"] = True

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        for writer in self._writers:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
        await asyncio.gather(*self._handlers, return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()

    async def _accept(self, client_reader, client_writer) -> None:
        self._handlers.add(asyncio.current_task())
        upstream_reader, upstream_writer = await asyncio.open_connection(*self._target)
        link = {"frozen": False}
        self._links.append(link)
        self._writers += [client_writer, upstream_writer]
        await asyncio.gather(
            self._pipe(client_reader, upstream_writer, link),
            self._pipe(upstream_reader, client_writer, link),
            return_exceptions=True,
        )

    @staticmethod
    async def _pipe(reader, writer, link) -> None:
        while data := await reader.read(65536):
            if link["frozen"]:
                continue  # swallowed, as by a NAT that forgot the flow
            writer.write(data)
            await writer.drain()
        writer.close()


def _via(relay_port: int) -> str:
    """DATABASE_URL with the host and port swapped for the relay's."""
    parts = urlsplit(DATABASE_URL)
    credentials = parts.netloc.rpartition("@")[0]
    return urlunsplit(parts._replace(netloc=f"{credentials}@127.0.0.1:{relay_port}"))


def _vector_store_read(url: str):
    adapter = PostgresVectorStore(url)
    return adapter, adapter.get_stats


def _query_storage_read(url: str):
    adapter = PostgresQueryStorage(url)
    return adapter, adapter.count


# Well under the 30 s command timeout a frozen socket used to wait out.
RECOVERY_BUDGET = 5.0
CONCURRENT_READS = 4


@needs_database
@pytest.mark.parametrize(
    "make_read",
    [
        pytest.param(_vector_store_read, id="vector store"),
        pytest.param(_query_storage_read, id="query storage"),
    ],
)
async def test_the_first_read_after_a_freeze_gets_a_working_connection(make_read):
    target = urlsplit(DATABASE_URL)
    relay = FreezableRelay(target.hostname, target.port)
    adapter, read = make_read(_via(await relay.start()))
    try:
        before = await read()
        relay.freeze()

        after = await asyncio.wait_for(read(), timeout=RECOVERY_BUDGET)

        assert after == before
    finally:
        # The relay goes first: a polite close on a frozen socket would wait
        # out the command timeout.
        await relay.close()
        await adapter.close()


@needs_database
@pytest.mark.parametrize(
    "make_read",
    [
        pytest.param(_vector_store_read, id="vector store"),
        pytest.param(_query_storage_read, id="query storage"),
    ],
)
async def test_concurrent_reads_after_a_freeze_all_recover(make_read):
    # Several visitors at once right after a resume: each draws a different
    # frozen connection, and each expiry renews the pool under the others.
    target = urlsplit(DATABASE_URL)
    relay = FreezableRelay(target.hostname, target.port)
    adapter, read = make_read(_via(await relay.start()))
    try:
        # Open several pooled connections so the freeze catches more than one.
        before = await asyncio.gather(*(read() for _ in range(CONCURRENT_READS)))
        relay.freeze()

        after = await asyncio.wait_for(
            asyncio.gather(*(read() for _ in range(CONCURRENT_READS))),
            timeout=RECOVERY_BUDGET,
        )

        assert after == before
    finally:
        await relay.close()
        await adapter.close()
