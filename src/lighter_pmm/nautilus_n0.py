"""Read-only NautilusTrader qualification helpers for Lighter.

This module deliberately contains only a thin integration boundary. Nautilus
owns Lighter transport, authentication, execution state, reconciliation, and
cache maintenance. The application layer contributes the Effective Book policy
and the future managed-order ownership predicate.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from decimal import Decimal
from time import monotonic
from typing import Any, Final, cast

_SUBTRACTABLE_ORDER_STATUS_NAMES: Final[frozenset[str]] = frozenset(
    {
        "ACCEPTED",
        "PENDING_CANCEL",
        "PARTIALLY_FILLED",
        "PENDING_UPDATE",
    },
)


def _subtractable_order_statuses() -> set[Any]:
    """Resolve the exact pinned Nautilus status enum at call time."""

    from nautilus_trader.model import OrderStatus  # type: ignore[import-not-found]

    return {getattr(OrderStatus, name) for name in _SUBTRACTABLE_ORDER_STATUS_NAMES}


def _as_decimal(value: Any | None) -> Decimal | None:
    if value is None:
        return None
    return cast(Decimal, value.as_decimal())


@dataclass(frozen=True, slots=True)
class EffectiveBBO:
    """Best bid/ask values from a Nautilus filtered order-book view."""

    bid_price: Decimal | None
    bid_size: Decimal | None
    ask_price: Decimal | None
    ask_size: Decimal | None


@dataclass(frozen=True, slots=True)
class EffectiveBookPolicy:
    """Policy for selecting confirmed own liquidity to subtract from L2.

    The subtraction and price-level aggregation are delegated to Nautilus
    ``OrderBook.filtered_view``. ``accepted_buffer_ns`` is intentionally
    explicit and configurable; N0 does not claim it is a production-calibrated
    value.
    """

    accepted_buffer_ns: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.accepted_buffer_ns, bool) or self.accepted_buffer_ns < 0:
            raise ValueError("accepted_buffer_ns must be a non-negative integer")

    def view(
        self,
        public_book: Any,
        own_book: Any | None,
        *,
        depth: int | None = None,
        ts_now: int | None = None,
    ) -> Any:
        """Return Nautilus' filtered view with the N0 own-order policy."""

        if self.accepted_buffer_ns > 0 and ts_now is None:
            raise ValueError("ts_now is required when accepted_buffer_ns is positive")
        return public_book.filtered_view(
            own_book=own_book,
            depth=depth,
            status=_subtractable_order_statuses(),
            accepted_buffer_ns=self.accepted_buffer_ns,
            ts_now=ts_now,
        )

    def bbo(
        self,
        public_book: Any,
        own_book: Any | None,
        *,
        ts_now: int | None = None,
    ) -> EffectiveBBO:
        """Return Decimal BBO values from the delegated Nautilus view."""

        view = self.view(public_book, own_book, ts_now=ts_now)
        return EffectiveBBO(
            bid_price=_as_decimal(view.best_bid_price()),
            bid_size=_as_decimal(view.best_bid_size()),
            ask_price=_as_decimal(view.best_ask_price()),
            ask_size=_as_decimal(view.best_ask_size()),
        )


@dataclass(frozen=True, slots=True)
class ManagedOrderContext:
    """All evidence required before a later strategy command may target an order."""

    strategy_id: Any
    instrument_id: Any
    account_id: Any
    tag: str

    def __post_init__(self) -> None:
        if not self.tag.strip():
            raise ValueError("managed-order tag must not be empty")


class ManagedOrderGuard:
    """Pure ownership predicate; it never submits, modifies, or cancels orders."""

    @staticmethod
    def is_managed(order: Any, expected: ManagedOrderContext) -> bool:
        if getattr(order, "strategy_id", None) != expected.strategy_id:
            return False
        if getattr(order, "instrument_id", None) != expected.instrument_id:
            return False

        account_id = getattr(order, "account_id", None)
        if account_id is None or account_id != expected.account_id:
            return False

        tags = getattr(order, "tags", None)
        return tags is not None and expected.tag in tags


@dataclass(frozen=True, slots=True)
class NautilusLighterN0Config:
    """Explicit non-secret inputs for constructing an isolated N0 live node."""

    trader_id: str
    account_id: str
    instrument_id: str
    lighter_environment: str = "mainnet"
    node_name: str = "LIGHTER-N0-QUALIFICATION-001"
    reconciliation_lookback_mins: int = 60
    accepted_buffer_ns: int = 0

    def __post_init__(self) -> None:
        for name in ("trader_id", "account_id", "instrument_id", "node_name"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be empty")
        if self.lighter_environment not in {"mainnet", "testnet"}:
            raise ValueError("lighter_environment must be mainnet or testnet")
        if self.reconciliation_lookback_mins <= 0:
            raise ValueError("reconciliation_lookback_mins must be positive")
        if isinstance(self.accepted_buffer_ns, bool) or self.accepted_buffer_ns < 0:
            raise ValueError("accepted_buffer_ns must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ReadOnlyCounters:
    """Counters for the N0 path; no command path increments them."""

    create_attempts: int = 0
    modify_attempts: int = 0
    cancel_attempts: int = 0
    cancel_all_attempts: int = 0
    signed_trading_tx_attempts: int = 0


@dataclass(frozen=True, slots=True)
class ReadOnlyQualificationSnapshot:
    """Sanitized cache/readiness evidence returned by the optional smoke."""

    instrument_ready: bool
    public_l2_ready: bool
    private_account_ready: bool
    positions_ready: bool
    startup_reconciliation: bool
    order_book_available: bool
    own_order_book_available: bool
    open_orders_available: bool
    inflight_orders_available: bool
    effective_bbo_available: bool
    node_running: bool
    clean_shutdown: bool = False
    counters: ReadOnlyCounters = field(default_factory=ReadOnlyCounters)


def _read_only_exec_engine_config(config: NautilusLighterN0Config) -> Any:
    """Create the exact Nautilus execution-engine settings required by N0."""

    from nautilus_trader.config import LiveExecEngineConfig  # type: ignore[import-not-found]
    from nautilus_trader.model import InstrumentId

    instrument_id = InstrumentId.from_str(config.instrument_id)
    return LiveExecEngineConfig(
        manage_own_order_books=True,
        reconciliation_lookback_mins=config.reconciliation_lookback_mins,
        reconciliation_instrument_ids=[str(instrument_id)],
    )


def build_read_only_node(config: NautilusLighterN0Config) -> Any:
    """Build, but do not run, a Nautilus Lighter qualification node.

    The node has a data tester actor solely to request public book data. It has
    no strategy or execution command producer. The execution client is present
    so Nautilus can own private account streams and startup reconciliation; the
    caller must explicitly invoke ``run_read_only_qualification`` to connect.
    """

    from nautilus_trader.adapters.lighter import (  # type: ignore[import-not-found]
        LIGHTER,
        LighterDataClientConfig,
        LighterDataClientFactory,
        LighterEnvironment,
        LighterExecClientConfig,
        LighterExecutionClientFactory,
    )
    from nautilus_trader.common import Environment  # type: ignore[import-not-found]
    from nautilus_trader.live import LiveNode as LiveNodeType  # type: ignore[import-not-found]
    from nautilus_trader.model import AccountId, ClientId, InstrumentId, TraderId
    from nautilus_trader.testkit import DataTesterConfig  # type: ignore[import-not-found]

    lighter_environment = getattr(LighterEnvironment, config.lighter_environment.upper())
    trader_id = TraderId.from_str(config.trader_id)
    account_id = AccountId.from_str(config.account_id)
    instrument_id = InstrumentId.from_str(config.instrument_id)

    builder = (
        LiveNodeType.builder(config.node_name, trader_id, Environment.LIVE)
        .with_reconciliation(True)
        .with_exec_engine_config(_read_only_exec_engine_config(config))
        .add_data_client(
            None,
            LighterDataClientFactory(),
            LighterDataClientConfig(environment=lighter_environment),
        )
        .add_exec_client(
            None,
            LighterExecutionClientFactory(),
            LighterExecClientConfig(
                trader_id=trader_id,
                account_id=account_id,
                environment=lighter_environment,
            ),
        )
    )
    node: LiveNodeType = builder.build()
    node.add_builtin_actor(
        "DataTester",
        DataTesterConfig(
            client_id=ClientId.from_str(LIGHTER),
            instrument_ids=[instrument_id],
            subscribe_book_deltas=True,
            subscribe_instrument=True,
            request_instruments=True,
            request_book_snapshot=True,
            manage_book=True,
            log_data=False,
            log_events=False,
            log_commands=False,
        ),
    )
    return node


def inspect_cache(
    node: Any,
    config: NautilusLighterN0Config,
    *,
    clean_shutdown: bool = False,
    startup_reconciliation: bool = False,
) -> ReadOnlyQualificationSnapshot:
    """Read sanitized readiness state from Nautilus Cache without side effects."""

    from nautilus_trader.model import AccountId, InstrumentId

    instrument_id = InstrumentId.from_str(config.instrument_id)
    account_id = AccountId.from_str(config.account_id)
    cache = node.cache
    instrument_ready = cache.instrument(instrument_id) is not None
    order_book = cache.order_book(instrument_id)
    own_order_book = cache.own_order_book(instrument_id)
    account = cache.account(account_id)
    positions = cache.positions(instrument_id=instrument_id, account_id=account_id)
    open_orders = cache.orders_open(instrument_id=instrument_id, account_id=account_id)
    inflight_orders = cache.orders_inflight(
        instrument_id=instrument_id,
        account_id=account_id,
    )
    positions_ready = account is not None and positions is not None
    node_running = bool(getattr(node, "is_running", False))
    effective_bbo_available = False
    if order_book is not None:
        bbo = EffectiveBookPolicy(config.accepted_buffer_ns).bbo(
            order_book,
            own_order_book,
            ts_now=None if config.accepted_buffer_ns == 0 else order_book.ts_last,
        )
        effective_bbo_available = bbo.bid_price is not None and bbo.ask_price is not None

    return ReadOnlyQualificationSnapshot(
        instrument_ready=instrument_ready,
        public_l2_ready=order_book is not None,
        private_account_ready=account is not None,
        positions_ready=positions_ready,
        order_book_available=order_book is not None,
        own_order_book_available=own_order_book is not None,
        open_orders_available=open_orders is not None,
        inflight_orders_available=inflight_orders is not None,
        effective_bbo_available=effective_bbo_available,
        node_running=node_running,
        clean_shutdown=clean_shutdown,
        startup_reconciliation=startup_reconciliation or node_running,
    )


async def run_read_only_qualification(
    config: NautilusLighterN0Config,
    *,
    timeout_seconds: float = 60.0,
    poll_interval_seconds: float = 0.25,
) -> ReadOnlyQualificationSnapshot:
    """Run the explicitly requested read-only node lifecycle and stop cleanly."""

    if timeout_seconds <= 0 or poll_interval_seconds <= 0:
        raise ValueError("qualification timeouts must be positive")

    node = build_read_only_node(config)
    run_task = asyncio.create_task(node.run_async())
    latest = inspect_cache(node, config)
    deadline = monotonic() + timeout_seconds
    run_error: BaseException | None = None
    try:
        while monotonic() < deadline and not (
            latest.instrument_ready
            and latest.public_l2_ready
            and latest.private_account_ready
            and latest.order_book_available
            and latest.own_order_book_available
        ):
            await asyncio.sleep(poll_interval_seconds)
            latest = inspect_cache(node, config)
    finally:
        if getattr(node, "is_running", False):
            node.stop()
        try:
            await asyncio.wait_for(run_task, timeout=10.0)
        except BaseException as exc:
            run_error = exc
        finally:
            node.dispose()

    if run_error is not None:
        raise RuntimeError("Nautilus read-only qualification lifecycle failed") from None
    return replace(latest, clean_shutdown=True)
