"""Read-only NautilusTrader qualification helpers for Lighter.

This module deliberately contains only a thin integration boundary. Nautilus
owns Lighter transport, authentication, execution state, reconciliation, and
cache maintenance. The application layer contributes the Effective Book policy
and the future managed-order ownership predicate.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from decimal import Decimal
from time import monotonic, time_ns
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


class MakerOnlyApiKeyConfirmationRequired(RuntimeError):
    """Raised before N0 can construct an execution-capable live node."""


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
    maker_only_api_key_confirmed: bool = False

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
        if not isinstance(self.maker_only_api_key_confirmed, bool):
            raise ValueError("maker_only_api_key_confirmed must be a boolean")


def _require_maker_only_api_key_confirmation(config: NautilusLighterN0Config) -> None:
    if not config.maker_only_api_key_confirmed:
        raise MakerOnlyApiKeyConfirmationRequired(
            "N0 live execution qualification requires an operator-confirmed maker-only API key "
            "because Nautilus Lighter execution startup can auto-submit ApproveIntegrator for a "
            "non-maker-only key"
        )


@dataclass(frozen=True, slots=True)
class AccountStateCounts:
    """Sanitized account/instrument counts captured from Nautilus Cache."""

    open_order_count: int
    inflight_order_count: int
    open_position_count: int


@dataclass(frozen=True, slots=True)
class ReadOnlyQualificationSnapshot:
    """Sanitized cache/readiness evidence returned by the optional smoke."""

    instrument_ready: bool
    initial_public_book_ready: bool
    public_l2_live_update_seen: bool
    private_streams_ready: bool
    startup_reconciliation: bool
    order_book_available: bool
    own_order_book_available: bool
    effective_bbo_available: bool
    node_running: bool
    initial_book_update_count: int | None
    final_book_update_count: int | None
    pre_open_order_count: int | None
    post_open_order_count: int | None
    pre_inflight_order_count: int | None
    post_inflight_order_count: int | None
    pre_position_count: int | None
    post_position_count: int | None
    clean_shutdown: bool = False


def _account_state_counts(
    cache: Any,
    instrument_id: Any,
    account_id: Any,
) -> AccountStateCounts:
    return AccountStateCounts(
        open_order_count=int(
            cache.orders_open_count(
                instrument_id=instrument_id,
                account_id=account_id,
            )
        ),
        inflight_order_count=int(
            cache.orders_inflight_count(
                instrument_id=instrument_id,
                account_id=account_id,
            )
        ),
        open_position_count=int(
            cache.positions_open_count(
                instrument_id=instrument_id,
                account_id=account_id,
            )
        ),
    )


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

    _require_maker_only_api_key_confirmation(config)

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
    initial_book_update_count: int | None = None,
    pre_account_counts: AccountStateCounts | None = None,
    clean_shutdown: bool = False,
) -> ReadOnlyQualificationSnapshot:
    """Read sanitized readiness state from Nautilus Cache without side effects."""

    from nautilus_trader.model import AccountId, InstrumentId

    instrument_id = InstrumentId.from_str(config.instrument_id)
    account_id = AccountId.from_str(config.account_id)
    cache = node.cache
    instrument_ready = cache.instrument(instrument_id) is not None
    order_book = cache.order_book(instrument_id)
    own_order_book = cache.own_order_book(instrument_id)
    node_running = bool(getattr(node, "is_running", False))
    final_book_update_count = int(order_book.update_count) if order_book is not None else None
    initial_public_book_ready = bool(
        order_book is not None
        and order_book.best_bid_price() is not None
        and order_book.best_ask_price() is not None
    )
    public_l2_live_update_seen = bool(
        node_running
        and initial_book_update_count is not None
        and final_book_update_count is not None
        and final_book_update_count > initial_book_update_count
    )
    effective_bbo_available = False
    if order_book is not None:
        bbo = EffectiveBookPolicy(config.accepted_buffer_ns).bbo(
            order_book,
            own_order_book,
            ts_now=None if config.accepted_buffer_ns == 0 else time_ns(),
        )
        effective_bbo_available = bbo.bid_price is not None and bbo.ask_price is not None

    post_account_counts = (
        _account_state_counts(cache, instrument_id, account_id)
        if pre_account_counts is not None
        else None
    )

    return ReadOnlyQualificationSnapshot(
        instrument_ready=instrument_ready,
        initial_public_book_ready=initial_public_book_ready,
        public_l2_live_update_seen=public_l2_live_update_seen,
        private_streams_ready=node_running,
        startup_reconciliation=node_running,
        order_book_available=order_book is not None,
        own_order_book_available=own_order_book is not None,
        effective_bbo_available=effective_bbo_available,
        node_running=node_running,
        initial_book_update_count=initial_book_update_count,
        final_book_update_count=final_book_update_count,
        pre_open_order_count=(
            pre_account_counts.open_order_count if pre_account_counts is not None else None
        ),
        post_open_order_count=(
            post_account_counts.open_order_count if post_account_counts is not None else None
        ),
        pre_inflight_order_count=(
            pre_account_counts.inflight_order_count if pre_account_counts is not None else None
        ),
        post_inflight_order_count=(
            post_account_counts.inflight_order_count if post_account_counts is not None else None
        ),
        pre_position_count=(
            pre_account_counts.open_position_count if pre_account_counts is not None else None
        ),
        post_position_count=(
            post_account_counts.open_position_count if post_account_counts is not None else None
        ),
        clean_shutdown=clean_shutdown,
    )


def _qualification_ready(snapshot: ReadOnlyQualificationSnapshot) -> bool:
    return bool(
        snapshot.node_running
        and snapshot.private_streams_ready
        and snapshot.startup_reconciliation
        and snapshot.instrument_ready
        and snapshot.initial_public_book_ready
        and snapshot.public_l2_live_update_seen
        and snapshot.order_book_available
        and snapshot.own_order_book_available
        and snapshot.effective_bbo_available
        and snapshot.pre_open_order_count is not None
        and snapshot.post_open_order_count is not None
        and snapshot.pre_inflight_order_count is not None
        and snapshot.post_inflight_order_count is not None
        and snapshot.pre_position_count is not None
        and snapshot.post_position_count is not None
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

    _require_maker_only_api_key_confirmation(config)
    node = build_read_only_node(config)
    run_task = asyncio.create_task(node.run_async())
    initial_book_update_count: int | None = None
    pre_account_counts: AccountStateCounts | None = None
    latest = inspect_cache(node, config)
    deadline = monotonic() + timeout_seconds
    run_error: BaseException | None = None
    try:
        while monotonic() < deadline:
            latest = inspect_cache(
                node,
                config,
                initial_book_update_count=initial_book_update_count,
                pre_account_counts=pre_account_counts,
            )
            if latest.node_running:
                if pre_account_counts is None:
                    from nautilus_trader.model import AccountId, InstrumentId

                    pre_account_counts = _account_state_counts(
                        node.cache,
                        InstrumentId.from_str(config.instrument_id),
                        AccountId.from_str(config.account_id),
                    )
                if initial_book_update_count is None and latest.initial_public_book_ready:
                    initial_book_update_count = latest.final_book_update_count
                latest = inspect_cache(
                    node,
                    config,
                    initial_book_update_count=initial_book_update_count,
                    pre_account_counts=pre_account_counts,
                )
                if _qualification_ready(latest):
                    break
            await asyncio.sleep(poll_interval_seconds)
    finally:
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
