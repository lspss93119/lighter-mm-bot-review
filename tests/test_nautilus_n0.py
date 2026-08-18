from __future__ import annotations

import ast
import asyncio
import importlib
import importlib.util
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("nautilus_trader")

from nautilus_trader.core import UUID4
from nautilus_trader.model import (
    AccountId,
    BookOrder,
    BookType,
    ClientOrderId,
    ContingencyType,
    InstrumentId,
    LimitOrder,
    OrderAccepted,
    OrderBook,
    OrderSide,
    OrderStatus,
    OrderType,
    OwnBookOrder,
    OwnOrderBook,
    Price,
    Quantity,
    StrategyId,
    TimeInForce,
    TraderId,
    VenueOrderId,
)


def n0_module():
    return importlib.import_module("lighter_pmm.nautilus_n0")


INSTRUMENT_ID = InstrumentId.from_str("ETH-PERP.LIGHTER")
TRADER_ID = TraderId.from_str("N0-TESTER")
DEFAULT_STRATEGY_ID = StrategyId.from_str("MM-STRATEGY")
DEFAULT_ACCOUNT_ID = AccountId("LIGHTER-1")


def make_public_book(
    *,
    bids: tuple[tuple[str, str], ...] = (("1900", "10"),),
    asks: tuple[tuple[str, str], ...] = (("1901", "10"),),
) -> OrderBook:
    book = OrderBook(INSTRUMENT_ID, BookType.L2_MBP)
    sequence = 1
    for side, levels in ((OrderSide.BUY, bids), (OrderSide.SELL, asks)):
        for price, size in levels:
            book.add(
                BookOrder(
                    side=side,
                    price=Price.from_str(price),
                    size=Quantity.from_str(size),
                    order_id=sequence,
                ),
                0,
                sequence,
                sequence,
            )
            sequence += 1
    return book


def make_own_book(
    *,
    price: str = "1900",
    size: str = "4",
    side: OrderSide = OrderSide.BUY,
    status: OrderStatus = OrderStatus.ACCEPTED,
    ts_accepted: int = 100,
) -> OwnOrderBook:
    own_book = OwnOrderBook(INSTRUMENT_ID)
    own_book.add(
        OwnBookOrder(
            trader_id=TRADER_ID,
            client_order_id=ClientOrderId("N0-OWN-1"),
            side=side,
            price=Price.from_str(price),
            size=Quantity.from_str(size),
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
            status=status,
            ts_last=ts_accepted,
            ts_accepted=ts_accepted,
            ts_submitted=ts_accepted,
            ts_init=ts_accepted,
            venue_order_id=VenueOrderId("VENUE-1"),
        ),
    )
    return own_book


class FakeQualificationCache:
    def __init__(
        self,
        *,
        public_book: OrderBook | None = None,
        own_book: OwnOrderBook | None = None,
    ) -> None:
        self.public_book = public_book or make_public_book()
        self.own_book = own_book or OwnOrderBook(INSTRUMENT_ID)
        self.open_order_count = 1
        self.inflight_order_count = 2
        self.open_position_count = 3

    def instrument(self, _instrument_id: InstrumentId) -> object:
        return object()

    def order_book(self, _instrument_id: InstrumentId) -> OrderBook:
        return self.public_book

    def own_order_book(self, _instrument_id: InstrumentId) -> OwnOrderBook:
        return self.own_book

    def account(self, _account_id: AccountId) -> object:
        return object()

    def orders_open_count(self, **_kwargs: Any) -> int:
        return self.open_order_count

    def orders_inflight_count(self, **_kwargs: Any) -> int:
        return self.inflight_order_count

    def positions_open_count(self, **_kwargs: Any) -> int:
        return self.open_position_count

    def apply_live_update(self) -> None:
        self.public_book.add(
            BookOrder(
                side=OrderSide.BUY,
                price=Price.from_str("1899"),
                size=Quantity.from_str("2"),
                order_id=99,
            ),
            0,
            99,
            99,
        )
        self.open_order_count = 4
        self.inflight_order_count = 5
        self.open_position_count = 6


class FakeQualificationNode:
    def __init__(
        self,
        *,
        cache: FakeQualificationCache | None = None,
        emit_live_update: bool,
    ) -> None:
        self.cache = cache or FakeQualificationCache()
        self.emit_live_update = emit_live_update
        self.is_running = False
        self.stop_calls = 0
        self.disposed = False

    async def run_async(self) -> None:
        await asyncio.sleep(0.002)
        self.is_running = True
        if self.emit_live_update:
            await asyncio.sleep(0.01)
            self.cache.apply_live_update()

    def stop(self) -> None:
        self.stop_calls += 1
        self.is_running = False

    def dispose(self) -> None:
        self.disposed = True


class FakeSlowStartingNode(FakeQualificationNode):
    async def run_async(self) -> None:
        await asyncio.sleep(0.02)


def effective_bids(
    own_book: OwnOrderBook,
    *,
    accepted_buffer_ns: int = 0,
    ts_now: int | None = None,
) -> dict[Decimal, Decimal]:
    policy = n0_module().EffectiveBookPolicy(accepted_buffer_ns=accepted_buffer_ns)
    return policy.view(make_public_book(), own_book, ts_now=ts_now).bids_to_dict()


def test_confirmed_own_book_entry_is_subtracted_from_public_bid() -> None:
    assert effective_bids(make_own_book()) == {Decimal("1900"): Decimal("6")}


def test_submitted_own_liquidity_is_not_subtracted() -> None:
    own_book = make_own_book(status=OrderStatus.SUBMITTED)
    assert effective_bids(own_book) == {Decimal("1900"): Decimal("10")}


def test_pending_cancel_own_liquidity_remains_subtracted() -> None:
    own_book = make_own_book(status=OrderStatus.PENDING_CANCEL)
    assert effective_bids(own_book) == {Decimal("1900"): Decimal("6")}


def test_pending_update_own_liquidity_remains_subtracted() -> None:
    own_book = make_own_book(status=OrderStatus.PENDING_UPDATE)
    assert effective_bids(own_book) == {Decimal("1900"): Decimal("6")}


def test_partially_filled_order_subtracts_remaining_leaves_quantity() -> None:
    own_book = make_own_book(status=OrderStatus.PARTIALLY_FILLED, size="3")
    assert effective_bids(own_book) == {Decimal("1900"): Decimal("7")}


def test_accepted_buffer_hides_new_order_until_old_enough() -> None:
    own_book = make_own_book(ts_accepted=100)
    assert effective_bids(own_book, accepted_buffer_ns=50, ts_now=149) == {
        Decimal("1900"): Decimal("10"),
    }
    assert effective_bids(own_book, accepted_buffer_ns=50, ts_now=150) == {
        Decimal("1900"): Decimal("6"),
    }


def test_inspect_cache_uses_current_unix_time_not_stale_book_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    public_book = make_public_book(bids=(("1900", "4"),))
    own_book = make_own_book(size="4", ts_accepted=100)
    cache = FakeQualificationCache(public_book=public_book, own_book=own_book)
    node = FakeQualificationNode(cache=cache, emit_live_update=False)
    node.is_running = True
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
        accepted_buffer_ns=50,
    )
    monkeypatch.setattr(n0_module(), "time_ns", lambda: 150)

    snapshot = n0_module().inspect_cache(node, config)

    assert public_book.ts_last < 150
    assert not snapshot.effective_bbo_available


def test_cache_account_does_not_imply_private_or_reconciliation_readiness() -> None:
    node = FakeQualificationNode(emit_live_update=False)
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )

    snapshot = n0_module().inspect_cache(node, config)

    assert node.cache.account(DEFAULT_ACCOUNT_ID) is not None
    assert not snapshot.node_running
    assert not snapshot.private_streams_ready
    assert not snapshot.startup_reconciliation


def test_initial_book_presence_alone_is_not_live_l2_update_evidence() -> None:
    node = FakeQualificationNode(emit_live_update=False)
    node.is_running = True
    baseline = node.cache.public_book.update_count
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )

    snapshot = n0_module().inspect_cache(
        node,
        config,
        initial_book_update_count=baseline,
    )

    assert snapshot.initial_public_book_ready
    assert snapshot.initial_book_update_count == baseline
    assert snapshot.final_book_update_count == baseline
    assert not snapshot.public_l2_live_update_seen


def test_later_book_update_count_satisfies_live_l2_update_gate() -> None:
    node = FakeQualificationNode(emit_live_update=False)
    node.is_running = True
    baseline = node.cache.public_book.update_count
    node.cache.apply_live_update()
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )

    snapshot = n0_module().inspect_cache(
        node,
        config,
        initial_book_update_count=baseline,
    )

    assert snapshot.initial_book_update_count == baseline
    assert snapshot.final_book_update_count > baseline
    assert snapshot.public_l2_live_update_seen


def test_own_liquidity_can_remove_the_best_bid_level() -> None:
    public_book = make_public_book(bids=(("1900", "4"), ("1899", "7")))
    own_book = make_own_book(size="4")
    policy = n0_module().EffectiveBookPolicy()
    view = policy.view(public_book, own_book)
    assert view.best_bid_price() == Price.from_str("1899")
    assert view.best_bid_size() == Quantity.from_str("7")


def test_own_liquidity_is_subtracted_from_the_best_ask_too() -> None:
    own_book = make_own_book(price="1901", size="10", side=OrderSide.SELL)
    policy = n0_module().EffectiveBookPolicy()
    view = policy.view(make_public_book(), own_book)
    assert view.best_ask_price() is None


def make_managed_order(
    *,
    strategy_id: StrategyId = DEFAULT_STRATEGY_ID,
    instrument_id: InstrumentId = INSTRUMENT_ID,
    tag: str | None = "MM-FAMILY",
) -> LimitOrder:
    order = LimitOrder(
        trader_id=TRADER_ID,
        strategy_id=strategy_id,
        instrument_id=instrument_id,
        client_order_id=ClientOrderId("N0-LIMIT-1"),
        order_side=OrderSide.BUY,
        quantity=Quantity.from_str("1"),
        price=Price.from_str("1900"),
        time_in_force=TimeInForce.GTC,
        post_only=True,
        reduce_only=False,
        quote_quantity=False,
        init_id=UUID4(),
        ts_init=100,
        contingency_type=ContingencyType.NO_CONTINGENCY,
        tags=[] if tag is None else [tag],
    )
    order.apply(
        OrderAccepted(
            trader_id=TRADER_ID,
            strategy_id=strategy_id,
            instrument_id=instrument_id,
            client_order_id=ClientOrderId("N0-LIMIT-1"),
            venue_order_id=VenueOrderId("VENUE-1"),
            account_id=AccountId("LIGHTER-1"),
            event_id=UUID4(),
            ts_event=101,
            ts_init=101,
            reconciliation=False,
        ),
    )
    return order


def make_context(
    *,
    strategy_id: StrategyId = DEFAULT_STRATEGY_ID,
    instrument_id: InstrumentId = INSTRUMENT_ID,
    account_id: AccountId = DEFAULT_ACCOUNT_ID,
    tag: str = "MM-FAMILY",
) -> Any:
    return n0_module().ManagedOrderContext(
        strategy_id=strategy_id,
        instrument_id=instrument_id,
        account_id=account_id,
        tag=tag,
    )


def test_managed_order_guard_accepts_matching_context() -> None:
    assert n0_module().ManagedOrderGuard.is_managed(make_managed_order(), make_context())


def test_managed_order_guard_rejects_wrong_strategy() -> None:
    order = make_managed_order()
    context = make_context(strategy_id=StrategyId.from_str("OTHER-STRATEGY"))
    assert not n0_module().ManagedOrderGuard.is_managed(order, context)


def test_managed_order_guard_rejects_wrong_instrument() -> None:
    order = make_managed_order()
    context = make_context(instrument_id=InstrumentId.from_str("BTC-PERP.LIGHTER"))
    assert not n0_module().ManagedOrderGuard.is_managed(order, context)


def test_managed_order_guard_rejects_wrong_account() -> None:
    order = make_managed_order()
    context = make_context(account_id=AccountId("LIGHTER-2"))
    assert not n0_module().ManagedOrderGuard.is_managed(order, context)


def test_managed_order_guard_rejects_missing_or_wrong_tag() -> None:
    assert not n0_module().ManagedOrderGuard.is_managed(
        make_managed_order(tag=None),
        make_context(),
    )
    assert not n0_module().ManagedOrderGuard.is_managed(
        make_managed_order(tag="OTHER-FAMILY"),
        make_context(),
    )


def test_external_order_is_not_managed() -> None:
    external = make_managed_order(
        strategy_id=StrategyId.from_str("EXTERNAL-ORDER"),
        tag=None,
    )
    assert not n0_module().ManagedOrderGuard.is_managed(external, make_context())


def test_n0_qualification_path_has_no_order_command_api_calls() -> None:
    source_path = Path(n0_module().__file__ or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    called_names = {
        call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and isinstance(call.func, (ast.Attribute, ast.Name))
    }
    forbidden_order_command_calls = {
        "create_order",
        "create_market_order",
        "place_order",
        "submit_order",
        "submit_order_list",
        "modify_order",
        "cancel_order",
        "cancel_all_orders",
        "send_tx",
        "send_tx_batch",
    }

    assert called_names.isdisjoint(forbidden_order_command_calls)
    assert "add_strategy" not in called_names


def test_n0_module_exists() -> None:
    assert importlib.util.find_spec("lighter_pmm.nautilus_n0") is not None


def test_maker_only_api_key_confirmation_defaults_fail_closed() -> None:
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )

    assert not config.maker_only_api_key_confirmed


def test_maker_only_api_key_confirmation_rejects_non_boolean_values() -> None:
    with pytest.raises(ValueError, match="maker_only_api_key_confirmed must be a boolean"):
        n0_module().NautilusLighterN0Config(
            trader_id="N0-TESTER",
            account_id="LIGHTER-1",
            instrument_id="ETH-PERP.LIGHTER",
            maker_only_api_key_confirmed="yes",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("environment", ("mainnet", "testnet"))
def test_read_only_node_refuses_unconfirmed_maker_only_key(environment: str) -> None:
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
        lighter_environment=environment,
    )

    with pytest.raises(
        n0_module().MakerOnlyApiKeyConfirmationRequired,
        match=r"maker-only.*ApproveIntegrator",
    ):
        n0_module().build_read_only_node(config)


@pytest.mark.asyncio
async def test_read_only_qualification_refuses_unconfirmed_maker_only_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )

    def unexpected_builder(_config: Any) -> Any:
        pytest.fail("node construction must not occur before the maker-only arm gate")

    monkeypatch.setattr(n0_module(), "build_read_only_node", unexpected_builder)

    with pytest.raises(
        n0_module().MakerOnlyApiKeyConfirmationRequired,
        match=r"maker-only.*ApproveIntegrator",
    ):
        await n0_module().run_read_only_qualification(config)


@pytest.mark.asyncio
async def test_qualification_waits_for_running_and_subsequent_book_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = FakeQualificationNode(emit_live_update=True)
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
        maker_only_api_key_confirmed=True,
    )
    monkeypatch.setattr(n0_module(), "build_read_only_node", lambda _config: node)

    snapshot = await n0_module().run_read_only_qualification(
        config,
        timeout_seconds=0.1,
        poll_interval_seconds=0.001,
    )

    assert snapshot.node_running
    assert snapshot.private_streams_ready
    assert snapshot.startup_reconciliation
    assert snapshot.public_l2_live_update_seen
    assert snapshot.initial_book_update_count < snapshot.final_book_update_count
    assert snapshot.pre_open_order_count == 1
    assert snapshot.post_open_order_count == 4
    assert snapshot.pre_inflight_order_count == 2
    assert snapshot.post_inflight_order_count == 5
    assert snapshot.pre_position_count == 3
    assert snapshot.post_position_count == 6
    assert snapshot.clean_shutdown
    assert node.stop_calls == 1
    assert node.disposed


@pytest.mark.asyncio
async def test_qualification_does_not_treat_initial_book_as_live_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = FakeQualificationNode(emit_live_update=False)
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
        maker_only_api_key_confirmed=True,
    )
    monkeypatch.setattr(n0_module(), "build_read_only_node", lambda _config: node)

    snapshot = await n0_module().run_read_only_qualification(
        config,
        timeout_seconds=0.02,
        poll_interval_seconds=0.001,
    )

    assert snapshot.node_running
    assert snapshot.initial_public_book_ready
    assert not snapshot.public_l2_live_update_seen
    assert snapshot.initial_book_update_count == snapshot.final_book_update_count
    assert snapshot.clean_shutdown


@pytest.mark.asyncio
async def test_qualification_stops_node_when_timeout_occurs_before_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = FakeSlowStartingNode(emit_live_update=False)
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
        maker_only_api_key_confirmed=True,
    )
    monkeypatch.setattr(n0_module(), "build_read_only_node", lambda _config: node)

    snapshot = await n0_module().run_read_only_qualification(
        config,
        timeout_seconds=0.001,
        poll_interval_seconds=0.001,
    )

    assert not snapshot.node_running
    assert snapshot.clean_shutdown
    assert node.stop_calls == 1
    assert node.disposed


def test_confirmed_maker_only_key_permits_read_only_node_construction() -> None:
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
        maker_only_api_key_confirmed=True,
    )
    node = n0_module().build_read_only_node(config)
    try:
        assert not node.is_running
    finally:
        node.dispose()


def test_n0_exec_engine_config_enables_own_books_and_reconciliation() -> None:
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )
    exec_config = n0_module()._read_only_exec_engine_config(config)
    assert exec_config.manage_own_order_books
    assert exec_config.reconciliation


def test_qualification_snapshot_has_no_uninstrumented_attempt_counters() -> None:
    node = FakeQualificationNode(emit_live_update=False)
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
    )

    snapshot = n0_module().inspect_cache(node, config)

    assert not hasattr(snapshot, "counters")
    assert not hasattr(n0_module(), "ReadOnlyCounters")


def test_n0_dependency_uses_approved_nautilus_commit() -> None:
    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    assert "a6c463a19b528248ef76249e0ebbb93d0ba78660" in pyproject
