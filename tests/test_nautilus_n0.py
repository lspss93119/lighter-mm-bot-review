from __future__ import annotations

import importlib
import importlib.util
import inspect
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


def effective_bids(
    own_book: OwnOrderBook,
    *,
    accepted_buffer_ns: int = 0,
    ts_now: int | None = None,
) -> dict[Decimal, Decimal]:
    policy = n0_module().EffectiveBookPolicy(accepted_buffer_ns=accepted_buffer_ns)
    return policy.view(make_public_book(), own_book, ts_now=ts_now).bids_to_dict()


def test_accepted_own_liquidity_is_subtracted_from_public_bid() -> None:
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


def test_own_liquidity_can_remove_the_best_bid_level() -> None:
    public_book = make_public_book(bids=(("1900", "4"), ("1899", "7")))
    own_book = make_own_book(size="4")
    policy = n0_module().EffectiveBookPolicy()
    view = policy.view(public_book, own_book)
    assert view.best_bid_price() == Price.from_str("1899")
    assert view.best_bid_size() == Quantity.from_str("7")


def test_external_account_order_is_still_effective_book_liquidity() -> None:
    external_order = make_managed_order(
        strategy_id=StrategyId.from_str("EXTERNAL-ORDER"),
        tag=None,
    )
    assert not n0_module().ManagedOrderGuard.is_managed(external_order, make_context())
    external_book = make_own_book()
    assert effective_bids(external_book) == {Decimal("1900"): Decimal("6")}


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


def test_n0_qualification_path_has_no_cancel_all_command() -> None:
    source = inspect.getsource(n0_module())
    assert "cancel_all_orders" not in source
    forbidden_write_or_transport_symbols = (
        "create_order",
        "modify_order",
        "cancel_order",
        "send_tx",
        "next_nonce",
        "SignerClient",
        "websockets",
        "aiohttp",
    )
    assert not any(symbol in source for symbol in forbidden_write_or_transport_symbols)


def test_n0_module_exists() -> None:
    assert importlib.util.find_spec("lighter_pmm.nautilus_n0") is not None


def test_read_only_node_builds_with_own_order_books_enabled() -> None:
    config = n0_module().NautilusLighterN0Config(
        trader_id="N0-TESTER",
        account_id="LIGHTER-1",
        instrument_id="ETH-PERP.LIGHTER",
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


def test_n0_dependency_uses_approved_nautilus_commit() -> None:
    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    assert "a6c463a19b528248ef76249e0ebbb93d0ba78660" in pyproject
