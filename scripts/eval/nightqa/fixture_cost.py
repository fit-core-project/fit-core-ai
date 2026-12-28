"""Isolated SQLite subset of the V22/V23 dispatch contract for offline QA only."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import text

from .budget import RATES


def utc():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def setup(engine):
    if engine.dialect.name != "sqlite":
        raise ValueError("requires disposable SQLite")
    with engine.begin() as con:
        con.exec_driver_sql("""CREATE TABLE ai_budget_cycles (
            cycle_id TEXT PRIMARY KEY, starts_at TIMESTAMP, expires_at TIMESTAMP)""")
        con.exec_driver_sql("""CREATE TABLE ai_budget_reservations (
            reservation_id TEXT PRIMARY KEY, cycle_id TEXT, created_at TIMESTAMP,
            status TEXT, pool TEXT, feature TEXT, model TEXT, max_input INTEGER,
            max_output INTEGER, input_price_micro INTEGER, output_price_micro INTEGER,
            reserved_micro INTEGER, FOREIGN KEY(cycle_id) REFERENCES ai_budget_cycles(cycle_id))""")
        con.exec_driver_sql("""CREATE TABLE ai_dispatch_claims (
            reservation_id TEXT PRIMARY KEY REFERENCES ai_budget_reservations(reservation_id))""")
        now = utc()
        con.execute(
            text("INSERT INTO ai_budget_cycles VALUES ('qa', :start, :end)"),
            dict(start=now - timedelta(days=1), end=now + timedelta(days=1)),
        )


def fund(engine, rid, feature, model, pin, pout, /, **changes):
    """Insert one synthetic, pre-funded hold. Never import application DB settings."""
    if engine.dialect.name != "sqlite":
        raise ValueError("requires disposable SQLite")
    a, b = (price * 10_000 for price in RATES[model])
    args = dict(
        reservation_id=rid,
        cycle_id="qa",
        created_at=utc(),
        status="HELD",
        pool="MEMBER",
        feature=feature.upper(),
        model=model,
        max_input=pin,
        max_output=pout,
        input_price_micro=a,
        output_price_micro=b,
        reserved_micro=(pin * a + pout * b + 999_999) // 1_000_000,
    )
    args.update(changes)
    with engine.begin() as con:
        con.execute(
            text("""INSERT INTO ai_budget_reservations VALUES (
            :reservation_id, :cycle_id, :created_at, :status, :pool, :feature,
            :model, :max_input, :max_output, :input_price_micro,
            :output_price_micro, :reserved_micro)"""),
            args,
        )
