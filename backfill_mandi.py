import argparse
from mandi_scheduler import (
    backfill_agmarknet_history,
    get_mandi_conn,
    get_mandi_stats,
    init_mandi_history_db,
    sync_mandi_snapshot,
)


def print_recent_rows(limit: int = 10) -> None:
    init_mandi_history_db()
    with get_mandi_conn() as conn:
        rows = conn.execute(
            """
            SELECT arrival_date, state, district, market, commodity, min_price, modal_price, max_price
            FROM mandi_prices
            ORDER BY arrival_date DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    for r in rows:
        print(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync & backfill AGMARKNET prices into SQLite.")
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--max-records", type=int, default=4000)
    parser.add_argument("--state", type=str, default="")
    parser.add_argument("--commodity", type=str, default="")
    args = parser.parse_args()

    daily_res = sync_mandi_snapshot(max_records=2000, state=args.state, commodity=args.commodity)
    print("Daily sync:", daily_res)

    hist_res = backfill_agmarknet_history(
        days=args.days,
        max_records=args.max_records,
        state=args.state,
        commodity=args.commodity,
    )
    print("Historical backfill:", hist_res)
    print("Recent rows:")
    print_recent_rows(10)
    print("DB coverage after run:", get_mandi_stats())


if __name__ == "__main__":
    main()