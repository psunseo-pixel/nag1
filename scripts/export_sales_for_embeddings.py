import os
import json
from datetime import datetime

import pymysql


def env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None:
        raise ValueError(f"Missing required env var: {name}")
    return value


def connect_mysql():
    return pymysql.connect(
        host=env("MYSQL_HOST"),
        port=int(env("MYSQL_PORT", "3306")),
        user=env("MYSQL_USER"),
        password=env("MYSQL_PASSWORD"),
        database=env("MYSQL_DB"),
        connect_timeout=10,
        read_timeout=120,
        write_timeout=120,
        cursorclass=pymysql.cursors.DictCursor,
        ssl_disabled=True,
    )


def load_watermark(path: str) -> str:
    if not os.path.exists(path):
        return "1970-01-01 00:00:00"
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
        return raw or "1970-01-01 00:00:00"


def save_watermark(path: str, value: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(value)


def fetch_orders(conn, watermark: str, limit: int):
    sql = """
    WITH order_item_agg AS (
      SELECT
        soi.order_id,
        COUNT(*) AS line_count,
        SUM(COALESCE(soi.quantity_ordered, 0)) AS qty_ordered,
        SUM(COALESCE(soi.quantity_shipped, 0)) AS qty_shipped,
        SUM(COALESCE(soi.subtotal, 0)) AS item_subtotal,
        GROUP_CONCAT(
          CONCAT(
            COALESCE(soi.seller_sku, 'n/a'), ' | ',
            LEFT(COALESCE(soi.name, ''), 80), ' | qty=', COALESCE(soi.quantity_ordered, 0),
            ' | status=', COALESCE(soi.item_status, 'n/a')
          )
          ORDER BY soi.id SEPARATOR ' || '
        ) AS items_preview
      FROM sales_order_item soi
      GROUP BY soi.order_id
    ),
    return_agg AS (
      SELECT
        sr.order_num,
        COUNT(*) AS return_count,
        SUM(COALESCE(sr.return_quantity, 0)) AS return_qty,
        SUM(COALESCE(sr.refunded_amount, 0)) AS refunded_amount,
        MAX(sr.return_request_date) AS latest_return_request_date
      FROM sales_return sr
      GROUP BY sr.order_num
    )
    SELECT
      so.id,
      so.order_num,
      so.merchant_order_id,
      so.order_status,
      so.fulfillment_channel,
      so.sales_channel,
      so.region_code,
      so.seller,
      so.marketplace_id,
      so.currency,
      so.purchase_date,
      so.last_updated_date,
      so.item_price,
      so.item_tax,
      so.shipping_price,
      so.shipping_tax,
      so.subtotal,
      COALESCE(oia.line_count, 0) AS line_count,
      COALESCE(oia.qty_ordered, 0) AS qty_ordered,
      COALESCE(oia.qty_shipped, 0) AS qty_shipped,
      COALESCE(oia.item_subtotal, 0) AS item_subtotal,
      oia.items_preview,
      COALESCE(ra.return_count, 0) AS return_count,
      COALESCE(ra.return_qty, 0) AS return_qty,
      COALESCE(ra.refunded_amount, 0) AS refunded_amount,
      ra.latest_return_request_date
    FROM sales_order so
    LEFT JOIN order_item_agg oia ON oia.order_id = so.id
    LEFT JOIN return_agg ra ON ra.order_num = so.order_num
    WHERE so.last_updated_date > %s
    ORDER BY so.last_updated_date ASC
    LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (watermark, limit))
        return cur.fetchall()


def build_document(r: dict) -> str:
    items_preview = (r.get("items_preview") or "").strip()
    if len(items_preview) > 1400:
        items_preview = items_preview[:1400] + "..."

    return (
        f"Order {r.get('order_num') or 'n/a'} ({r.get('merchant_order_id') or 'n/a'}) "
        f"from seller {r.get('seller') or 'n/a'} on marketplace {r.get('marketplace_id') or 'n/a'}. "
        f"Status={r.get('order_status') or 'n/a'}, fulfillment={r.get('fulfillment_channel') or 'n/a'}, "
        f"sales_channel={r.get('sales_channel') or 'n/a'}, region={r.get('region_code') or 'n/a'}. "
        f"Currency={r.get('currency') or 'n/a'}, purchase_date={r.get('purchase_date')}, "
        f"last_updated_date={r.get('last_updated_date')}. "
        f"Totals: subtotal={r.get('subtotal')}, item_price={r.get('item_price')}, item_tax={r.get('item_tax')}, "
        f"shipping_price={r.get('shipping_price')}, shipping_tax={r.get('shipping_tax')}. "
        f"Items: line_count={r.get('line_count')}, qty_ordered={r.get('qty_ordered')}, qty_shipped={r.get('qty_shipped')}, "
        f"item_subtotal={r.get('item_subtotal')}. "
        f"Returns: return_count={r.get('return_count')}, return_qty={r.get('return_qty')}, "
        f"refunded_amount={r.get('refunded_amount')}, latest_return_request_date={r.get('latest_return_request_date')}. "
        f"Item preview: {items_preview if items_preview else 'none'}"
    )


def normalize_datetime(value):
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return value


def main():
    out_path = os.getenv("OUTPUT_JSONL", "output/sales_orders_for_embedding.jsonl")
    watermark_path = os.getenv("WATERMARK_FILE", "output/sales_orders.watermark")
    batch_limit = int(os.getenv("BATCH_LIMIT", "20000"))

    watermark = load_watermark(watermark_path)
    conn = connect_mysql()
    try:
        rows = fetch_orders(conn, watermark, batch_limit)
    finally:
        conn.close()

    if not rows:
        print(f"No rows found after watermark {watermark}")
        return

    latest = watermark
    written = 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with open(out_path, "a", encoding="utf-8") as f:
        for r in rows:
            lud = normalize_datetime(r.get("last_updated_date"))
            if lud and lud > latest:
                latest = lud

            metadata = {
                "source": "ifd-erp.sales_order",
                "order_id": r.get("id"),
                "order_num": r.get("order_num"),
                "merchant_order_id": r.get("merchant_order_id"),
                "seller": r.get("seller"),
                "marketplace_id": r.get("marketplace_id"),
                "order_status": r.get("order_status"),
                "currency": r.get("currency"),
                "purchase_date": normalize_datetime(r.get("purchase_date")),
                "last_updated_date": lud,
                "return_count": r.get("return_count"),
                "refunded_amount": float(r.get("refunded_amount") or 0),
            }

            payload = {
                "id": f"sales_order:{r.get('id')}",
                "text": build_document(r),
                "metadata": metadata,
            }
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
            written += 1

    save_watermark(watermark_path, latest)
    print(f"Wrote {written} records to {out_path}")
    print(f"Watermark advanced from {watermark} to {latest}")


if __name__ == "__main__":
    main()
