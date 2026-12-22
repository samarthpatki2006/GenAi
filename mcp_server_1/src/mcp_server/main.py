import os
import sqlite3
from fastmcp import FastMCP # type: ignore
from datetime import date, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), "expenses.db")
CATEGORIES_PATH = os.path.join(os.path.dirname(__file__), "categories.json")

mcp = FastMCP("ExpenseTracker")


def init_db():
  with sqlite3.connect(DB_PATH) as c:
    c.execute("""
      CREATE TABLE IF NOT EXISTS expenses (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          date DATE NOT NULL,
          amount REAL NOT NULL,
          category TEXT NOT NULL,
          subcategory TEXT DEFAULT '',
          note TEXT DEFAULT ''
      )
    """)


init_db()


@mcp.tool()
def add_expense(date: str, amount: float, category: str,subcategory: str = "", note: str = ""):
  """Create a new expense in the database."""

  with sqlite3.connect(DB_PATH) as c:
    cur = c.execute(
      """INSERT INTO expenses
      (date, amount, category, subcategory, note)
      VALUES (?, ?, ?, ?, ?)""",
      (date, amount, category, subcategory, note)
    )

  return {"status": "ok", "id": cur.lastrowid}


@mcp.tool()
def list_expenses():
  """List all expenses from the database."""

  with sqlite3.connect(DB_PATH) as c:
    cur = c.execute("""
        SELECT id, date, amount, category, subcategory, note
        FROM expenses
        ORDER BY date DESC, id DESC
    """)

    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


@mcp.tool()
def list_expenses_date(start_date: str, end_date: str):
  """List expenses within an inclusive date range."""
  with sqlite3.connect(DB_PATH) as c:
    cur = c.execute("""
        SELECT id, date, amount, category, subcategory, note
        FROM expenses
        WHERE date BETWEEN ? AND ?
        ORDER BY date ASC, id ASC
    """, (start_date, end_date))

    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


@mcp.tool()
def summarize(start_date: str, end_date: str, category: str = ""):
  """Summarize expenses by category within an inclusive date range."""

  with sqlite3.connect(DB_PATH) as c:
    cur = c.execute("""
        SELECT category, SUM(amount) AS total_amount
        FROM expenses
        WHERE date BETWEEN ? AND ?
        AND (? = '' OR category = ?)
        GROUP BY category
        ORDER BY total_amount DESC
    """, (start_date, end_date, category, category))

    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


@mcp.tool()
def delete_all_expenses():
  """Delete ALL expenses from the database."""

  with sqlite3.connect(DB_PATH) as c:
    cur = c.execute("DELETE FROM expenses")
    deleted_count = cur.rowcount

  return {
      "status": "ok",
      "deleted_count": deleted_count,
      "message": "All expenses deleted successfully."
  }


@mcp.tool()
def delete_expenses_before_current_month():
  """Delete all expenses up to the last day of the previous month."""

  today = date.today()

  # First day of the current month
  first_day_current_month = today.replace(day=1)

  # Last day of the previous month
  last_day_previous_month = first_day_current_month - timedelta(days=1)

  with sqlite3.connect(DB_PATH) as c:
    cur = c.execute(
        "DELETE FROM expenses WHERE date <= ?",
        (last_day_previous_month.isoformat(),)
    )

    deleted_count = cur.rowcount

  return {
    "status": "ok",
    "deleted_count": deleted_count,
    "deleted_until": last_day_previous_month.isoformat(),
    "message": f"Expenses up to {last_day_previous_month} deleted successfully."
  }


@mcp.resource("expense://categories", mime_type="application/json")
def categories():
  # Read fresh each time so you can edit the file without restarting
  with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
    return f.read()

  
def main():
  mcp.run()

if __name__ == "__main__":
  main()
