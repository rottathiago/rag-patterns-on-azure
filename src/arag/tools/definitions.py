"""
The tools the agent can call.

Design principles worth copying
-------------------------------
**Least privilege.** There is no `run_sql(query)` tool here, and that omission
is deliberate. Handing a model an arbitrary-SQL tool is convenient and is how
you end up with `DROP TABLE`, a full-table export, or a query that reads a
column the caller was never entitled to see. Instead each tool is a *named*
question — "rates for this product", "transactions in this window" — with
typed parameters bound server-side. The model chooses which question to ask; it
cannot compose a new one.

**Fail informatively, to the model.** A tool that finds nothing returns text
explaining what is available. The model reads that and retries correctly. A tool
that raises just ends the run.

**Return text, not objects.** Everything a tool returns goes into the model's
context as a string, so we format for a reader: short, labelled, unambiguous
units. Dumping raw JSON wastes tokens on punctuation and invites
misinterpretation.

**Say when to use it, and when not to.** The `description` is the only
information the model has when choosing. Ours name the alternative tool for
cases they do not cover, which measurably reduces wrong-tool calls.
"""

from __future__ import annotations

from arag import db
from arag.retrieval import hybrid
from arag.retrieval.base import SearchResult
from arag.telemetry import Usage
from arag.tools.calculator import CalculationError, format_result, safe_eval
from arag.tools.registry import tool

#: The agent's tools do not take a Usage object (the schema must stay simple for
#: the model), so embedding cost from `search_policies` accumulates here and the
#: agent loop folds it in afterwards.
TOOL_USAGE = Usage()

#: Populated by `search_policies` so the agent can report and cite its sources.
LAST_SOURCES: list[SearchResult] = []


def reset_tool_state() -> None:
    """Call at the start of every agent run."""
    global TOOL_USAGE
    TOOL_USAGE = Usage()
    LAST_SOURCES.clear()


# ═══════════════════════════════════════════════════════════════════════════
#  1. Unstructured retrieval
# ═══════════════════════════════════════════════════════════════════════════


@tool(
    description=(
        "Search Northwind Financial's policy and product documents for passages "
        "relevant to a natural-language query. Combines semantic and keyword "
        "search. Use this for anything expressed in prose: policies, eligibility "
        "rules, procedures, definitions, disclosures, and how a process works. "
        "Do NOT use this for current interest rates, fee amounts, or a customer's "
        "transactions — those live in tables; use query_rates, query_fees, or "
        "query_transactions instead, which are authoritative and up to date."
    ),
    params={
        "query": (
            "A focused search phrase describing the information you need. Prefer "
            "several narrow searches over one broad one."
        )
    },
)
def search_policies(query: str) -> str:
    results = hybrid.search(query, top_k=4, usage=TOOL_USAGE)
    if not results:
        return (
            f"No passages found for {query!r}. Try different wording, or a "
            "more general phrase. If several attempts return nothing, the topic "
            "is probably not covered by Northwind's documents."
        )

    LAST_SOURCES.extend(results)

    parts = []
    for result in results:
        title = result.metadata.get("title", result.doc_id)
        heading = f" — {result.heading}" if result.heading else ""
        parts.append(f"[{title}{heading}]\n{result.content}")
    return "\n\n---\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
#  2. Entity lookup
# ═══════════════════════════════════════════════════════════════════════════


@tool(
    description=(
        "Look up one Northwind Financial product by its exact product code (for "
        "example PLAT-RW-24, CD-60, CHK-EV) or by name. Returns the product's "
        "category, description, fees and balance requirements. Use this to "
        "confirm a product exists and get its precise attributes before quoting "
        "anything about it. Returns the list of valid codes if there is no match."
    ),
    params={"identifier": "An exact product code such as 'CD-60', or a product name."},
)
def get_product(identifier: str) -> str:
    identifier = identifier.strip()
    rows = db.query(
        """
        SELECT product_code, name, category, description, annual_fee,
               min_opening_deposit, min_balance, term_months, is_active
        FROM products
        WHERE upper(product_code) = upper(%(id)s)
           OR lower(name) LIKE lower(%(like)s)
        ORDER BY (upper(product_code) = upper(%(id)s)) DESC
        LIMIT 3
        """,
        {"id": identifier, "like": f"%{identifier}%"},
    )

    if not rows:
        available = db.query("SELECT product_code, name FROM products ORDER BY product_code")
        listing = ", ".join(f"{r['product_code']} ({r['name']})" for r in available)
        return f"No product matches {identifier!r}.\nValid products: {listing}"

    out = []
    for row in rows:
        lines = [
            f"{row['product_code']} — {row['name']} (category: {row['category']})",
            row["description"] or "",
        ]
        if row["annual_fee"] is not None:
            lines.append(f"Annual fee: ${row['annual_fee']}")
        if row["min_opening_deposit"] is not None:
            lines.append(f"Minimum opening deposit: ${row['min_opening_deposit']}")
        if row["min_balance"] is not None:
            lines.append(f"Minimum balance: ${row['min_balance']}")
        if row["term_months"] is not None:
            lines.append(f"Term: {row['term_months']} months")
        if not row["is_active"]:
            lines.append("NOTE: this product is no longer offered.")
        out.append("\n".join(line for line in lines if line))
    return "\n\n".join(out)


# ═══════════════════════════════════════════════════════════════════════════
#  3. Structured queries (parameterised — never free-form SQL)
# ═══════════════════════════════════════════════════════════════════════════


@tool(
    description=(
        "Get the interest rate or APR for a product from the rates table. This is "
        "the authoritative source for rates — always prefer it over any rate "
        "mentioned in a document, which may be out of date. Returns the CURRENT "
        "rate by default. Use compare_products if you need to weigh two products "
        "against each other."
    ),
    params={
        "product_code": "Exact product code, e.g. 'CD-60', 'PLAT-RW-24', 'MTG-30F'.",
        "include_history": (
            "Set true to also return previous rates for this product, which shows "
            "how the rate has moved over time. Usually false."
        ),
    },
)
def query_rates(product_code: str, include_history: bool = False) -> str:
    product_code = product_code.strip().upper()

    if include_history:
        rows = db.query(
            """
            SELECT product_code, term_months, apr, rate_type, effective_date, credit_tier
            FROM rates
            WHERE upper(product_code) = %(code)s
            ORDER BY effective_date DESC, credit_tier NULLS FIRST
            """,
            {"code": product_code},
        )
    else:
        # DISTINCT ON keeps only the newest row per (rate_type, credit_tier).
        #
        # This is the single most important line in the file. The rates table is
        # a time series: a naive `SELECT ... WHERE product_code = ...` returns
        # four years of rates and the model will happily quote whichever one it
        # reads first. Filtering to "current" belongs in the data layer, not in
        # a hopeful sentence in the prompt.
        rows = db.query(
            """
            SELECT DISTINCT ON (rate_type, credit_tier)
                   product_code, term_months, apr, rate_type, effective_date, credit_tier
            FROM rates
            WHERE upper(product_code) = %(code)s
              AND effective_date <= CURRENT_DATE
            ORDER BY rate_type, credit_tier, effective_date DESC
            """,
            {"code": product_code},
        )

    if not rows:
        codes = db.query("SELECT DISTINCT product_code FROM rates ORDER BY product_code")
        listing = ", ".join(r["product_code"] for r in codes)
        return f"No rates found for {product_code!r}. Products that have rates: {listing}"

    lines = [f"Rates for {product_code}" + (" (full history)" if include_history else " (current)")]
    for row in rows:
        bits = [f"  {row['apr']}% {row['rate_type']}"]
        if row["term_months"]:
            bits.append(f"term {row['term_months']} months")
        if row["credit_tier"]:
            bits.append(f"credit tier: {row['credit_tier']}")
        bits.append(f"effective {row['effective_date']}")
        lines.append(", ".join(bits))
    return "\n".join(lines)


@tool(
    description=(
        "Get fee amounts from the fee table. Filter by product code, by fee type "
        "(such as 'overdraft', 'nsf', 'wire_outbound_international', "
        "'monthly_maintenance', 'foreign_transaction'), or by both. This is the "
        "authoritative source for fee amounts. Pass null for a filter you do not "
        "want to apply."
    ),
    params={
        "product_code": "Exact product code, or null for all products.",
        "fee_type": "Fee type to filter on, or null for all fee types.",
    },
)
def query_fees(product_code: str | None = None, fee_type: str | None = None) -> str:
    # The `::text` casts are required, not cosmetic. In `WHERE %(code)s IS NULL`
    # Postgres has no column to infer the parameter's type from and raises
    # "could not determine data type of parameter". Casting resolves it. This
    # optional-filter idiom is far safer than concatenating WHERE clauses.
    rows = db.query(
        """
        SELECT product_code, fee_type, amount, unit, waiver_condition
        FROM fees
        WHERE (%(code)s::text IS NULL OR upper(product_code) = upper(%(code)s::text))
          AND (%(ftype)s::text IS NULL OR fee_type ILIKE '%%' || %(ftype)s::text || '%%')
        ORDER BY product_code, fee_type
        LIMIT 40
        """,
        {"code": product_code or None, "ftype": fee_type or None},
    )

    if not rows:
        types = db.query("SELECT DISTINCT fee_type FROM fees ORDER BY fee_type")
        listing = ", ".join(r["fee_type"] for r in types)
        return f"No fees matched those filters. Known fee types: {listing}"

    lines = []
    for row in rows:
        unit = {
            "per_item": "per item",
            "per_month": "per month",
            "per_occurrence": "per occurrence",
            "percent": "%",
        }.get(row["unit"], row["unit"])
        amount = f"{row['amount']}%" if row["unit"] == "percent" else f"${row['amount']} {unit}"
        line = f"  {row['product_code'] or 'ALL'} / {row['fee_type']}: {amount}"
        if row["waiver_condition"]:
            line += f" — waiver: {row['waiver_condition']}"
        lines.append(line)
    return "Fees:\n" + "\n".join(lines)


@tool(
    description=(
        "Query a customer's account transactions over a date range, optionally "
        "filtered by category ('fee', 'payroll', 'debit_purchase', 'ach_debit', "
        "'atm_withdrawal', 'wire_transfer'). Use this for questions about what a "
        "specific customer was actually charged or paid — for example how many "
        "overdraft fees they incurred. Returns individual transactions plus a "
        "total. Pass null for category to get everything."
    ),
    params={
        "customer_id": "Customer identifier, e.g. 'CUST-4471'.",
        "start_date": "Inclusive start date, YYYY-MM-DD.",
        "end_date": "Inclusive end date, YYYY-MM-DD.",
        "category": "Transaction category to filter on, or null for all.",
    },
)
def query_transactions(
    customer_id: str,
    start_date: str,
    end_date: str,
    category: str | None = None,
) -> str:
    # Dates arrive as strings from the model and are bound as parameters, so a
    # malformed one produces a clean Postgres cast error rather than anything
    # dangerous. We convert that into guidance the model can act on.
    try:
        rows = db.query(
            """
            SELECT transaction_id, posted_date, description, category,
                   amount, balance_after
            FROM transactions
            WHERE customer_id = %(cust)s
              AND posted_date BETWEEN %(start)s::date AND %(end)s::date
              AND (%(cat)s::text IS NULL OR category = %(cat)s::text)
            ORDER BY posted_date, transaction_id
            LIMIT 100
            """,
            {
                "cust": customer_id.strip(),
                "start": start_date.strip(),
                "end": end_date.strip(),
                "cat": category or None,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return f"Could not run that query: {exc}. Dates must be in YYYY-MM-DD format."

    if not rows:
        return (
            f"No transactions for {customer_id} between {start_date} and {end_date}"
            + (f" in category {category!r}" if category else "")
            + ". Check the customer id and the date range."
        )

    lines = [f"{len(rows)} transaction(s) for {customer_id}, {start_date} to {end_date}:"]
    total = 0.0
    for row in rows:
        total += float(row["amount"])
        lines.append(
            f"  {row['posted_date']}  {row['description'][:40]:<40} "
            f"{row['category']:<10} {float(row['amount']):>10,.2f}"
        )
    lines.append(f"  {'TOTAL':<52} {total:>10,.2f}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
#  4. Comparison — a multi-hop tool
# ═══════════════════════════════════════════════════════════════════════════


@tool(
    description=(
        "Compare two products side by side: their attributes and their current "
        "rates. Use this when the user asks which of two products is better, or "
        "asks about a difference between them. It is more reliable than calling "
        "query_rates twice because it guarantees both sides are as of the same "
        "date."
    ),
    params={
        "product_code_a": "Exact product code of the first product.",
        "product_code_b": "Exact product code of the second product.",
    },
)
def compare_products(product_code_a: str, product_code_b: str) -> str:
    codes = [product_code_a.strip().upper(), product_code_b.strip().upper()]

    products = db.query(
        """
        SELECT product_code, name, category, description, annual_fee,
               min_opening_deposit, min_balance, term_months
        FROM products
        WHERE upper(product_code) = ANY(%(codes)s)
        """,
        {"codes": codes},
    )
    found = {row["product_code"].upper() for row in products}
    missing = [c for c in codes if c not in found]
    if missing:
        available = db.query("SELECT product_code FROM products ORDER BY product_code")
        return (
            f"Unknown product code(s): {', '.join(missing)}. "
            f"Valid codes: {', '.join(r['product_code'] for r in available)}"
        )

    rates = db.query(
        """
        SELECT DISTINCT ON (product_code, rate_type, credit_tier)
               product_code, apr, rate_type, effective_date, credit_tier, term_months
        FROM rates
        WHERE upper(product_code) = ANY(%(codes)s)
          AND effective_date <= CURRENT_DATE
        ORDER BY product_code, rate_type, credit_tier, effective_date DESC
        """,
        {"codes": codes},
    )
    rates_by_code: dict[str, list[dict]] = {}
    for row in rates:
        rates_by_code.setdefault(row["product_code"].upper(), []).append(row)

    blocks = []
    for code in codes:
        product = next(p for p in products if p["product_code"].upper() == code)
        lines = [f"=== {product['product_code']} — {product['name']} ==="]
        if product["description"]:
            lines.append(product["description"])
        if product["term_months"]:
            lines.append(f"Term: {product['term_months']} months")
        if product["annual_fee"] is not None:
            lines.append(f"Annual fee: ${product['annual_fee']}")
        if product["min_opening_deposit"] is not None:
            lines.append(f"Minimum opening deposit: ${product['min_opening_deposit']}")
        for rate in rates_by_code.get(code, []):
            tier = f" ({rate['credit_tier']} tier)" if rate["credit_tier"] else ""
            lines.append(
                f"Current {rate['rate_type']}{tier}: {rate['apr']}% "
                f"(effective {rate['effective_date']})"
            )
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


# ═══════════════════════════════════════════════════════════════════════════
#  5. Arithmetic
# ═══════════════════════════════════════════════════════════════════════════


@tool(
    description=(
        "Evaluate an arithmetic expression. ALWAYS use this instead of doing "
        "mental arithmetic — you are not reliable at calculation and the answer "
        "must be exact. Supports + - * / % ** and parentheses. "
        "Examples: '25000 * 0.0415 * 5' for simple interest, "
        "'25000 * (1 + 0.0415) ** 5 - 25000' for compound interest, "
        "'35 * 3' to total three fees."
    ),
    params={
        "expression": (
            "A pure arithmetic expression. Numbers and operators only — no "
            "variables, units, currency symbols or function names."
        )
    },
)
def calculate(expression: str) -> str:
    try:
        return format_result(expression, safe_eval(expression))
    except CalculationError as exc:
        # Returned, not raised: the model reads this and fixes its expression.
        return f"Could not calculate {expression!r}: {exc}"
