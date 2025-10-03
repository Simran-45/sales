# main.py
import os
import re
import sqlite3
from typing import List, Optional, Dict, Any, Tuple
from dotenv import load_dotenv

load_dotenv()  # MUST be at the very top

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# -----------------------------
# LangGraph imports
# -----------------------------
try:
    from langgraph.graph import StateGraph, END
except ImportError:
    StateGraph = END = None
    print("LangGraph not installed. Install via `pip install langgraph`.")

# -----------------------------
# Config
# -----------------------------
DB_PATH = r"C:/Users/Simran.Gupta/OneDrive - Aionos/Documents/Sales/northwind_dummy.sqlite"
USE_LLM = os.getenv("USE_LLM", "false").lower() in ("1", "true", "yes")
LLM_VENDOR = os.getenv("LLM_VENDOR", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# -----------------------------
# Schema hint for LLM / LangGraph
# -----------------------------
SCHEMA_HINT = """
Tables:
- Orders(OrderID, CustomerID, OrderDate, ShipRegion)
- OrderDetails(OrderID, ProductID, UnitPrice, Quantity, Discount)
- Customers(CustomerID, CompanyName, Country, Region)
- Products(ProductID, ProductName, CategoryID)
- Categories(CategoryID, CategoryName)
"""

# -----------------------------
# Optional LLM client (Groq)
# -----------------------------
def llm_generate_sql(question: str, schema_hint: str) -> Optional[str]:
    if not USE_LLM or LLM_VENDOR != "groq":
        return None
    try:
        from groq import Groq
        if not GROQ_API_KEY:
            return None

        client = Groq(api_key=GROQ_API_KEY)
        prompt = f"""
You are a helpful data assistant. Translate the user's question into a single SQLite SQL query for the Northwind database.
Return only SQL. Use these tables/columns (SQLite Northwind):
{schema_hint}

Question: {question}
"""
        resp = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama3-70b-8192"),
            messages=[
                {"role": "system", "content": "Return only valid SQLite SQL. No prose."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        sql = resp.choices[0].message.content.strip().strip("```").replace("sql", "")
        return sql
    except Exception as e:
        print("LLM error:", e)
        return None

# -----------------------------
# FastAPI setup
# -----------------------------
app = FastAPI(title="Northwind Conversational Sales API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# DB helpers
# -----------------------------
def get_conn():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Northwind DB not found at {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def run_sql(sql: str, params: Tuple = ()) -> List[Dict[str, Any]]:
    try:
        with get_conn() as conn:
            cur = conn.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()]
        return rows
    except sqlite3.Error as e:
        raise HTTPException(status_code=400, detail=f"SQL error: {e}\nSQL:\n{sql}")

# -----------------------------
# Models
# -----------------------------
class AskRequest(BaseModel):
    query: str

class AskResponse(BaseModel):
    text: str
    chart: Optional[Dict[str, Any]] = None
    data: Optional[List[Dict[str, Any]]] = None

# -----------------------------
# StateGraph Nodes
# -----------------------------
def node_generate_sql(state):
    state["sql"] = llm_generate_sql(state["query"], SCHEMA_HINT)
    return state

def node_execute_sql(state):
    state["rows"] = run_sql(state["sql"])
    return state

def node_generate_response(state):
    rows = state.get("rows", [])
    if not rows:
        state.update({"text": "No data found.", "chart": None, "data": []})
        return state

    # Generate text summary
    if len(rows) == 1 and len(rows[0]) == 1:
        val = list(rows[0].values())[0]
        state["text"] = f"Result: {val:,}" if isinstance(val, (int, float)) else f"Result: {val}"
    else:
        state["text"] = f"Query executed successfully. {len(rows)} rows returned."

    # Chart generation
    chart = None
    if len(rows[0].keys()) >= 2:
        x_col, y_col = list(rows[0].keys())[:2]
        try:
            values = [float(r[y_col] or 0) for r in rows]
            labels = [str(r[x_col]) for r in rows]
            chart_type = (
                "line" if all(re.match(r"\d{4}-\d{2}", lab) for lab in labels)
                else "bar" if len(labels) <= 12
                else "pie"
            )
            chart = {"type": chart_type, "title": f"{y_col} by {x_col}", "categories": labels, "series": [{"name": y_col, "data": values}]}
        except:
            chart = None
    state["chart"] = chart
    state["data"] = rows
    return state

# -----------------------------
# Build StateGraph (fixed)
# -----------------------------
graph = None
if StateGraph and END:
    # FIX: LangGraph expects a dict for state_schema, not a list
    state_schema = {
        "query": None,
        "sql": None,
        "rows": None,
        "text": None,
        "chart": None,
        "data": None
    }
    graph = StateGraph(state_schema=state_schema)
    graph.add_node(node_generate_sql)
    graph.add_node(node_execute_sql)
    graph.add_node(node_generate_response, next_state=END)

# -----------------------------
# FastAPI Routes
# -----------------------------
@app.get("/health")
def health():
    try:
        _ = run_sql("SELECT 1 as ok;")
    except Exception as e:
        return {"status": "degraded", "detail": str(e)}
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if graph:
        result = graph.run({"query": req.query})
        return AskResponse(**result)
    else:
        # fallback single-node approach
        sql = llm_generate_sql(req.query, SCHEMA_HINT)
        if not sql:
            return AskResponse(text="I couldn't map your question.", chart=None, data=[])
        rows = run_sql(sql)
        state = {"query": req.query, "rows": rows}
        state = node_generate_response(state)
        return AskResponse(**state)

# -----------------------------
# Local dev entrypoint
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "7000")), reload=True)
