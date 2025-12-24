# Text2VectorSQL: When SQL Meets Semantic Search — Building a Unified Query System

*Translating natural language into hybrid queries that combine the precision of SQL with the intelligence of vector search.*

---

## The Problem: Two Worlds That Don't Talk

You have a product database with millions of reviews. A business user asks:

> "Find pet products where customers say their dogs love the taste"

Traditional Text-to-SQL systems would struggle here. Why? Because "dogs love the taste" isn't a column value—it's a **semantic concept** scattered across free-text reviews.

Meanwhile, vector search systems excel at semantic matching but can't handle: "...and filter by rating ≥ 4.0, group by brand."

**What if we could have both?**

---

## Enter Text2VectorSQL

A recent research paper, [Text2VectorSQL: Bridging Text-to-SQL and Vector Search](https://arxiv.org/abs/2506.23071), proposes exactly this—a unified approach that translates natural language into **hybrid executable queries** combining:

- **Structured SQL operations** (SELECT, WHERE, GROUP BY, etc.)
- **Vector similarity search** (semantic matching on embeddings)

### Key Capabilities

| Capability | Description |
|------------|-------------|
| **Semantic Filtering** | Find items based on meaning, not exact keywords |
| **Hybrid Queries** | Combine vector search with SQL filters in one query |
| **Retrieval Acceleration** | Use ANN indexes for O(log n) search |

---

## Building a Working Demo

I implemented a Text2VectorSQL prototype using:

- **PostgreSQL + pgvector** — Vector storage with SQL
- **OpenAI GPT-4.1** — Query translation
- **OpenAI Embeddings** — text-embedding-3-small
- **Streamlit** — Interactive demo UI

### The Data

Amazon product reviews dataset (~2,500 rows for demo):

```
Columns: itemName, description, brand, category, 
         rating, reviewText, summary, price
         
Vector-indexed: itemName_embed, description_embed, 
                reviewText_embed, summary_embed
```

---

## The Core Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Natural Language Query                                 │
│  "Find pet products with reviews mentioning durability" │
└─────────────────────────────┬───────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│  LLM Query Analyzer (GPT-4.1)                           │
│  • Identify semantic components → vector search         │
│  • Identify structured filters → SQL WHERE clause       │
│  • Generate hybrid VectorSQL                            │
└─────────────────────────────┬───────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│  Generated VectorSQL                                    │
│                                                         │
│  SELECT itemName, brand, rating                         │
│  FROM amazon_reviews                                    │
│  WHERE category = 'Pet_Supplies'                        │
│    AND id IN (                                          │
│      SELECT id FROM amazon_reviews                      │
│      ORDER BY reviewText_embed <=> '[EMBED:durable]'    │
│      LIMIT 50                                           │
│    )                                                    │
│  ORDER BY rating DESC                                   │
│  LIMIT 10;                                              │
└─────────────────────────────┬───────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│  Execution Pipeline                                     │
│  1. Generate embedding for "durable and long-lasting"   │
│  2. Execute hybrid query on PostgreSQL + pgvector       │
│  3. Return results                                      │
└─────────────────────────────────────────────────────────┘
```

---

## Key Implementation Details

### 1. The LLM Prompt (Simplified)

The magic happens in how we instruct the LLM to generate VectorSQL:

```python
SYSTEM_PROMPT = """
You are a Text2VectorSQL expert. Translate natural language 
into hybrid queries combining SQL with vector similarity search.

## Vector Search Syntax (pgvector)
Use this pattern for semantic similarity:
```sql
SELECT id FROM reviews
ORDER BY reviewText_embed <=> '[EMBED:search text]'::vector
LIMIT {top_k}
```

## Rules:
1. Use `<=>` for cosine distance
2. Mark embeddings as `[EMBED:text]` - replaced at execution
3. Combine vector search with SQL filters when needed
"""
```

The full prompt includes the database schema and output format. Available in the [GitHub repo](#).

### 2. Embedding & Execution Pipeline

```python
def execute_vectorsql(sql: str, embeddings: dict):
    """Execute hybrid query with embedded vectors."""
    for text, embedding in embeddings.items():
        vector_str = "[" + ",".join(map(str, embedding)) + "]"
        sql = sql.replace(
            f"[EMBED:{text}]", 
            f"'{vector_str}'::vector"
        )
    
    return pd.read_sql(sql, connection)
```

### 3. pgvector Setup

```sql
-- Enable extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create table with vector columns
CREATE TABLE reviews (
    id SERIAL PRIMARY KEY,
    itemName TEXT,
    reviewText TEXT,
    rating FLOAT,
    reviewText_embed vector(1536)  -- OpenAI embedding dimension
);

-- Create index for fast similarity search
CREATE INDEX ON reviews 
USING ivfflat (reviewText_embed vector_cosine_ops);
```

---

## Demo: See It In Action

Let's walk through two real examples to understand the power of Text2VectorSQL.

### Demo 1: Simple Query — Why Traditional SQL Fails

**Query:**
> "Find pet toys that reviews mention as indestructible"

**The Problem with Traditional Text-to-SQL:**

If you tried this with a standard Text-to-SQL system, it would generate something like:

```sql
SELECT * FROM amazon_reviews 
WHERE category = 'Pet_Supplies' 
  AND reviewText LIKE '%indestructible%';
```

This **exact keyword matching** fails because:
- Customers don't always use the word "indestructible"
- They might say "durable", "tough", "won't break", "lasts forever"
- **Worse:** Some reviews use these words NEGATIVELY!

Look at the actual results:

![Demo showing reviews that DON'T match indestructible](demo_simple.png)

**What we got:**
- *"This broke immediately..."*
- *"Lab ripped it up after 1 day"*
- *"Poorly made. Way too easy to destroy."*
- *"Very hard to fold, instructions are not helpful."*

These reviews are talking about the **opposite** of indestructible! Traditional SQL has no understanding of **sentiment** or **meaning**.

**Text2VectorSQL Solution:**

Our system generates:
```sql
SELECT itemName, brand, rating, reviewText
FROM amazon_reviews
WHERE category = 'Pet_Supplies'
  AND id IN (
    SELECT id FROM amazon_reviews
    ORDER BY reviewText_embed <=> '[EMBED:indestructible tough durable]'::vector
    LIMIT 50
  )
  AND rating >= 4.0  -- Filter for positive reviews
ORDER BY rating DESC;
```

The vector search finds reviews **semantically similar** to "indestructible", and the rating filter ensures we get **positive** experiences.

---

### Demo 2: Complex Query — Hybrid Power

**Query:**
> "Show me highly rated grocery items that customers say taste delicious"

This query requires:
1. **Structured filter:** category = Grocery, rating = high
2. **Semantic search:** reviews mentioning taste/delicious

**Generated VectorSQL:**
```sql
SELECT itemName, category, rating, summary, reviewText
FROM amazon_reviews
WHERE category = 'Grocery_and_Gourmet_Food'
  AND rating >= 4.0
  AND id IN (
    SELECT id FROM amazon_reviews
    ORDER BY reviewText_embed <=> '[EMBED:taste delicious yummy]'::vector
    LIMIT 50
  )
ORDER BY rating DESC
LIMIT 10;
```

**Results:**

![Demo showing grocery items with positive taste reviews](demo_complex.png)

**What we got:**
- *"I love this syrup"*
- *"wish these came low sodium. tastes great"*
- *"works and taste better than corn syrup"*
- *"Good flavor, Mild and creamy"*
- *"Love the grape jelly"*
- *"The flavor of this is really amazing!! I'm buying another one"*
- *"Slobberglopish!! My highest rating. for things that taste great"*
- *"Great-tasting tea. i will buy it again"*
- *"YUMMY!! and good for ya!"*

**Key Insight:** None of these reviews contain the exact words "taste delicious" — but they're all **semantically similar** to that concept. The vector search understands meaning, not just keywords.

---

## Why This Matters

| Traditional SQL | Text2VectorSQL |
|----------------|---------------|
| `LIKE '%keyword%'` | Semantic similarity search |
| Exact match only | Understands synonyms & context |
| No sentiment awareness | Combined with rating filters |
| Single query type | Hybrid structured + semantic |

---

## What Makes This Approach Powerful

### 1. Unified Interface
One natural language query handles both structured and unstructured data. No need to run separate vector search then SQL query.

### 2. Hybrid Precision
```
"Find products similar to 'Blue Buffalo' with rating ≥ 4"
        ↓                              ↓
   Vector search                SQL filter
   (itemName_embed)            (rating >= 4)
```

### 3. Multi-Column Vector Search
Query can span multiple embedding columns:
- Product name similarity (itemName_embed)
- Description matching (description_embed)
- Review sentiment (reviewText_embed)

---

## Limitations & Future Work

| Limitation | Potential Solution |
|------------|-------------------|
| LLM latency (~3-5s) | Fine-tuned smaller model |
| Dimension limits (pgvector: 2000 with HNSW) | Use specialized vector DBs like Milvus |
| Price column as TEXT | Schema preprocessing |

---

## Try It Yourself

The complete implementation is available on GitHub:

**🔗 [GitHub: Text2VectorSQL Demo](#)**

```bash
# Clone and setup
git clone https://github.com/your-repo/text2vectorsql-demo
cd text2vectorsql-demo

# Configure
cp .env.example .env
# Add your OPENAI_API_KEY and DATABASE_URL

# Install & run
pip install -r requirements.txt
python ingest_data.py
streamlit run app.py
```

---

## Conclusion

Text2VectorSQL represents an exciting direction in database querying—bridging the gap between structured SQL and semantic vector search. The ability to ask questions like "Find products where customers praise quality" and get a single hybrid query is powerful.

As vector databases become mainstream and LLMs continue improving, expect this pattern to become a standard approach for building intelligent data interfaces.

---

### Key Takeaways

1. **Text-to-SQL alone isn't enough** when dealing with unstructured text data
2. **Vector search alone lacks structured filtering** capabilities
3. **Text2VectorSQL unifies both** in a single natural language interface
4. **PostgreSQL + pgvector** provides a practical foundation for hybrid queries
5. **LLM prompt engineering** is crucial for accurate query translation

---

*What queries would you run on your data if SQL could understand semantics? Drop a comment below!*

---

**Tags:** #NLP #SQL #VectorDatabase #LLM #PostgreSQL #pgvector #TextToSQL
