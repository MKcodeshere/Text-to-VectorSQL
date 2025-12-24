"""
VectorSQL Generator for Text2VectorSQL Demo
Uses LLM to translate natural language queries into VectorSQL.
"""
import json
import openai
from typing import Dict, Any, Tuple, Optional
from config import OPENAI_API_KEY, OPENAI_MODEL

# Initialize OpenAI client
client = openai.OpenAI(api_key=OPENAI_API_KEY)

# System prompt for VectorSQL generation
SYSTEM_PROMPT = """You are a Text2VectorSQL expert. Your task is to translate natural language queries into hybrid VectorSQL queries that combine traditional SQL with vector similarity search.

## Database Schema
Table: amazon_reviews
Columns:
- id (SERIAL PRIMARY KEY)
- userName (TEXT) - Reviewer name
- verified (BOOLEAN) - Whether purchase is verified
- itemName (TEXT) - Product name [VECTOR-INDEXED as itemName_embed]
- description (TEXT) - Product description [VECTOR-INDEXED as description_embed]
- brand (TEXT) - Brand name
- feature (TEXT) - Product features
- category (TEXT) - Product category (e.g., 'Pet_Supplies', 'Office_Products', 'Grocery_and_Gourmet_Food')
- price (TEXT) - Product price as string with $ symbol (e.g., '$11.50'). DO NOT use for numeric comparisons.
- rating (FLOAT) - Review rating 1.0 to 5.0
- reviewTime (TEXT) - Review date
- summary (TEXT) - Review summary [VECTOR-INDEXED as summary_embed]
- reviewText (TEXT) - Full review text [VECTOR-INDEXED as reviewText_embed]
- vote (INTEGER) - Helpful votes

## Vector Search Syntax (PostgreSQL + pgvector)
For semantic similarity search, use this pattern:
```sql
-- Get IDs of semantically similar items
SELECT id FROM amazon_reviews
ORDER BY {column}_embed <=> '[query_embedding]'::vector
LIMIT {top_k}
```

Or as a subquery:
```sql
SELECT columns FROM amazon_reviews
WHERE id IN (
    SELECT id FROM amazon_reviews
    ORDER BY {column}_embed <=> '[EMBED:query_text]'::vector
    LIMIT {top_k}
)
```

## Important Rules:
1. Use `<=>` operator for cosine distance (smaller = more similar)
2. Mark embeddings needed as `[EMBED:your search text here]` - these will be replaced with actual vectors
3. Always include appropriate LIMIT to control result size
4. Combine vector search with structured filters (category, rating, etc.) when applicable
5. For aggregations over similar items, use subqueries

## Output Format:
Return a JSON object with:
{
    "reasoning": "Step-by-step explanation of query translation",
    "vector_searches": [
        {"column": "column_embed", "query_text": "text to embed", "top_k": 50}
    ],
    "sql": "The final SQL query with [EMBED:text] placeholders",
    "structured_filters": ["list of structured conditions applied"]
}
"""


def generate_vectorsql(natural_language_query: str) -> Dict[str, Any]:
    """
    Translate a natural language query into VectorSQL.
    Returns the generated SQL, reasoning, and metadata.
    """
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Translate this query to VectorSQL:\n\n{natural_language_query}"}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Add usage information
        result['usage'] = {
            'prompt_tokens': response.usage.prompt_tokens,
            'completion_tokens': response.usage.completion_tokens,
            'total_tokens': response.usage.total_tokens
        }
        
        return result
        
    except Exception as e:
        return {
            "error": str(e),
            "reasoning": "Failed to generate VectorSQL",
            "sql": None,
            "vector_searches": [],
            "structured_filters": []
        }


def parse_and_execute_vectorsql(
    vectorsql_result: Dict[str, Any],
    embed_function
) -> Tuple[str, Dict[str, Any]]:
    """
    Parse the VectorSQL result, generate embeddings, and prepare for execution.
    Returns the final executable SQL and the embeddings used.
    """
    if 'error' in vectorsql_result:
        return None, {'error': vectorsql_result['error']}
    
    sql = vectorsql_result.get('sql', '')
    vector_searches = vectorsql_result.get('vector_searches', [])
    
    embeddings = {}
    
    # Generate embeddings for each vector search
    for vs in vector_searches:
        query_text = vs.get('query_text', '')
        if query_text:
            embedding = embed_function(query_text)
            embeddings[query_text] = embedding
            
            # Replace placeholder in SQL
            placeholder = f"[EMBED:{query_text}]"
            if placeholder in sql:
                vector_str = str(embedding)
                sql = sql.replace(placeholder, f"'{vector_str}'")
    
    return sql, embeddings


# Example queries for demo
EXAMPLE_QUERIES = [
    {
        "query": "Find pet products that reviewers describe as durable and long-lasting",
        "description": "Semantic search on review text with category filter"
    },
    {
        "query": "Show me highly-rated office supplies with positive customer feedback about value for money",
        "description": "Combined semantic + rating filter"
    },
    {
        "query": "Find products similar to 'Blue Buffalo dog food' with good reviews",
        "description": "Product similarity + sentiment analysis"
    },
    {
        "query": "What are the top-rated products in grocery category that customers say taste delicious?",
        "description": "Review sentiment analysis with aggregation"
    },
    {
        "query": "Find cell phone accessories that reviewers mention as protective and sturdy",
        "description": "Multi-term semantic search"
    }
]


if __name__ == "__main__":
    # Test the generator
    test_query = "Find pet products with reviews mentioning durability"
    print(f"Query: {test_query}")
    print("-" * 50)
    
    result = generate_vectorsql(test_query)
    print(json.dumps(result, indent=2))
