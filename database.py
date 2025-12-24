"""
Database module for Text2VectorSQL Demo
Handles PostgreSQL + pgvector connection and operations.
"""
import psycopg2
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector
import numpy as np
from typing import List, Dict, Any, Optional
from config import DATABASE_URL, TABLE_NAME, EMBEDDING_DIMENSION, VECTOR_COLUMNS


def get_connection():
    """Create and return a database connection with pgvector support."""
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def setup_database():
    """Set up the database schema with pgvector extension and tables."""
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        # Enable pgvector extension
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        
        # Drop existing table if exists (for fresh start)
        cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME};")
        
        # Create main table with vector columns
        create_table_sql = f"""
        CREATE TABLE {TABLE_NAME} (
            id SERIAL PRIMARY KEY,
            userName TEXT,
            verified BOOLEAN,
            itemName TEXT,
            description TEXT,
            image TEXT,
            brand TEXT,
            feature TEXT,
            category TEXT,
            price TEXT,
            rating FLOAT,
            reviewTime TEXT,
            summary TEXT,
            reviewText TEXT,
            vote INTEGER,
            
            -- Vector embedding columns
            itemName_embed vector({EMBEDDING_DIMENSION}),
            description_embed vector({EMBEDDING_DIMENSION}),
            reviewText_embed vector({EMBEDDING_DIMENSION}),
            summary_embed vector({EMBEDDING_DIMENSION})
        );
        """
        cur.execute(create_table_sql)
        
        # Create indexes for vector similarity search (IVFFlat for 3072 dims)
        # Note: IVFFlat requires data before creating index, so we skip index creation here
        # Indexes will be created after data insertion
        
        # Create index on category for filtered searches
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_category ON {TABLE_NAME}(category);")
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_rating ON {TABLE_NAME}(rating);")
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_brand ON {TABLE_NAME}(brand);")
        
        conn.commit()
        print("✅ Database schema created successfully!")
        
    except Exception as e:
        conn.rollback()
        print(f"❌ Error setting up database: {e}")
        raise
    finally:
        cur.close()
        conn.close()


def create_vector_indexes():
    """Create IVFFlat indexes for vector columns after data is inserted."""
    from config import EMBEDDING_DIMENSION
    
    # pgvector index limit is 2000 dimensions
    if EMBEDDING_DIMENSION > 2000:
        print("⚠️  Skipping vector index creation (dimension > 2000)")
        print("   Using brute-force search - fine for small datasets")
        print("   Tip: Use text-embedding-3-small (1536 dims) for indexed search")
        return
    
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        print("📊 Creating IVFFlat vector indexes...")
        
        cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME};")
        row_count = cur.fetchone()[0]
        
        lists = max(1, int(row_count ** 0.5))
        print(f"   Using {lists} lists for {row_count} rows")
        
        for col in VECTOR_COLUMNS:
            print(f"   Creating index for {col}_embed...")
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{col}_embed 
                ON {TABLE_NAME} 
                USING ivfflat ({col}_embed vector_cosine_ops)
                WITH (lists = {lists});
            """)
        
        conn.commit()
        print("✅ Vector indexes created successfully!")
        
    except Exception as e:
        conn.rollback()
        print(f"❌ Error creating indexes: {e}")
        raise
    finally:
        cur.close()
        conn.close()


def insert_reviews(reviews: List[Dict[str, Any]]):
    """Insert reviews with their embeddings into the database."""
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        columns = [
            'userName', 'verified', 'itemName', 'description', 'image',
            'brand', 'feature', 'category', 'price', 'rating',
            'reviewTime', 'summary', 'reviewText', 'vote',
            'itemName_embed', 'description_embed', 'reviewText_embed', 'summary_embed'
        ]
        
        values = []
        for review in reviews:
            row = (
                review.get('userName'),
                review.get('verified'),
                review.get('itemName'),
                review.get('description'),
                review.get('image'),
                review.get('brand'),
                review.get('feature'),
                review.get('category'),
                review.get('price'),
                review.get('rating'),
                review.get('reviewTime'),
                review.get('summary'),
                review.get('reviewText'),
                review.get('vote'),
                np.array(review.get('itemName_embed')) if review.get('itemName_embed') else None,
                np.array(review.get('description_embed')) if review.get('description_embed') else None,
                np.array(review.get('reviewText_embed')) if review.get('reviewText_embed') else None,
                np.array(review.get('summary_embed')) if review.get('summary_embed') else None
            )
            values.append(row)
        
        insert_sql = f"""
            INSERT INTO {TABLE_NAME} ({', '.join(columns)})
            VALUES %s
        """
        execute_values(cur, insert_sql, values)
        conn.commit()
        
    except Exception as e:
        conn.rollback()
        print(f"❌ Error inserting reviews: {e}")
        raise
    finally:
        cur.close()
        conn.close()


def vector_search(
    column: str,
    query_embedding: List[float],
    top_k: int = 10,
    category_filter: Optional[str] = None,
    min_rating: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search with optional filters.
    This is the core VECTOR_SEARCH function for VectorSQL.
    """
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        query_vector = np.array(query_embedding)
        
        # Build the query with optional filters
        where_clauses = []
        params = [query_vector, top_k]
        
        if category_filter:
            where_clauses.append("category = %s")
            params.insert(-1, category_filter)
        
        if min_rating:
            where_clauses.append("rating >= %s")
            params.insert(-1, min_rating)
        
        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)
        
        # Use cosine distance for similarity (<=> operator)
        search_sql = f"""
            SELECT 
                id, itemName, brand, category, rating, 
                summary, reviewText,
                1 - ({column}_embed <=> %s) as similarity
            FROM {TABLE_NAME}
            {where_sql}
            ORDER BY {column}_embed <=> %s
            LIMIT %s;
        """
        
        # Adjust params for the query
        cur.execute(search_sql, [query_vector] + params[:-1] + [query_vector, top_k])
        
        columns = ['id', 'itemName', 'brand', 'category', 'rating', 'summary', 'reviewText', 'similarity']
        results = [dict(zip(columns, row)) for row in cur.fetchall()]
        
        return results
        
    except Exception as e:
        print(f"❌ Error in vector search: {e}")
        raise
    finally:
        cur.close()
        conn.close()


def execute_vectorsql(sql: str, query_embeddings: Dict[str, List[float]] = None) -> List[Dict[str, Any]]:
    """
    Execute a VectorSQL query.
    Handles both standard SQL and vector search operations.
    """
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        # Replace EMBED placeholders with actual embeddings if provided
        if query_embeddings:
            for key, embedding in query_embeddings.items():
                placeholder = f"EMBED('{key}')"
                vector_str = str(embedding)
                sql = sql.replace(placeholder, f"'{vector_str}'::vector")
        
        cur.execute(sql)
        
        if cur.description:
            columns = [desc[0] for desc in cur.description]
            results = [dict(zip(columns, row)) for row in cur.fetchall()]
            return results
        return []
        
    except Exception as e:
        print(f"❌ Error executing VectorSQL: {e}")
        raise
    finally:
        cur.close()
        conn.close()


def get_table_stats() -> Dict[str, Any]:
    """Get statistics about the ingested data."""
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME};")
        total_rows = cur.fetchone()[0]
        
        cur.execute(f"SELECT COUNT(DISTINCT category) FROM {TABLE_NAME};")
        unique_categories = cur.fetchone()[0]
        
        cur.execute(f"SELECT category, COUNT(*) as count FROM {TABLE_NAME} GROUP BY category ORDER BY count DESC LIMIT 10;")
        top_categories = cur.fetchall()
        
        cur.execute(f"SELECT AVG(rating) FROM {TABLE_NAME};")
        avg_rating = cur.fetchone()[0]
        
        return {
            'total_rows': total_rows,
            'unique_categories': unique_categories,
            'top_categories': top_categories,
            'avg_rating': round(avg_rating, 2) if avg_rating else 0
        }
        
    finally:
        cur.close()
        conn.close()
