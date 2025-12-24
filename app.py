"""
Text2VectorSQL Demo - Modern Streamlit Application
Clean, professional interface for natural language to VectorSQL translation.
"""
import streamlit as st
import pandas as pd
import time
from config import validate_config, OPENAI_MODEL
from vectorsql_generator import generate_vectorsql
from embeddings import embed_query
from database import get_table_stats, get_connection

# Page configuration
st.set_page_config(
    page_title="Text2VectorSQL",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Clean modern CSS
st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1000px;
    }
    
    /* Modern header */
    .header-container {
        text-align: center;
        padding: 1.5rem 0;
        margin-bottom: 2rem;
        border-bottom: 1px solid #333;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 600;
        color: #e0e0e0;
        margin: 0;
    }
    .subtitle {
        font-size: 1rem;
        color: #888;
        margin-top: 0.5rem;
    }
    
    /* Query input */
    .stTextArea textarea {
        border-radius: 12px;
        border: 2px solid #444;
        font-size: 1rem;
        padding: 1rem;
        background: #1a1a2e;
        color: #e0e0e0;
    }
    .stTextArea textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 500;
        font-size: 1rem;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* SQL code block - compact */
    .sql-box {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        font-family: 'Fira Code', 'Consolas', monospace;
        font-size: 0.85rem;
        color: #c9d1d9;
        white-space: pre-wrap;
        word-wrap: break-word;
        max-height: 300px;
        overflow-y: auto;
        line-height: 1.5;
    }
    
    /* Reasoning box - dark theme */
    .reasoning-box {
        background: #0d1117;
        border: 1px solid #30363d;
        border-left: 4px solid #667eea;
        padding: 1rem 1.5rem;
        border-radius: 0 10px 10px 0;
        margin: 1rem 0;
        font-size: 0.9rem;
        line-height: 1.6;
        color: #e6edf3;
    }
    
    /* Results table */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# Columns to exclude from display
EXCLUDE_COLUMNS = ['id', 'verified', 'image', 'itemname_embed', 'description_embed', 
                   'reviewtext_embed', 'summary_embed', 'feature', 'reviewtime']


def check_configuration():
    """Check if configuration is valid."""
    errors = validate_config()
    if errors:
        st.error("⚠️ Configuration required")
        for error in errors:
            st.warning(f"• {error}")
        st.stop()


def clean_results(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unnecessary columns from results."""
    cols_to_drop = [c for c in df.columns if c.lower() in EXCLUDE_COLUMNS]
    return df.drop(columns=cols_to_drop, errors='ignore')


def execute_vectorsql(sql: str, embeddings: dict) -> pd.DataFrame:
    """Execute the VectorSQL query and return results as DataFrame."""
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        executable_sql = sql
        for text, embedding in embeddings.items():
            vector_str = "[" + ",".join(map(str, embedding)) + "]"
            
            replacements = [
                (f"''[EMBED:{text}]''::vector", f"'{vector_str}'::vector"),
                (f"'[EMBED:{text}]'::vector", f"'{vector_str}'::vector"),
                (f"[EMBED:{text}]::vector", f"'{vector_str}'::vector"),
                (f"''[EMBED:{text}]''", f"'{vector_str}'::vector"),
                (f"'[EMBED:{text}]'", f"'{vector_str}'::vector"),
                (f"[EMBED:{text}]", f"'{vector_str}'::vector"),
            ]
            
            for old, new in replacements:
                if old in executable_sql:
                    executable_sql = executable_sql.replace(old, new)
                    break
        
        cur.execute(executable_sql)
        
        if cur.description:
            columns = [desc[0] for desc in cur.description]
            results = cur.fetchall()
            df = pd.DataFrame(results, columns=columns)
        else:
            df = pd.DataFrame()
        
        cur.close()
        conn.close()
        return clean_results(df)
        
    except Exception as e:
        st.error(f"Query error: {str(e)}")
        return pd.DataFrame()


def format_sql(sql: str) -> str:
    """Format SQL for better readability."""
    keywords = ['SELECT', 'FROM', 'WHERE', 'AND', 'OR', 'ORDER BY', 'GROUP BY', 
                'HAVING', 'LIMIT', 'JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'INNER JOIN']
    formatted = sql
    for kw in keywords:
        formatted = formatted.replace(f" {kw} ", f"\n{kw} ")
        formatted = formatted.replace(f" {kw.lower()} ", f"\n{kw} ")
    return formatted.strip()


def main():
    check_configuration()
    
    # Header
    st.markdown("""
    <div class="header-container">
        <h1 class="main-title">🔍 Text2VectorSQL</h1>
        <p class="subtitle">Natural language to hybrid SQL + vector search</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Query input
    query = st.text_area(
        "What would you like to find?",
        height=100,
        placeholder="e.g., Find pet products that customers describe as durable and long-lasting",
        label_visibility="collapsed"
    )
    
    # Search options
    col1, col2, col3 = st.columns([2, 1, 1])
    with col2:
        execute_query = st.checkbox("Execute query", value=True)
    with col3:
        show_reasoning = st.checkbox("Show reasoning", value=False)
    
    # Search button
    if st.button("🔍 Search", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query")
        else:
            with st.spinner("Generating VectorSQL..."):
                start_time = time.time()
                result = generate_vectorsql(query)
                gen_time = time.time() - start_time
            
            if 'error' in result:
                st.error(f"Error: {result['error']}")
                return
            
            # Reasoning (optional)
            if show_reasoning and result.get('reasoning'):
                st.subheader("🧠 Query Analysis")
                st.markdown(f'<div class="reasoning-box">{result["reasoning"]}</div>', 
                           unsafe_allow_html=True)
            
            # Generated SQL - compact box
            st.subheader("Generated VectorSQL")
            sql = result.get('sql', 'No SQL generated')
            formatted_sql = format_sql(sql)
            st.markdown(f'<div class="sql-box">{formatted_sql}</div>', unsafe_allow_html=True)
            
            # Metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Generation Time", f"{gen_time:.2f}s")
            with col2:
                tokens = result.get('usage', {}).get('total_tokens', 0)
                st.metric("Tokens", tokens)
            with col3:
                st.metric("Vector Ops", len(result.get('vector_searches', [])))
            
            # Execute query
            if execute_query and sql:
                st.subheader("Results")
                
                with st.spinner("Executing..."):
                    embeddings = {}
                    for vs in result.get('vector_searches', []):
                        query_text = vs.get('query_text', '')
                        if query_text:
                            embeddings[query_text] = embed_query(query_text)
                    
                    exec_start = time.time()
                    df = execute_vectorsql(sql, embeddings)
                    exec_time = time.time() - exec_start
                
                if not df.empty:
                    st.success(f"Found {len(df)} results in {exec_time:.2f}s")
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No results found. Try a different query.")


if __name__ == "__main__":
    main()
