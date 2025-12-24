"""
Data ingestion script for Text2VectorSQL Demo
Loads Amazon reviews CSV, generates embeddings, and stores in PostgreSQL.
"""
import pandas as pd
from tqdm import tqdm
from config import CSV_PATH, INGEST_ROWS, VECTOR_COLUMNS, validate_config
from database import setup_database, insert_reviews, create_vector_indexes
from embeddings import get_embeddings_batch


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess the dataframe."""
    # Convert verified to boolean
    df['verified'] = df['verified'].map({'True': True, 'False': False, True: True, False: False})
    
    # Convert rating to float
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    
    # Convert vote to integer
    df['vote'] = pd.to_numeric(df['vote'], errors='coerce').fillna(0).astype(int)
    
    # Clean text columns - replace NaN with empty string
    text_cols = ['userName', 'itemName', 'description', 'image', 'brand', 
                 'feature', 'category', 'price', 'reviewTime', 'summary', 'reviewText']
    for col in text_cols:
        df[col] = df[col].fillna('').astype(str)
    
    # Truncate very long descriptions (for embedding)
    for col in VECTOR_COLUMNS:
        if col in df.columns:
            df[col] = df[col].str[:5000]  # Limit text length
    
    return df


def load_and_process_data():
    """Main function to load CSV, generate embeddings, and store in database."""
    # Validate configuration
    errors = validate_config()
    if errors:
        print("❌ Configuration errors:")
        for error in errors:
            print(f"   - {error}")
        print("\n📝 Please update your .env file with the required values.")
        return False
    
    print(f"📂 Loading CSV from: {CSV_PATH}")
    print(f"📊 Loading first {INGEST_ROWS} rows...")
    
    try:
        # Load CSV
        df = pd.read_csv(CSV_PATH, nrows=INGEST_ROWS)
        print(f"✅ Loaded {len(df)} rows")
        
        # Clean data
        print("🧹 Cleaning data...")
        df = clean_data(df)
        
        # Setup database
        print("🗄️ Setting up database...")
        setup_database()
        
        # Generate embeddings for each vector column
        print("\n🔢 Generating embeddings...")
        embeddings = {}
        
        for col in VECTOR_COLUMNS:
            if col in df.columns:
                print(f"\n   Embedding '{col}'...")
                texts = df[col].tolist()
                embeddings[f"{col}_embed"] = get_embeddings_batch(texts)
        
        # Prepare records for insertion
        print("\n📥 Preparing records for database...")
        records = []
        
        for idx in tqdm(range(len(df)), desc="Preparing records"):
            record = df.iloc[idx].to_dict()
            
            # Add embeddings
            for col in VECTOR_COLUMNS:
                embed_col = f"{col}_embed"
                if embed_col in embeddings and idx < len(embeddings[embed_col]):
                    record[embed_col] = embeddings[embed_col][idx]
                else:
                    record[embed_col] = None
            
            records.append(record)
        
        # Insert in batches
        print("\n💾 Inserting records into database...")
        batch_size = 100
        
        for i in tqdm(range(0, len(records), batch_size), desc="Inserting batches"):
            batch = records[i:i + batch_size]
            insert_reviews(batch)
        
        print("\n✅ Data ingestion complete!")
        print(f"   Total records: {len(records)}")
        
        # Create vector indexes for fast similarity search
        print("\n🔧 Creating vector indexes...")
        create_vector_indexes()
        
        return True
        
    except FileNotFoundError:
        print(f"❌ CSV file not found: {CSV_PATH}")
        return False
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("   Text2VectorSQL Demo - Data Ingestion")
    print("=" * 60)
    print()
    
    success = load_and_process_data()
    
    if success:
        print("\n" + "=" * 60)
        print("   ✅ Ready to run the demo!")
        print("   Run: streamlit run app.py")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("   ❌ Ingestion failed. Please check errors above.")
        print("=" * 60)
