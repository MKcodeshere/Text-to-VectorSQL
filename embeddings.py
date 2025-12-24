"""
Embedding module for Text2VectorSQL Demo
Handles OpenAI embedding generation with parallel processing.
"""
import openai
from typing import List, Optional
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from config import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL

# Initialize OpenAI client
client = openai.OpenAI(api_key=OPENAI_API_KEY)

# Thread-safe lock for progress bar
_progress_lock = threading.Lock()


def get_embedding(text: str) -> Optional[List[float]]:
    """Generate embedding for a single text string."""
    if not text or not str(text).strip():
        return None
    
    # Truncate very long texts (OpenAI has token limits)
    text = str(text)[:8000]
    
    try:
        response = client.embeddings.create(
            model=OPENAI_EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None


def _embed_batch(texts: List[str], batch_idx: int) -> tuple:
    """Process a single batch of texts. Returns (batch_idx, embeddings)."""
    processed_batch = []
    valid_indices = []
    
    for j, text in enumerate(texts):
        if text and str(text).strip():
            processed_batch.append(str(text)[:8000])
            valid_indices.append(j)
    
    batch_embeddings = [None] * len(texts)
    
    if processed_batch:
        try:
            response = client.embeddings.create(
                model=OPENAI_EMBEDDING_MODEL,
                input=processed_batch
            )
            for k, idx in enumerate(valid_indices):
                batch_embeddings[idx] = response.data[k].embedding
        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
    
    return batch_idx, batch_embeddings


def get_embeddings_batch(texts: List[str], batch_size: int = 100, max_workers: int = 5) -> List[Optional[List[float]]]:
    """Generate embeddings for texts using parallel processing."""
    # Split into batches
    batches = []
    for i in range(0, len(texts), batch_size):
        batches.append((texts[i:i + batch_size], i // batch_size))
    
    # Prepare result array
    all_embeddings = [None] * len(texts)
    
    print(f"Processing {len(texts)} texts in {len(batches)} batches with {max_workers} workers...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_embed_batch, batch, idx): (idx, len(batch))
            for batch, idx in batches
        }
        
        with tqdm(total=len(texts), desc="Generating embeddings") as pbar:
            for future in as_completed(futures):
                batch_idx, batch_embeddings = future.result()
                
                # Place embeddings in correct positions
                start_idx = batch_idx * batch_size
                for j, emb in enumerate(batch_embeddings):
                    all_embeddings[start_idx + j] = emb
                
                pbar.update(len(batch_embeddings))
    
    return all_embeddings


def embed_query(query: str) -> List[float]:
    """Generate embedding for a search query."""
    return get_embedding(query)
