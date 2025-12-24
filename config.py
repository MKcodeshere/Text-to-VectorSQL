"""
Configuration module for Text2VectorSQL Demo
Loads environment variables and provides configuration constants.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL")

# Data Configuration - reduced to 2500 for prototype
CSV_PATH = os.getenv("CSV_PATH", "../enterprise_rag_solution/archive (6)/amazon_reviews.csv")
INGEST_ROWS = int(os.getenv("INGEST_ROWS", "2500"))

# Vector Configuration
EMBEDDING_DIMENSION = 1536  # text-embedding-3-small dimension

# Table Configuration
TABLE_NAME = "amazon_reviews"
VECTOR_COLUMNS = ["itemName", "description", "reviewText", "summary"]

def validate_config():
    """Validate that required configuration is present."""
    errors = []
    if not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY is not set in .env")
    if not DATABASE_URL:
        errors.append("DATABASE_URL is not set in .env")
    return errors
