"""All settings for the pipeline in one place."""

STUDENT = "Dhruv Tomar (29)"          # add your roll number here, e.g. "Anshu Raj Bisoyi (R-15)"
DOC_PATH = "data/library_handbook_scanned.pdf"
GOLDEN_SET_PATH = "golden_test_set.csv"
RESULTS_PATH = "results.csv"
TERMINAL_LOG_PATH = "terminal_output.txt"

# Step 1: OCR
OCR_DPI = 300
MIN_TEXT_LAYER_CHARS = 20   # below this a page is treated as a scanned image

# Step 3: semantic chunking
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.3
MIN_CHUNK_CHARS = 120
MAX_CHUNK_CHARS = 700

# Step 5: vector store
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "library_handbook"

# Step 6: retrieval
TOP_K = 3
CANDIDATES_PER_RETRIEVER = 5   # how many results dense and BM25 each pass to RRF
RRF_K = 60

# Step 7: answering
REFUSAL_THRESHOLD = 0.35       # refuse when the best retrieved chunk is less similar than this
REFUSAL_TEXT = "I couldn't find this in the document."

# Questions shown in steps 6 and 7 (the demo)
RETRIEVAL_DEMO_QUESTION = "Can I print my assignment in colour at the library, and what will it cost me?"
DEMO_QUESTIONS = [
    ("in scope", "My library card is missing. What do I need to do to get a new one?"),
    ("in scope", "I returned a book after the due date. How much fine will I have to pay?"),
    ("out of scope", "What is the hostel mess fee for this semester?"),
]
