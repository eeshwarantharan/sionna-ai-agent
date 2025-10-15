from pathlib import Path

# --- Git Repositories ---
DEFAULT_REPO_URL = 'https://github.com/NVlabs/sionna.git'
DEFAULT_REPO_PATH = Path('sionna_repo')
SIONNA_RT_REPO_URL = 'https://github.com/NVlabs/sionna-rt.git'
SIONNA_RT_REPO_PATH = Path('sionna_rt_repo')

# --- Data Sources & Storage ---
DEFAULT_DOCS_URL = 'https://nvlabs.github.io/sionna/'
DEFAULT_VECTORSTORE_PATH = Path('vectorstore') # Base path for ChromaDB stores
DEFAULT_CHAT_MEMORY_PATH = Path('memory')     # Path for persistent chat history


