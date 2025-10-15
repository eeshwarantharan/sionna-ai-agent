#!/usr/bin/env python3
"""
main.py - Robust, function-oriented RAG agent initializer for Sionna.

This script builds and loads the components for the Sionna AI Agent.
Instead of returning complex chain objects, it provides a stable API consisting of
regular Python functions, making the interaction with the frontend (Streamlit)
clear, robust, and easy to debug.

Key Features:
- Dual LLM provider support (Hugging Face & Gemini) via CLI flags.
- Dual Chroma vector stores for intelligent document routing (tutorials vs. source code).
- A "Draft & Correct" pipeline for generating and refining code.
- Explicit, function-based agent interface for maximum stability.
"""

import os
import argparse
import logging
import ssl
import shutil
from pathlib import Path
from git import Repo
import nltk

# LangChain & Provider Imports
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI

# Local imports
from config import (
    DEFAULT_REPO_URL, DEFAULT_REPO_PATH,
    SIONNA_RT_REPO_URL, SIONNA_RT_REPO_PATH, DEFAULT_VECTORSTORE_PATH
)
from utils import convert_ipynb_to_py, CodeParser

# --- Basic Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)


# --- Core Backend Functions ---

def download_nltk_data():
    """Ensures NLTK resources are available for document parsing."""
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context

    resources = ['punkt', 'averaged_perceptron_tagger']
    for res in resources:
        try:
            nltk.data.find(f'tokenizers/{res}' if res == 'punkt' else f'taggers/{res}')
        except LookupError:
            log.info(f"Downloading NLTK resource: {res}")
            nltk.download(res, quiet=True)


def detect_device(cli_device: str = None) -> str:
    """Detects available hardware (cuda or cpu) for ML models."""
    if cli_device:
        return cli_device
    try:
        import torch
        if torch.cuda.is_available():
            log.info("CUDA device detected.")
            return 'cuda'
        else:
            log.info("No CUDA device detected, using CPU.")
            return 'cpu'
    except Exception:
        log.info("PyTorch not found or errored; defaulting to CPU.")
        return 'cpu'


def load_and_tag_documents(repo_path: Path, nbconvert: bool = False):
    """
    Loads docs using the smart CodeParser for .py files and standard loader for .md,
    and tags them with 'source_type' metadata.
    """
    all_docs = []
    code_parser = CodeParser()
    is_tutorial_source = 'tutorials' in repo_path.as_posix().lower() or 'doc' in repo_path.as_posix().lower()
    
    if nbconvert:
        convert_ipynb_to_py(repo_path, overwrite=False)

    # Smart parsing for Python files
    log.info(f"Smart parsing Python files in {repo_path}...")
    for py_file in repo_path.glob('**/*.py'):
        smart_chunks = code_parser.parse_file(py_file)
        all_docs.extend(smart_chunks)

    # Standard loading for Markdown files
    try:
        log.info(f"Loading Markdown files in {repo_path}...")
        md_loader = DirectoryLoader(str(repo_path), glob='**/*.md', loader_cls=UnstructuredFileLoader, show_progress=False, use_multithreading=True, silent_errors=True)
        md_docs = md_loader.load()
        all_docs.extend(md_docs)
    except Exception as e:
        log.warning(f"Markdown loader failed for {repo_path}: {e}")

    # Apply the final source_type tag to all generated documents
    for doc in all_docs:
        source_path = doc.metadata.get('source', '').lower()
        if is_tutorial_source or 'tutorial' in source_path or 'doc' in source_path:
            doc.metadata['source_type'] = 'tutorial'
        else:
            doc.metadata['source_type'] = 'source_code'
    
    log.info(f"Loaded and tagged a total of {len(all_docs)} smart chunks from {repo_path}.")
    return all_docs


def create_dual_vector_stores(documents, base_path: Path, device: str):
    """
    Creates two Chroma vector stores from the provided documents.
    Existing directories are removed and recreated.
    """
    tutorials = [doc for doc in documents if doc.metadata.get('source_type') == 'tutorial']
    source_code = [doc for doc in documents if doc.metadata.get('source_type') == 'source_code']

    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': device}
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)

    # Clean and create tutorial store
    tutorial_path = base_path / "sionna_tutorials"
    if tutorial_path.exists():
        shutil.rmtree(tutorial_path)
    if tutorials:
        log.info(f"Creating tutorial vector store at {tutorial_path}...")
        tutorial_chunks = splitter.split_documents(tutorials)
        Chroma.from_documents(tutorial_chunks, embeddings, persist_directory=str(tutorial_path))

    # Clean and create source code store
    source_code_path = base_path / "sionna_sourcecode"
    if source_code_path.exists():
        shutil.rmtree(source_code_path)
    if source_code:
        log.info(f"Creating source code vector store at {source_code_path}...")
        source_code_chunks = splitter.split_documents(source_code)
        Chroma.from_documents(source_code_chunks, embeddings, persist_directory=str(source_code_path))

    log.info("Dual vector stores created successfully.")


def safe_llm_call(llm_chain: LLMChain, **kwargs) -> str:
    """Calls an LLMChain robustly, handling potential exceptions and returning a string."""
    try:
        # Use .invoke for modern LangChain, which expects a dict
        result = llm_chain.invoke(kwargs)
        # The result of an LLMChain invoke is a dict with 'text' key
        return result.get('text', '')
    except Exception as e:
        log.exception(f"LLM call failed: {e}")
        return f"An error occurred during language model processing: {e}"


# --- Prompt Templates ---
ROUTER_PROMPT = PromptTemplate(
    template="""You are an expert query router... Classify the user's query into 'tutorial' or 'source_code'.
Return only the single word "tutorial" or "source_code".
User query: {question}""",
    input_variables=["question"]
)

DRAFTER_PROMPT = PromptTemplate(
    template="""You are an expert Sionna developer... Use the CONTEXT to answer.
CONTEXT:
{context}
QUESTION: {question}
ANSWER:""",
    input_variables=["context", "question"]
)

EDITOR_PROMPT = PromptTemplate(
    template="""You are a senior code reviewer... Analyze the DRAFT_CODE and produce a corrected version.
USER QUESTION: {question}
DRAFT_CODE: {draft_code}
CORRECTED_CODE:""",
    input_variables=["question", "draft_code"]
)


# --- Main Agent Orchestration ---
_GLOBAL_AGENT = None

def get_agent(llm_provider: str = 'hf', vectorstore_path: str = None, rebuild: bool = False, skip_git: bool = False, nbconvert: bool = False, device: str = None):
    """
    Initializes and returns a dictionary of agent functions.
    This function-oriented approach provides a stable API for the UI.
    """
    global _GLOBAL_AGENT
    if _GLOBAL_AGENT and not rebuild:
        return _GLOBAL_AGENT

    # --- 1. Initialize LLM based on provider ---
    if llm_provider == 'gemini':
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("GOOGLE_API_KEY must be set for Gemini.")
        log.info("Initializing agent with Google Gemini...")
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2, convert_system_message_to_human=True)
    elif llm_provider == 'hf':
        if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
            raise ValueError("HUGGINGFACEHUB_API_TOKEN must be set for Hugging Face.")
        log.info("Initializing agent with Hugging Face...")
        llm_endpoint = HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3-70B-Instruct", temperature=0.1, max_new_tokens=2048)
        llm = ChatHuggingFace(llm=llm_endpoint)
    else:
        raise ValueError(f"Unsupported LLM provider: {llm_provider}.")

    # --- 2. Prepare Repos and Vector Stores ---
    args_vs = Path(vectorstore_path or DEFAULT_VECTORSTORE_PATH)
    device_used = detect_device(device)

    repos = [{'url': DEFAULT_REPO_URL, 'path': DEFAULT_REPO_PATH}, {'url': SIONNA_RT_REPO_URL, 'path': SIONNA_RT_REPO_PATH}]
    if not skip_git:
        for repo_info in repos:
            path = repo_info['path']
            if not path.exists():
                log.info(f"Cloning {repo_info['url']} into {path}")
                Repo.clone_from(repo_info['url'], str(path), depth=1)
            else:
                log.info(f"Pulling latest changes for {path}")
                try: Repo(str(path)).remotes.origin.pull()
                except Exception as e: log.warning(f"Git pull for {path} failed: {e}")

    if rebuild or not (args_vs / "sionna_tutorials").exists() or not (args_vs / "sionna_sourcecode").exists():
        log.info("Rebuilding vector stores...")
        all_docs = []
        for repo_info in repos:
            all_docs.extend(load_and_tag_documents(repo_info['path'], nbconvert))
        create_dual_vector_stores(all_docs, args_vs, device_used)

    # --- 3. Load Components ---
    log.info("Loading vector stores and initializing chains...")
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2', model_kwargs={'device': device_used})
    tutorial_store = Chroma(persist_directory=str(args_vs / "sionna_tutorials"), embedding_function=embeddings)
    source_code_store = Chroma(persist_directory=str(args_vs / "sionna_sourcecode"), embedding_function=embeddings)
    
    router_chain = LLMChain(llm=llm, prompt=ROUTER_PROMPT)
    drafter_chain = LLMChain(llm=llm, prompt=DRAFTER_PROMPT)
    editor_chain = LLMChain(llm=llm, prompt=EDITOR_PROMPT)

    # --- 4. Define the Agent's Public Functions ---
    def classify_query(question: str) -> str:
        """Determines if a question is best for 'tutorial' or 'source_code'."""
        classification = safe_llm_call(router_chain, question=question).strip().lower()
        if "source_code" in classification:
            return "source_code"
        return "tutorial" # Default to tutorials for safety

    def answer_question(question: str) -> str:
        """The main RAG pipeline: route, retrieve, and generate a draft answer."""
        log.info(f"Answering question: '{question[:50]}...'")
        source_type = classify_query(question)
        log.info(f"Query classified as: {source_type}")
        
        store = tutorial_store if source_type == 'tutorial' else source_code_store
        retriever = store.as_retriever(search_kwargs={'k': 5})
        docs = retriever.invoke(question)
        
        context = "\n\n---\n\n".join([doc.page_content for doc in docs])
        if not context: context = "No relevant context found."

        return safe_llm_call(drafter_chain, context=context, question=question)

    def edit_code(question: str, draft_code: str) -> str:
        """Calls the editor chain to refine a piece of generated code."""
        log.info("Calling editor chain to refine code...")
        return safe_llm_call(editor_chain, question=question, draft_code=draft_code)

    # --- 5. Assemble and Return the Agent ---
    _GLOBAL_AGENT = {
        "answer_question": answer_question,
        "edit_code": edit_code,
        "llm_provider": llm_provider,
    }
    log.info(f"Agent is ready (Provider: {llm_provider.upper()}).")
    return _GLOBAL_AGENT


if __name__ == '__main__':
    download_nltk_data()
    parser = argparse.ArgumentParser(description="Initialize the Sionna RAG agent backend.")
    parser.add_argument('--recreate-index', action='store_true', help="Force recreation of vector stores.")
    parser.add_argument('--nbconvert', action='store_true', help="Convert notebooks to Python scripts.")
    parser.add_argument('--device', default=None, help="Device for embeddings ('cuda' or 'cpu').")
    
    provider_group = parser.add_mutually_exclusive_group()
    provider_group.add_argument('--hf', action='store_const', dest='llm_provider', const='hf', help="Use Hugging Face model (default).")
    provider_group.add_argument('--gemini', action='store_const', dest='llm_provider', const='gemini', help="Use Google Gemini model.")
    parser.set_defaults(llm_provider='hf')
    
    args = parser.parse_args()
    
    get_agent(
        rebuild=args.recreate_index, 
        nbconvert=args.nbconvert, 
        device=args.device,
        llm_provider=args.llm_provider
    )

    print("\n--- Sionna AI Agent Backend is Ready ---")
    print("Vectorstores have been successfully built or loaded.")
    print("You can now start the Streamlit UI with: streamlit run app/streamlit_app.py [-- --gemini]")


