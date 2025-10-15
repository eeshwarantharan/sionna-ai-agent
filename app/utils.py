import logging
from pathlib import Path
import nbformat
from nbconvert import PythonExporter
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time

log = logging.getLogger(__name__)

def convert_ipynb_to_py(repo_path: Path, overwrite: bool = False):
    """Converts all Jupyter notebooks in a directory to Python scripts."""
    log.info(f"Searching for and converting notebooks in {repo_path}...")
    exporter = PythonExporter()
    for notebook_path in repo_path.glob('**/*.ipynb'):
        python_path = notebook_path.with_suffix('.py')
        if python_path.exists() and not overwrite:
            continue
        try:
            with open(notebook_path, 'r', encoding='utf-8') as f:
                notebook_node = nbformat.read(f, as_version=4)
            python_script, _ = exporter.from_notebook_node(notebook_node)
            with open(python_path, 'w', encoding='utf-8') as f:
                f.write(python_script)
        except Exception as e:
            log.error(f"Failed to convert {notebook_path}: {e}")

def crawl_website(start_url: str, max_pages: int = 300, delay: float = 0.1):
    """Crawls a website starting from a URL and returns a list of visited page URLs."""
    log.info(f"Starting crawl from {start_url} (max {max_pages} pages)...")
    netloc = urlparse(start_url).netloc
    urls_to_visit = {start_url}
    visited_urls = set()

    while urls_to_visit and len(visited_urls) < max_pages:
        url = urls_to_visit.pop()
        if url in visited_urls:
            continue
        try:
            time.sleep(delay)
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            visited_urls.add(url)
            log.info(f"Crawled ({len(visited_urls)}/{max_pages}): {url}")

            soup = BeautifulSoup(response.text, 'html.parser')
            for link in soup.find_all('a', href=True):
                full_url = urljoin(url, link['href'])
                parsed_url = urlparse(full_url)
                # Stay on the same domain and avoid non-html files
                if parsed_url.netloc == netloc and parsed_url.scheme in ['http', 'https']:
                    clean_url = parsed_url._replace(fragment="", query="").geturl()
                    if clean_url not in visited_urls:
                        urls_to_visit.add(clean_url)

        except requests.RequestException as e:
            log.warning(f"Could not fetch {url}: {e}")

    return list(visited_urls)

import ast
from langchain_core.documents import Document

class CodeParser:
    """A smart parser for Python source code using AST."""

    def parse_file(self, file_path: Path) -> list[Document]:
        """Parses a Python file and returns a list of smart chunk Documents."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            tree = ast.parse(content)
            chunks = []
            
            # First, get top-level docstring if it exists
            top_level_docstring = ast.get_docstring(tree)
            if top_level_docstring:
                chunks.append(Document(
                    page_content=f"Module-level documentation for {file_path.name}:\n\n{top_level_docstring}",
                    metadata={
                        "source": str(file_path),
                        "block_type": "module_docstring"
                    }
                ))

            # Find all functions and classes
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    chunks.append(self._process_function_node(node, file_path))
                elif isinstance(node, ast.ClassDef):
                    chunks.append(self._process_class_node(node, file_path))
            
            return chunks
        except Exception as e:
            log.warning(f"AST parsing failed for {file_path}: {e}. Falling back to simple load.")
            # Fallback for files that can't be parsed (e.g., syntax errors)
            return [Document(page_content=content, metadata={"source": str(file_path), "block_type": "full_file"})]

    def _process_function_node(self, node: ast.FunctionDef, file_path: Path) -> Document:
        """Processes a function node into a Document."""
        name = node.name
        args = [a.arg for a in node.args.args]
        docstring = ast.get_docstring(node) or "No docstring provided."
        code = ast.get_source_segment(open(file_path, "r").read(), node)

        # The searchable content is a summary of the function
        page_content = f"Function: `{name}({', '.join(args)})`\n\nDocstring:\n{docstring}"
        
        # The full code is stored in metadata for the LLM to use
        metadata = {
            "source": str(file_path),
            "block_type": "function",
            "function_name": name,
            "full_code": code
        }
        return Document(page_content=page_content, metadata=metadata)

    def _process_class_node(self, node: ast.ClassDef, file_path: Path) -> Document:
        """Processes a class node into a Document."""
        name = node.name
        docstring = ast.get_docstring(node) or "No docstring provided."
        code = ast.get_source_segment(open(file_path, "r").read(), node)

        page_content = f"Class: `{name}`\n\nDocstring:\n{docstring}"
        metadata = {
            "source": str(file_path),
            "block_type": "class",
            "class_name": name,
            "full_code": code
        }
        return Document(page_content=page_content, metadata=metadata)
