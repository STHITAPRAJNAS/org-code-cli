# src/code_architect/main.py
#
# A sophisticated, context-aware code generation and modification tool.
# This tool learns internal code patterns from a Bitbucket organization,
# manages this knowledge using LlamaIndex/FAISS, and uses a Google ADK-style
# agent to generate or update code that adheres to the established style.

import os
import ast
import logging
import sys
from typing import List, Optional, Dict

import fire
import requests
import google.generativeai as genai
from dotenv import load_dotenv

# LlamaIndex components
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document, StorageContext
from llama_index.core.node_parser import NodeParser
from llama_index.core.schema import NodeWithScore, BaseNode
from llama_index.embeddings.google.gemini import GeminiEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

# --- CONFIGURATION ---
# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# --- ARCHITECTURAL COMPONENTS ---

class _BitbucketClient:
    """
    Internal helper class to handle all interactions with the Bitbucket Cloud API.
    It fetches repository lists and file contents securely.
    """
    def __init__(self, workspace: str, access_token: str):
        self.base_url = f"https://api.bitbucket.org/2.0/repositories/{workspace}"
        self.headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json"
        }
        if not workspace or not access_token:
            raise ValueError("BITBUCKET_WORKSPACE and BITBUCKET_ACCESS_TOKEN must be set.")

    def get_all_repos(self) -> List[str]:
        """Fetches all repository slugs in the workspace."""
        repos = []
        url = self.base_url
        while url:
            try:
                response = requests.get(url, headers=self.headers)
                response.raise_for_status()
                data = response.json()
                repos.extend([repo['slug'] for repo in data.get('values', [])])
                url = data.get('next')
            except requests.exceptions.RequestException as e:
                logging.error(f"Error fetching repositories: {e}")
                return []
        return repos

    def get_file_contents_from_repo(self, repo_slug: str, allowed_extensions: List[str]) -> Dict[str, str]:
        """
        Recursively fetches the content of all specified files in a repository.
        Returns a dictionary mapping file path to its content.
        """
        files_content = {}
        # Using the /src endpoint to get a recursive listing of files
        src_url = f"{self.base_url}/{repo_slug}/src"
        
        try:
            response = requests.get(src_url, headers=self.headers, params={'pagelen': 50})
            response.raise_for_status()
            
            # This is a simplified approach. A robust implementation would handle pagination.
            for item in response.json().get('values', []):
                if item['type'] == 'commit_file' and any(item['path'].endswith(ext) for ext in allowed_extensions):
                    file_path = item['path']
                    file_content_response = requests.get(item['links']['self']['href'], headers=self.headers)
                    if file_content_response.status_code == 200:
                        files_content[file_path] = file_content_response.text
            
            logging.info(f"Fetched {len(files_content)} files from '{repo_slug}'.")

        except requests.exceptions.RequestException as e:
            logging.error(f"Could not fetch source for repo '{repo_slug}': {e}")

        return files_content


class _CodeChunker(NodeParser):
    """
    Internal helper to parse code into semantically meaningful chunks.
    It uses Python's AST for .py files and Tree-sitter for other supported languages.
    """
    def _parse_nodes(self, nodes: List[BaseNode], show_progress: bool = False, **kwargs) -> List[BaseNode]:
        """Override the base parsing method."""
        all_new_nodes = []
        for source_node in nodes:
            all_new_nodes.extend(self._get_semantic_nodes(source_node))
        return all_new_nodes

    def _get_semantic_nodes(self, source_node: BaseNode) -> List[BaseNode]:
        """Parses code and creates a node for each class and function/method."""
        file_path = source_node.metadata.get("file_path", "")
        source_code = source_node.get_content()

        if file_path.endswith(".py"):
            return self._get_python_nodes(source_code, file_path)
        else:
            # Reverted to whole-file chunking for non-Python files to avoid tree-sitter error.
            logging.info(f"Using generic whole-file chunking for non-Python file: {file_path}")
            return [source_node]

    def _get_python_nodes(self, source_code: str, file_path: str) -> List[BaseNode]:
        """Parses Python code using the AST module."""
        try:
            tree = ast.parse(source_code)
            new_nodes = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    try:
                        chunk_content = ast.unparse(node)
                    except AttributeError:
                        start_line = node.lineno
                        end_line = node.end_lineno
                        chunk_content = "\n".join(source_code.splitlines()[start_line-1:end_line])

                    new_node = Document(
                        text=chunk_content,
                        metadata={"file_path": file_path, "type": type(node).__name__, "name": node.name}
                    )
                    new_nodes.append(new_node)
            return new_nodes
        except SyntaxError as e:
            logging.warning(f"Could not AST-parse Python file {file_path}: {e}. Indexing as a single chunk.")
            return [Document(text=source_code, metadata={"file_path": file_path})]




class _LlamaIndexEngine:
    """
    Manages the LlamaIndex RAG pipeline: vector store, embeddings, and query engine.
    """
    def __init__(self, gemini_api_key: str):
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set.")
        
        faiss_index = faiss.IndexFlatL2(768) # 768 is the dimension for text-embedding-004
        self.vector_store = FaissVectorStore(faiss_index=faiss_index)
        
        self.embed_model = GeminiEmbedding(
            model_name="models/text-embedding-004",
            api_key=gemini_api_key
        )
        
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        self.index = None
        self.query_engine = None

    def create_index_from_nodes(self, nodes: List[BaseNode]):
        """Creates or updates the vector index from a list of nodes."""
        if not self.index:
            self.index = VectorStoreIndex(
                nodes,
                storage_context=self.storage_context,
                embed_model=self.embed_model,
                node_parser=_CodeChunker()
            )
        else:
            self.index.insert_nodes(nodes)
        
        self.query_engine = self.index.as_query_engine(similarity_top_k=7)
        logging.info("LlamaIndex VectorStoreIndex created/updated.")

    def query(self, prompt: str) -> List[NodeWithScore]:
        """Queries the index to retrieve relevant code chunks."""
        if not self.query_engine:
            logging.warning("Query engine not initialized. Please run the 'learn' command first.")
            return []
        return self.query_engine.query(prompt).source_nodes


class _ADKAgent:
    """
    Conceptual Google ADK-style agent for orchestrating RAG and LLM calls.
    """
    def __init__(self, gemini_api_key: str):
        self.llama_engine = _LlamaIndexEngine(gemini_api_key)
        genai.configure(api_key=gemini_api_key)
        self.model = genai.GenerativeModel('gemini-1.5-pro-latest')

    def _assemble_prompt(self, user_prompt: str, context_str: str, existing_code: Optional[str] = None) -> str:
        """Constructs the final prompt for the Gemini model."""
        persona = (
            "You are a Senior Principal Software Architect and Python expert. "
            "Your task is to generate or modify Python code, strictly adhering to the style, "
            "patterns, and conventions found in the provided corporate code examples. "
            "The generated code must be modern, modular, and production-ready."
        )
        
        if existing_code:
            instruction = (
                "Modify the following existing code based on the user's request. "
                "Use the corporate code examples as a style and architectural guide. "
                "Output ONLY the complete, modified code for the file. Do not include any "
                "explanations, greetings, or markdown fences."
            )
            return f'''{persona}\n\n{instruction}\n\n--- CORPORATE CODE EXAMPLES ---\n{context_str}\n--- END OF EXAMPLES ---\n\n--- EXISTING CODE TO MODIFY ---\n{existing_code}\n--- END OF EXISTING CODE ---\n\n--- USER REQUEST ---\n{user_prompt}\n--- END OF REQUEST ---'''
        else:
            instruction = (
                "Generate a new Python code file based on the user's request. "
                "Strictly follow the style and architecture of the corporate code examples provided. "
                "Enclose the final, complete code in a single Python markdown block."
            )
            return f'''{persona}\n\n{instruction}\n\n--- CORPORATE CODE EXAMPLES ---\n{context_str}\n--- END OF EXAMPLES ---\n\n--- USER REQUEST ---\n{user_prompt}\n--- END OF REQUEST ---'''

    def execute_llm_call(self, prompt: str) -> str:
        """Calls the Gemini API and returns the text response."""
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            logging.error(f"Error calling Gemini API: {e}")
            return f"# Error: Could not generate code. {e}"

    def generate_code(self, prompt: str) -> str:
        """Orchestrates the generation of new code."""
        retrieved_nodes = self.llama_engine.query(prompt)
        context_str = "\n\n---\n\n".join([node.get_content() for node in retrieved_nodes])
        
        final_prompt = self._assemble_prompt(prompt, context_str)
        generated_code = self.execute_llm_call(final_prompt)
        
        if "```python" in generated_code:
            return generated_code.split("```python\n")[1].split("```")[0]
        return generated_code

    def update_code(self, filepath: str, prompt: str) -> str:
        """Orchestrates the modification of existing code."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                existing_code = f.read()
        except FileNotFoundError:
            return f"# Error: File not found at {filepath}"

        retrieved_nodes = self.llama_engine.query(prompt + "\n" + existing_code)
        context_str = "\n\n---\n\n".join([node.get_content() for node in retrieved_nodes])

        final_prompt = self._assemble_prompt(prompt, context_str, existing_code=existing_code)
        modified_code = self.execute_llm_call(final_prompt)
        return modified_code


class CodeArchitectCLI:
    """
    A CLI for context-aware code generation and modification.
    """
    def __init__(self):
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.bb_workspace = os.getenv("BITBUCKET_WORKSPACE")
        self.bb_token = os.getenv("BITBUCKET_ACCESS_TOKEN")
        
        self._agent = _ADKAgent(self.gemini_api_key)
        self._bitbucket_client = _BitbucketClient(self.bb_workspace, self.bb_token)
        logging.info("CodeArchitectCLI initialized.")

    def learn(self, repo_list: str = None, ext: str = ".py"):
        """
        Scans Bitbucket repositories, chunks the code, and builds a vector index.
        :param repo_list: A comma-separated string of repository slugs to scan. 
                          If None, all repos in the workspace are scanned.
        :param ext: A comma-separated string of file extensions to scan (e.g., ".py,.js,.java").
        """
        logging.info("Starting the 'learn' process...")
        
        allowed_extensions = [e.strip() for e in ext.split(',')]
        logging.info(f"Scanning for file extensions: {allowed_extensions}")

        if repo_list:
            repos_to_scan = repo_list.split(',')
        else:
            logging.info(f"No repo list provided. Fetching all repos from '{self.bb_workspace}'...")
            repos_to_scan = self._bitbucket_client.get_all_repos()

        logging.info(f"Found {len(repos_to_scan)} repositories to scan.")
        
        all_docs = []
        total_files = 0
        for repo_slug in repos_to_scan:
            logging.info(f"Scanning repository: {repo_slug}")
            file_contents = self._bitbucket_client.get_file_contents_from_repo(repo_slug, allowed_extensions)
            for path, content in file_contents.items():
                doc = Document(text=content, metadata={"file_path": path, "repo": repo_slug})
                all_docs.append(doc)
            total_files += len(file_contents)

        if not all_docs:
            logging.warning("No documents were found to index.")
            return

        self._agent.llama_engine.create_index_from_nodes(all_docs)
        
        retriever = self._agent.llama_engine.index.as_retriever(similarity_top_k=10000)
        all_nodes = retriever.retrieve(" ")
        
        logging.info("--- Learn Summary ---")
        logging.info(f"Total files scanned: {total_files}")
        logging.info(f"Total code chunks (nodes) indexed: {len(all_nodes)}")
        logging.info("---------------------")

    def generate(self, prompt: str, output_dir: str):
        """
        Generates a new code file based on a prompt and learned context.
        :param prompt: The user's prompt describing the desired code.
        :param output_dir: The directory to save the generated file.
        """
        logging.info(f"Generating code for prompt: '{prompt}'")
        generated_code = self._agent.generate_code(prompt)
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        filename = "".join(c for c in prompt if c.isalnum() or c in " _-").rstrip()
        filename = filename.replace(" ", "_").lower()[:50] + ".py"
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(generated_code)
            
        logging.info(f"Generated code saved to: {output_path}")

    def update(self, filepath: str, prompt: str):
        """
        Modifies an existing local file based on a prompt and learned context.
        :param filepath: The absolute or relative path to the file to modify.
        :param prompt: The user's prompt describing the desired changes.
        """
        logging.info(f"Updating file '{filepath}' for prompt: '{prompt}'")
        modified_code = self._agent.update_code(filepath, prompt)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(modified_code)
            
        logging.info(f"Successfully updated file: {filepath}")

def cli():
    """CLI entry point."""
    try:
        fire.Fire(CodeArchitectCLI)
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)

if __name__ == "__main__":
    cli()