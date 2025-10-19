# src/code_architect/main.py

import os
import ast
import sys
from typing import List, Dict

import fire
import requests
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.syntax import Syntax

from dotenv import load_dotenv
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import NodeParser
from llama_index.core.schema import BaseNode
from llama_index.embeddings.google import GeminiEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

# Official Google Agent Development Kit components
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

from .prompts import get_generate_prompt, get_update_prompt

# --- CONFIGURATION ---
load_dotenv()
console = Console()

# --- ARCHITECTURAL COMPONENTS ---

class _BitbucketClient:
    """Handles interactions with the Bitbucket Cloud API."""
    def __init__(self, workspace: str, access_token: str):
        self.base_url = f"https://api.bitbucket.org/2.0/repositories/{workspace}"
        self.headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json"
        }

    def get_all_repos(self) -> List[str]:
        repos = []
        url = self.base_url
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
            task = progress.add_task("Fetching repositories...", total=None)
            while url:
                try:
                    response = requests.get(url, headers=self.headers)
                    response.raise_for_status()
                    data = response.json()
                    repos.extend([repo['slug'] for repo in data.get('values', [])])
                    url = data.get('next')
                except requests.exceptions.RequestException as e:
                    console.print(f"[bold red]Error fetching repositories: {e}[/bold red]")
                    return []
        return repos

    def get_file_contents_from_repo(self, repo_slug: str, allowed_extensions: List[str]) -> Dict[str, str]:
        files_content = {}
        src_url = f"{self.base_url}/{repo_slug}/src"
        try:
            response = requests.get(src_url, headers=self.headers, params={'pagelen': 50})
            response.raise_for_status()
            for item in response.json().get('values', []):
                if item['type'] == 'commit_file' and any(item['path'].endswith(ext) for ext in allowed_extensions):
                    file_path = item['path']
                    file_content_response = requests.get(item['links']['self']['href'], headers=self.headers)
                    if file_content_response.status_code == 200:
                        files_content[file_path] = file_content_response.text
        except requests.exceptions.RequestException as e:
            console.print(f"[bold red]Could not fetch source for repo '{repo_slug}': {e}[/bold red]")
        return files_content

class _CodeChunker(NodeParser):
    """A custom code chunker that uses AST for Python."""
    def _parse_nodes(self, nodes: List[BaseNode], **kwargs) -> List[BaseNode]:
        all_new_nodes = []
        for source_node in nodes:
            if source_node.metadata.get("file_path", "").endswith(".py"):
                try:
                    all_new_nodes.extend(self._get_python_nodes(source_node))
                except (SyntaxError, AttributeError):
                    all_new_nodes.append(source_node)
            else:
                all_new_nodes.append(source_node)
        return all_new_nodes

    def _get_python_nodes(self, source_node: BaseNode) -> List[BaseNode]:
        tree = ast.parse(source_node.get_content())
        new_nodes = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                chunk_content = ast.unparse(node)
                new_node = Document(
                    text=chunk_content,
                    metadata={"file_path": source_node.metadata["file_path"], "type": type(node).__name__}
                )
                new_nodes.append(new_node)
        return new_nodes

class _LlamaIndexEngine:
    """Manages the LlamaIndex RAG pipeline."""
    def __init__(self, gemini_api_key: str):
        faiss_index = faiss.IndexFlatL2(768)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        embed_model = GeminiEmbedding(model_name="models/embedding-004", api_key=gemini_api_key)
        self.index = VectorStoreIndex([], storage_context=storage_context, embed_model=embed_model, node_parser=_CodeChunker())

    def add_documents(self, docs: List[Document]):
        self.index.insert_nodes(docs)

    def query(self, query_str: str) -> str:
        query_engine = self.index.as_query_engine(similarity_top_k=7)
        retrieved_nodes = query_engine.query(query_str).source_nodes
        return "\n\n---\n\n".join([node.get_content() for node in retrieved_nodes])

# --- GOOGLE ADK AGENT IMPLEMENTATION ---

class _ADKAgent:
    """Agent built using the official Google Agent Development Kit."""
    def __init__(self, llama_engine: _LlamaIndexEngine, gemini_api_key: str):
        os.environ["GOOGLE_API_KEY"] = gemini_api_key

        def retrieve_code_context(query: str) -> str:
            """Retrieves relevant code snippets and patterns from the indexed codebase given a query."""
            return llama_engine.query(query)

        agent = Agent(
            model="gemini-1.5-pro-latest",
            tools=[retrieve_code_context],
        )
        self.runner = InMemoryRunner(agent=agent)

    def _run_agent(self, prompt: str) -> str:
        with console.status("[bold green]CodeArchitect is thinking...[/bold green]"):
            events = self.runner.run(
                user_id="cli_user",
                session_id="cli_session",
                new_message=types.Content(parts=[types.Part(text=prompt)])
            )
            for event in events:
                if event.author == 'model' and event.content and event.content.parts:
                    return event.content.parts[0].text
        return ""

    def run_generate(self, user_prompt: str) -> str:
        # The ADK will automatically place the tool output in the prompt where {tool_name} is found.
        full_prompt = get_generate_prompt(user_prompt, context_str="{retrieve_code_context}")
        return self._run_agent(full_prompt)

    def run_update(self, user_prompt: str, existing_code: str) -> str:
        query = user_prompt + "\n\n" + existing_code
        # The ADK prompt will be filled with the output of the tool when the tool is called with the `query` argument.
        full_prompt = get_update_prompt(user_prompt, existing_code, context_str=f"{{retrieve_code_context(query='{query}')}}")
        return self._run_agent(full_prompt)

# --- CLI ---

class CodeArchitectCLI:
    """A mature, context-aware CLI for code generation and modification."""
    def __init__(self):
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.bb_workspace = os.getenv("BITBUCKET_WORKSPACE")
        self.bb_token = os.getenv("BITBUCKET_ACCESS_TOKEN")
        if not all([self.gemini_api_key, self.bb_workspace, self.bb_token]):
            console.print("[bold red]Error: Required environment variables are not set.[/bold red]")
            sys.exit(1)
        self._llama_engine = _LlamaIndexEngine(self.gemini_api_key)
        self._bitbucket_client = _BitbucketClient(self.bb_workspace, self.bb_token)
        self._agent = _ADKAgent(self._llama_engine, self.gemini_api_key)
        console.print("[bold green]CodeArchitectCLI initialized.[/bold green]")

    def learn(self, repo_list: str = None, ext: str = ".py,.java"):
        allowed_extensions = [e.strip() for e in ext.split(',')]
        repos_to_scan = repo_list.split(',') if repo_list else self._bitbucket_client.get_all_repos()
        
        all_docs = []
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total}")) as progress:
            repo_task = progress.add_task("Fetching Repos", total=len(repos_to_scan))
            for repo_slug in repos_to_scan:
                progress.update(repo_task, description=f"Fetching [bold cyan]{repo_slug}[/bold cyan]")
                file_contents = self._bitbucket_client.get_file_contents_from_repo(repo_slug, allowed_extensions)
                for path, content in file_contents.items():
                    all_docs.append(Document(text=content, metadata={"file_path": path, "repo": repo_slug}))
                progress.advance(repo_task)

        if not all_docs:
            console.print("[bold yellow]No documents found to index.[/bold yellow]")
            return

        with console.status("[bold green]Building knowledge index...[/bold green]"):
            self._llama_engine.add_documents(all_docs)

        table = Table(title="Learn Process Summary")
        table.add_column("Item", style="cyan")
        table.add_column("Value", style="magenta")
        table.add_row("Total Files Scanned", str(len(all_docs)))
        console.print(table)

    def generate(self, prompt: str, output_dir: str):
        console.print(f"Generating new file for prompt: '[bold cyan]{prompt}[/bold cyan]'")
        generation = self._agent.run_generate(prompt)
        
        if "```" in generation:
            generation = generation.split("```")[1].lstrip("python\n").lstrip("java\n")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        filename = "".join(c for c in prompt if c.isalnum() or c in " _-").rstrip().replace(" ", "_").lower()[:50] + ".py"
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(generation)
        
        console.print(f"\n[bold green]Generated code saved to:[/bold green] {output_path}")
        console.print(Syntax(generation, "python", theme="monokai", line_numbers=True))

    def update(self, filepath: str, prompt: str):
        console.print(f"Updating file [bold cyan]{filepath}[/bold cyan] for prompt: '[bold cyan]{prompt}[/bold cyan]'")
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                existing_code = f.read()
        except FileNotFoundError:
            console.print(f"[bold red]Error: File not found at {filepath}[/bold red]")
            return

        generation = self._agent.run_update(prompt, existing_code)

        if "```" in generation:
            generation = generation.split("```")[1].lstrip("python\n").lstrip("java\n")

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(generation)

        console.print(f"\n[bold green]Successfully updated file:[/bold green] {filepath}")
        console.print(Syntax(generation, "python", theme="monokai", line_numbers=True))

def cli():
    """CLI entry point."""
    fire.Fire(CodeArchitectCLI)

if __name__ == "__main__":
    cli()
