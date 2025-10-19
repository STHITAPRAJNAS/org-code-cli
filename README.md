# CodeArchitectCLI

A CLI for context-aware, multi-language code generation and modification. This tool learns the patterns from your codebase to generate new code that matches your existing style and architecture.

This project uses `uv` for high-performance package management.

## Installation

1.  **Install `uv`** (if you don't have it):
    ```bash
    pip install uv
    ```

2.  **Create a Virtual Environment** and activate it:
    ```bash
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install the Package**:
    ```bash
    uv pip install -e .
    ```

## Configuration

1.  Create a `.env` file from the example template:
    ```bash
    cp .env.example .env
    ```
2.  Edit the `.env` file and add your secret keys for the Gemini API and Bitbucket.

## Usage

### 1. Learn from Repositories

First, teach the agent about your codebase. You can specify repositories and file types.

```bash
# Learn from Python and Java files in specific repos
code-architect learn --repo_list="my-python-service,my-java-library" --ext=".py,.java"

# Learn from all repos in the workspace (only scanning .tsx files)
code-architect learn --ext=".tsx"
```

### 2. Generate New Code

```bash
code-architect generate "Create a Java utility class for string manipulation" "output/"
```

### 3. Update Existing Code

```bash
code-architect update "src/main/java/com/example/MyClass.java" "Add a new method to calculate the factorial of a number"
```

---

## Local Development Setup

If you want to contribute to the development of this tool, follow these steps.

1.  **Install `uv`**:
    ```bash
    pip install uv
    ```

2.  **Create a Virtual Environment** and activate it:
    ```bash
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install Development Dependencies**:
    This command installs the core package plus development tools like `pytest`.
    ```bash
    uv pip install -e ".[dev]"
    ```

## Running Tests

This project uses `pytest` for testing. The tests are located in the `tests/` directory.

To run the test suite, execute the following command from the root of the project:

```bash
pytest
```
