#!/usr/bin/env python

"""Tests for the _CodeChunker class."""

import pytest
from llama_index.core.schema import Document

# Assuming the main script is in the path, otherwise adjust.
from code_architect.main import _CodeChunker


@pytest.fixture
def chunker():
    return _CodeChunker()


PYTHON_CODE = """
import os

class MyClass:
    def __init__(self, name):
        self.name = name

    def greet(self):
        print(f"Hello, {self.name}")

def my_function():
    return 42
"""

JAVA_CODE = """
package com.example;

import java.util.List;

public class MyClass {

    private final String name;

    public MyClass(String name) {
        this.name = name;
    }

    public void greet() {
        System.out.println("Hello, " + this.name);
    }
}
"""


def test_python_chunking(chunker):
    """Test that Python code is chunked into class and function nodes."""
    doc = Document(text=PYTHON_CODE, metadata={"file_path": "test.py"})
    nodes = chunker.get_nodes_from_documents([doc])
    
    # Expect 1 class and 3 functions = 4 nodes
    assert len(nodes) == 4
    
    node_types = {node.metadata['type'] for node in nodes}
    assert "ClassDef" in node_types
    assert "FunctionDef" in node_types

def test_java_chunking(chunker):
    """Test that Java code falls back to a single chunk."""
    doc = Document(text=JAVA_CODE, metadata={"file_path": "test.java"})
    nodes = chunker.get_nodes_from_documents([doc])
    
    # Expect 1 node for the whole file due to fallback
    assert len(nodes) == 1
    assert nodes[0].text == JAVA_CODE




def test_unsupported_language_chunking(chunker):
    """Test that unsupported languages fall back to a single chunk."""
    xml_code = "<root><item>Hello</item></root>"
    doc = Document(text=xml_code, metadata={"file_path": "test.xml"})
    nodes = chunker.get_nodes_from_documents([doc])
    
    # Expect 1 node for the whole file
    assert len(nodes) == 1
    assert nodes[0].text == xml_code
