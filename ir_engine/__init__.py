"""Information Retrieval engine package for Assignment 1."""

from .preprocessing import Preprocessor, compare_stem_vs_lemma
from .indexing import InvertedIndex, BiwordIndex, PositionalIndex
from .trees import BinarySearchTree, BTree, compare_tree_performance
from .tolerant import TolerantRetriever
from .loaders import load_documents_from_paths, load_uploaded_files

__all__ = [
    "Preprocessor",
    "compare_stem_vs_lemma",
    "InvertedIndex",
    "BiwordIndex",
    "PositionalIndex",
    "BinarySearchTree",
    "BTree",
    "compare_tree_performance",
    "TolerantRetriever",
    "load_documents_from_paths",
    "load_uploaded_files",
]
