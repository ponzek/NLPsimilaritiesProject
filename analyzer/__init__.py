"""Academic Manuscript Similarity Analyzer."""

try:
    import faiss  # noqa: F401 - preload FAISS before PyMuPDF/ONNX/PyTorch DLLs on Windows
except ImportError:
    pass
