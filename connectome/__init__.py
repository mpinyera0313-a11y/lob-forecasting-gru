"""Shared code for training, validation and export.

Single source of truth for data access, feature transforms and the model
definition. Inference ships only the exported ONNX graph, so anything that
must match between training and inference lives inside the model here.

Run all entry points from the project root with ``python -m ...`` so that
both this package and the organisers' ``utils.py`` are importable.
"""
