# Submission package

Source of the files uploaded in the ZIP. `solution.py` is a model-agnostic stateful ONNX loop
(numpy + onnxruntime only); every feature transform lives inside `model.onnx`.

Don't zip this folder by hand. Build it:

```bash
python -m scripts.build_submission --run training/runs/<run>
python -m validation.parity --submission dist/submission_<run>.zip
python -m validation.bench  --submission dist/submission_<run>.zip
```

The build copies the run's `model.onnx` here (git-ignored), checks imports, and writes
`dist/submission_<run>.zip` with `solution.py` at the root plus `MODEL_INFO.json`.
