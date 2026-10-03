# Native engine activation smoke

This example executes a real CPU C++/CMake build, derives a separate input
representation, runs an external fixed correctness evaluator, publishes a
validation receipt and reuses the verified cached artifact on a second run.
It does not call an LLM, use a GPU, exercise Coordinator KEEP or benchmark
inference. Its `items/s` includes process startup and is not a performance claim.

From the Hyperloom checkout, with Python dependencies available and local
`git`, `bash`, `cmake`, `c++` and `python3`:

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python examples/native-engine-smoke/demo.py --output /tmp/hyperloom-native-smoke
```

The output directory must not exist. The demonstration creates only files
inside it and never installs software. `first/` and `reuse/` contain the report,
receipt and runtime provenance; `cache/` contains build/prepack logs and artifacts.
The cache directories stay where they were built, preserving embedded RPATHs.

For a real workload, replace the fixture source and evaluator with your engine
and independent model correctness/measurement contract. See
[Native engine campaigns](../../docs/how-to/optimize-native-engine.md).
