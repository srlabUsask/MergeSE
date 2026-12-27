"""End-to-end acceptance tests: a real server, real HTTP, real command-line runs, tiny real models.

    pytest tests/e2e -n 6          (about 80 seconds; needs pytest-xdist and onnxruntime, no network, no GPU)

The tests check what docs and the agreed interface promise, not how the code does it. MergeSE is not mocked
and never imported into the tests; it runs in processes of its own. To test another checkout or interpreter:

    MERGESE_E2E_ROOT=/path/to/checkout MERGESE_E2E_PYTHON=/path/to/python pytest tests/e2e -n 6

The first run trains the tiny models (ten seconds) and keeps them in pytest's cache folder.
"""
