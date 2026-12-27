# Contributing

Bug reports, questions and pull requests are welcome.

## Report a bug

Use the [bug report form](https://github.com/srlabUsask/MergeSE/issues/new/choose). Include the command or the
steps on the page, the whole error message, and what `mergese --version` prints. Please report security problems
as [docs/SECURITY.md](docs/SECURITY.md) describes, not in a public issue.

## Set up

You need Python 3.10 or newer. Linux is what the server runs on and what we test on.

```bash
git clone https://github.com/srlabUsask/MergeSE.git
cd MergeSE
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch<2.16"
pip install -e ".[dev]"
```

## Test

| What | Command | Time |
|---|---|---|
| Functions and commands | `pytest -m "not e2e" -n 4` | 5 minutes |
| The whole tool: real commands, a real server | `pytest tests/e2e -n 4 --ignore tests/e2e/test_browser.py` | 4 minutes |
| The page in a real browser | `pytest tests/e2e/test_browser.py -n 4` | 10 minutes |
| The page's logic, with Node 22.7 or newer | `node --test tests/frontend/*.test.mjs` | 1 second |
| Style and types | `ruff check . && mypy` | 10 seconds |

The tests need no network and no graphics card. They train tiny models the first time and keep them in
`.pytest_cache`. The browser tests need two more steps once:

```bash
pip install -e ".[browser]"
playwright install --with-deps chromium
```

CI runs all of this on every pull request: the first line of the table with Python 3.10 to 3.14, the tests of the
commands and merge methods also with transformers 4.40 and 4.57, and the browser tests in Chromium, Firefox and WebKit,
the engine of Safari. To use another browser yourself, install it as above and set `MERGESE_E2E_BROWSER`, for example
`MERGESE_E2E_BROWSER=webkit pytest tests/e2e/test_browser.py`.

## Where things are

| Path | What it does |
|---|---|
| `mergese.py` | The commands and the merge methods |
| `mergese_models.py` | Opens, runs and writes model folders. All differences between checkpoints are handled here |
| `mergese_data.py` | Reads test data: CSV files, samples, datasets on Hugging Face |
| `mergese_tasks.py` | The list of tasks |
| `server/` | The HTTP API. It runs the commands above as jobs and never merges anything itself |
| `frontend/` | The page: plain HTML, CSS and JavaScript modules, no build step |
| `deploy/` | nginx, systemd and set-up scripts for a public server |
| `tests/e2e/` | What a user may rely on. A change that breaks one of these tests changes a promise |

## Send a change

- For anything bigger than a small fix, open an issue first, so that we can agree on it before you spend time.
- Fix a bug together with a test that fails without the fix.
- If the change affects results or how people use MergeSE, add a line to [CHANGELOG.md](CHANGELOG.md) and update
  the page in `docs/` that describes it.
- New dependencies need a reason.

### Add a task

Add a `register(TaskSpec(...))` block to `mergese_tasks.py`: its name, whether it reads single pieces of code or pairs,
and how it is scored. The command line and the HTTP API pick it up from there. Add it to the table of tasks in
`docs/CLI.md`, too. The page only uses the tasks that `data/benchmarks/index.json` names for its samples.

### Add a merge method

1. Write the function in `mergese.py`, next to the others. `average_merge` is the shortest example. It gets the base,
   what each model changed, the weights, its own settings, and `progress_cb`. It returns the merged tensors and numbers
   for the report. Let `_merge_each` go through the tensors one by one, so that large models fit in memory. Of the
   weights, only the ratios may count, so take `_shares(weights)`.
2. Add the function to `_METHODS`, with the names of its settings in the order in which it takes them. Now
   `mergese merge --method` knows it.
3. For each new setting, say in `_LIMITS` what it may be and in `_DEFAULTS` what it is when nobody gives it. Add it to
   `merge_checkpoints`, as a parameter, and to `cmd_merge`, as a line `@_setting(...)`.
4. For the page and the HTTP API, add the method to `METHODS` in `server/submit.py` and in `frontend/js/rules.js`, and
   to the table of fields in `docs/WEB.md`. A new setting goes into the same table in `WEB.md`, into `SETTINGS` in
   `rules.js`, and into four tables in `submit.py`: `_FIELDS`, `_NUMBERS`, `_DEFAULTS`, and `_IN_TITLE`, which says how
   the name of a merge mentions it. If it is not a number, it gets a line in `_merge` instead of one in `_NUMBERS`,
   like `pcb_scope`.
5. Test it against numbers worked out by hand, as in `tests/test_merge_math.py`. Add it to `METHODS` in
   `tests/test_engine_merge.py`, `tests/e2e/test_cli_merge.py` and `tests/e2e/test_merge_functions.py`, and to
   `SETTINGS` in the first of them. These files hold the tests that every method has to pass.
6. Describe the method and its options in `docs/CLI.md`, and the method in `README.md` and on the help page in
   `frontend/index.html`.

If you forget one of the tables in steps 4 to 6, `pytest tests/test_server_jobs.py tests/test_server_docs.py
tests/test_engine_docs.py tests/test_engine_merge.py` names it.

## For maintainers: refresh the locked versions

`requirements.lock` holds the exact versions that the Docker image installs. CI tests them with Python 3.11. They stay
as they are until somebody refreshes the file, so a security fix in one of these packages does not reach any server
with Docker before that. Do it

- when the weekly run of [Security](https://github.com/srlabUsask/MergeSE/actions/workflows/security.yml) fails,
  because one of these versions has a known weakness. GitHub tells the person who last changed the line with `cron`
  in `.github/workflows/security.yml`.
- before each release.

```bash
pip install uv
uv pip compile requirements.txt -o requirements.lock --upgrade --generate-hashes \
    --python-version 3.11 --python-platform x86_64-manylinux_2_28 --torch-backend cpu
```

To renew only one package, write `--upgrade-package NAME` instead of `--upgrade`. Then open a pull request, so that CI
tests the new versions and builds the image. If there is no version without the weakness yet, the comments in
`.github/workflows/security.yml` say what to do.

## License

Apache-2.0. Contributions are accepted under the same license.
