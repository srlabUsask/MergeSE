# Web page and HTTP API

MergeSE has a web page on which people merge, test and download code models, and an HTTP API that does the
same for scripts. The page uses nothing but this API. Every job runs the [command line tool](CLI.md), so all
three give the same results.

- [Run it on your own computer](#run-it-on-your-own-computer)
- [What is on the page](#what-is-on-the-page)
- [Names of models and datasets](#names-of-models-and-datasets)
- [What you can upload](#what-you-can-upload)
- [HTTP API](#http-api)
- [Settings](#settings)

To run it for other people, read [DEPLOY.md](DEPLOY.md) and [SECURITY.md](SECURITY.md) as well.

---

## Run it on your own computer

### With Docker

```bash
git clone https://github.com/srlabUsask/MergeSE.git
cd MergeSE
docker compose up -d --build        # takes several minutes the first time
```

Then open <http://localhost:8765>. Only your own computer can reach this address.
`docker compose logs -f` shows what the server does, and `docker compose down` stops it. Your files stay.
To update, run `git pull` and `docker compose up -d --build`.

### With Python

You need Python 3.10 or newer. On Windows, use Docker, or run the commands in
[WSL](https://learn.microsoft.com/windows/wsl/install).

```bash
git clone https://github.com/srlabUsask/MergeSE.git
cd MergeSE
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.16"   # with an NVIDIA card: leave this out
pip install ".[server,datasets,export]"
python server/app.py
```

Then open <http://localhost:8765>. Press Ctrl+C to stop the server. `datasets` is there for test data from
Hugging Face and `export` for ONNX files. Without them, the page does not offer these two. If pip finds no
`onnxruntime` for a very new version of Python, leave `export` out. To update, run `git pull` and the `pip install`
lines again.

### If it does not start

| Message | What to do |
|---|---|
| `permission denied while trying to connect to the docker API` | Your user may not use Docker yet. Run `sudo usermod -aG docker $USER`, then log out and in again. |
| `range of CPUs is from 0.01 to 2.00` | MergeSE asks for 3 CPUs, and there are only 2. Name the right number: `MERGESE_CPUS=2 docker compose up -d --build`. To keep it, write `MERGESE_CPUS=2` into a file `.env` next to `docker-compose.yml`. |
| `address already in use` | Another program uses port 8765. With Python, choose another port: `MERGESE_PORT=8766 python server/app.py`. With Docker, see [Another port](#another-port). |
| `Another MergeSE server is using ...` | Two servers must not share their folders. Stop the first one, or give the second its own `MERGESE_ARTIFACTS` and `MERGESE_UPLOADS`. |
| `Error: MERGESE_...` | The server cannot work with the value of this [setting](#settings). The message says why. |

#### Another port

Create a file `docker-compose.override.yml` next to `docker-compose.yml`, and run `docker compose up -d`:

```yaml
services:
  mergese:
    ports: !override
      - "127.0.0.1:8766:8765"
```

`!override` needs Docker Compose 2.24.4 or newer. `docker compose version` shows yours.

---

## What is on the page

| Page | What you do there |
|---|---|
| Merge | Pick two or more models, see whether they fit together, choose a method and merge. |
| Evaluate | Score models side by side on the same labelled examples. |
| Results | Follow running jobs, read reports and logs, download, export to ONNX or TorchScript, delete. |
| Library | Upload models and test data, and see when they will be deleted. |
| Help | Methods, file formats and scores explained. |

The page also offers a few ready-made examples. It only shows those that work on this server.

---

## Names of models and datasets

The page and the API name models and datasets in the same way. We call such a name a reference.

| Model | Reference |
|---|---|
| On the Hugging Face Hub | `microsoft/codebert-base`, or the address of its page. The server downloads it when a job needs it. |
| Uploaded | `upload://<token>`. The token is in the answer to the upload. |
| Result of a job | `job://<id>/merged` for a merge, `job://<id>/exported` for an export in the Hugging Face format. |
| Provided by the operator | `server://<name>`, a folder in `MERGESE_CHECKPOINTS`. |

| Dataset | Reference |
|---|---|
| Sample that comes with MergeSE | `bundled://bigclonebench`, `bundled://clcdsa`, `bundled://gptclonebench`. 200 rows each. |
| Uploaded | `dataset://<token>` |
| On the Hugging Face Hub | `hf-dataset://<owner>/<name>`, see below, or the address of its page. |
| Provided by the operator | `server-dataset://<file.csv>`, a file in `MERGESE_DATASETS`. |

A Hugging Face dataset can take up to three options, each after a `#`:

```
hf-dataset://google/code_x_glue_cc_defect_detection#split=validation#columns=func,target
```

- `split`: which part to read. Without it: `test`.
- `columns`: the columns with the code, then the one with the label. Without it, the columns are found by
  their names: `code` or `func`, `code1` and `code2` or `func1` and `func2`, `label` or `target`.
- `config`: which subset, for datasets that have several.

The server reads the first 5,000 rows and no more (`MERGESE_HF_DATASET_MAX_ROWS`). If the dataset has more, a warning
in the report says so, and the command in `cli` has the same limit. If the operator chose a number below 5,000, the
command uses other rows than the server, because it picks them from the first 5,000. Datasets that need a program of
their own to be read are refused.

---

## What you can upload

**Models:** a zip file of the folder that `model.save_pretrained(...)` writes, or the files of that folder.
It needs `config.json` and `model.safetensors` (in one file, or in several with their index), and should
contain the tokenizer files. The model may sit in a subfolder. What is not part of the model, such as the
optimizer state of a training run, is left out and listed in the answer.

Weights as `pytorch_model.bin` and a classifier as `classifier_head.bin` are refused, because opening such a file can
run code. The error message shows how to convert them on your own computer.

**Test data:** a CSV file, alone or in a zip file. The first row names the columns:

```csv
code1,code2,label
"int add(int a, int b) { return a + b; }","int sum(int x, int y) { return x + y; }",1
"int add(int a, int b) { return a + b; }","void log(String s) { print(s); }",0
```

Use `code,label` for one piece of code per row. Labels are whole numbers that start at 0. A column `label_name` or
`label_text` can say what they mean ([how it is used](CLI.md#what-a-label-means)). Further columns are ignored.
Semicolons or tabs instead of commas are fine, and so are files saved by Excel as "CSV UTF-8". Every row is checked
during the upload, and an error names the row.

Uploads and results are deleted 48 hours after they were last used, unless the operator chose another time.

---

## HTTP API

### Basics

All addresses start with `/api`. Requests and answers are JSON, except for uploads (form data) and logs and
downloads. Times are seconds since 1970, sizes are bytes.

**Who you are.** A server can ask for a token (`GET /api/v1/config` says so in `require_auth`). Send it with
every request:

```
Authorization: Bearer <token>
```

Scripts use an API key, which the operator gives you ([how to create one](SECURITY.md#api-keys)). The page gets
a visitor token by itself. Each key and each visitor only sees their own uploads and jobs.

**Errors** always look like this. `hint` and `field` are only there when they help. If the field is a list, `index`
says which of its entries is meant, counted from 0:

```json
{
  "error": "There is no dataset called 'x' on this server.",
  "hint": "Use a name from the library.",
  "field": "dataset_ref"
}
```

| Status | Meaning |
|---|---|
| 400 | Something in the request is wrong. The message says what. |
| 401 | The token is missing, wrong or has expired. |
| 403 | This key was switched off, this server only accepts keys, or a download link has expired. Or the request comes from [another web page](#other-web-pages). |
| 404 | There is no such address, job or upload. You get the same answer for those of other people. |
| 405 | The address exists, but not with this method. |
| 409 | Not now: the job has not finished, or another job still needs these files. |
| 413 | Too large: the file, or everything you keep on this server together. |
| 429 | A limit is reached. The header `Retry-After` says after how many seconds to try again. |
| 500 | The server had a problem. The message holds a number that the operator can find in the log. |
| 503 | The server is starting, or something it depends on does not answer. Try again after `Retry-After` seconds. |
| 507 | The disk of the server is full. |

### A complete example

This uploads two models, merges them, waits, scores the result and downloads it. If something does not work, it says
what went wrong and stops. It needs `curl`, `jq` and `zip`.

Save it as `merge.sh` next to the folders of your models, `model_a` and `model_b`. Write the address of your server into
the first line. If it begins with `https://`, it has to do so here, too: with `http://`, you may only get a
`parse error`. If your server asks for a token, type `export MERGESE_KEY=<your key>`. Then start the script with
`bash merge.sh`.

The weights in both folders must be `.safetensors` files, and so must a classifier in a file of its own. If yours are
`pytorch_model.bin` or `classifier_head.bin`, `mergese export my_model --output model_a` makes such a folder.

```bash
SERVER=http://localhost:8765
KEY="Authorization: Bearer $MERGESE_KEY"
set -eo pipefail                    # stop at the first command that fails, also at one in front of a |

# Sends a request and prints one entry of the answer. If the answer is an error, prints its message and fails.
ask() {
    curl -sS -H "$KEY" "${@:2}" |
        jq -er 'if .error then "\(.error)\n\(.hint // "")\n" | halt_error else . end | '"$1"
}

# Starts a job and waits until it has ended. Its id is then in $JOB.
run() {
    local status=pending
    JOB=$(ask .job_id -H "Content-Type: application/json" -d "$2" $SERVER/api/$1)
    while [[ $status = pending || $status = running ]]; do
        sleep 2
        status=$(ask .status $SERVER/api/jobs/$JOB)
    done
    [[ $status = done ]] || { echo "Job $JOB: $status" >&2; return 1; }
}

zip -qrFS a.zip model_a             # FS: without the files of an older a.zip
zip -qrFS b.zip model_b
A=$(ask .ref -F file=@a.zip $SERVER/api/uploads)
B=$(ask .ref -F file=@b.zip $SERVER/api/uploads)

run merge '{"models": ["'$A'", "'$B'"], "base": "microsoft/codebert-base", "method": "ties"}'
MERGE=$JOB
run evaluate '{"model": "job://'$MERGE'/merged", "dataset_ref": "bundled://bigclonebench", "task": "clone_detection"}'
ask .result.f1 $SERVER/api/jobs/$JOB/result
curl -fsS -H "$KEY" -o merged.zip $SERVER/api/jobs/$MERGE/download
```

### All addresses

| Address | What it does |
|---|---|
| `GET /api/health` | Says whether the server runs, and its version. |
| `GET /api/v1/config` | What this server offers, and its limits. |
| `GET /api/tasks` | The tasks that `task` can name. |
| `GET /api/presets` | Ready-made examples that work on this server. |
| `GET /api/library` | All models and datasets you can use. |
| `POST /api/uploads` | Upload a model. |
| `DELETE /api/uploads/<token>` | Delete an uploaded model. |
| `POST /api/datasets` | Upload test data. |
| `DELETE /api/datasets/<token>` | Delete uploaded test data. |
| `POST /api/inspect` | Check whether models fit together. |
| `POST /api/merge` | Merge models. |
| `POST /api/evaluate` | Score a model on labelled examples. |
| `POST /api/export` | Convert a model to another format. |
| `GET /api/jobs` | Your jobs, newest first. |
| `GET /api/jobs/<id>` | One job. With `?log_offset=N` also its log from there on. |
| `GET /api/jobs/<id>/result` | The report of a finished job. |
| `GET /api/jobs/<id>/log` | The whole log, as text. |
| `GET /api/jobs/<id>/stream` | The log line by line while it is written, as server-sent events. |
| `POST /api/jobs/<id>/cancel` | Stop a job, whether it waits, downloads or computes. |
| `DELETE /api/jobs/<id>` | Delete a finished job and its files. |
| `GET /api/jobs/<id>/download` | The files of a finished job, as a zip file. |
| `POST /api/jobs/<id>/download-ticket` | A link to the download that works without a token for six hours. |
| `GET /api/v1/limits` | How many jobs you have left today. |
| `POST /api/v1/anon-token` | A token for a visitor of the page. |
| `POST /api/v1/keys` | For the operator: create an API key. |
| `DELETE /api/v1/keys/<client_id>` | For the operator: switch a key off. |
| `GET /api/uploads` | Your uploaded models. Newer programs use `/api/library`. |
| `GET /api/datasets` | Your uploaded test data. Newer programs use `/api/library`. |
| `GET /api/checkpoints` | The models of the operator. Newer programs use `/api/library`. |

`health`, `config`, `tasks`, `presets` and `anon-token` never need a token. `library` answers without one, too,
but then only with the sample datasets and suggestions (`"authenticated": false`).

### Start a job

Each of the four requests is answered at once with status 202:

```json
{"job_id": "317236492351", "status": "pending", "job": {"id": "317236492351", "...": "see below"}}
```

Fields without a remark are optional. `name` is there for all four: a title for the job, at most 200
characters. Fields that the server does not know are ignored, and `params` in the job shows what it understood.
A setting that the chosen method does not use is refused with status 400, unless it has its usual value. `task` and
`seed` are always accepted.

A layer swap or evaluation that would need several times the time limit of a job (`MERGESE_WORKER_TIMEOUT_SEC`) is
refused with status 400, and `hint` says how many rows would be possible. The server estimates this from the size of the
models and the number and length of the rows. With a graphics card, it does not.

**`POST /api/inspect`**

| Field | Value |
|---|---|
| `models` | List of 2 to 16 models. Required. |
| `base` | The model they were fine-tuned from. With it, their changes are compared, too. |
| `source_bases` | For models that were fine-tuned from different pre-trained models, as for a merge: one entry per model, `null` for "the same as `base`". Each model is then compared with its own. |

**`POST /api/merge`**

| Field | Value |
|---|---|
| `models` | List of 2 to 16 models. Required. |
| `base` | The pre-trained model to which the merged changes are added. For `architecture`: the fine-tuned model that the swap starts from, and whose classifier the result keeps. Required. |
| `method` | `ties` (default), `dare-ties`, `average`, `pcb`, `wudi` or `architecture` (called Layer swap on the page). |
| `source_bases` | For models that were fine-tuned from different pre-trained models: one entry per model, `null` for "the same as `base`". Not for `architecture`. |
| `weights` | How much each model counts: `[1, 1, 0.5]` or `"1,1,0.5"`. Default: all the same. Not for `architecture`. |
| `encoder_only` | `true` leaves the classifiers out, `false` insists on merging them. Default: merge them if all models have the same kind. Not for `architecture`, which keeps the classifier of the base. |
| `trim_percentile` | 0 to 99. For `ties` and `dare-ties`: percentage of the smallest changes that is ignored. Default: 20. |
| `drop_rate` | 0 to 0.99. For `dare-ties`: share of the changes that is dropped at random. Default: 0.3. |
| `seed` | 0 to 2,147,483,647. For `dare-ties`: the same number always drops the same changes. Default: 42. |
| `pcb_ratio` | 0.01 to 1. For `pcb`: share of the changes that is kept. Default: 0.1. |
| `pcb_lambda` | 0 to 1,000. For `pcb`: factor on the merged change. Default: 1. |
| `pcb_scope` | `global` (default) or `tensor`. For `pcb`: rank the changes over the whole model or within each tensor. |
| `wudi_steps` | 1 to 100,000. For `wudi`: steps for each layer. Default: 300. |
| `wudi_lr` | 1e-09 to 1. For `wudi`: learning rate. Default: 0.00001. |
| `eval_data` | Dataset that decides which layers to swap. Required for `architecture`. |
| `eval_limit` | 0 to 100,000. For `architecture`: number of rows to use, 0 for all. Picked like those of `limit` below. Default: 200. |
| `eval_batch_size` | 1 to 4,096. For `architecture`: rows that are scored together. Default: 16. |
| `eval_max_length` | 16 to 16,384. For `architecture`: longest example in tokens. Default: 256. |
| `task` | For `architecture`: decides the score to improve. One of `GET /api/tasks`. |

**`POST /api/evaluate`**

| Field | Value |
|---|---|
| `model` | The model to test. Required. |
| `dataset_ref` | The labelled examples. Required. |
| `task` | What the model was trained for. One of `GET /api/tasks`. Default: `clone_detection`. |
| `head_from` | A fine-tuned model whose classifier is put on top of `model`. For merged models without one. |
| `metric` | `auto` (default), `binary` (F1 of class 1) or `macro` (mean over all classes that occur among the labels or the answers). |
| `limit` | 0 to 1,000,000,000. Number of rows to use. They are picked at random, but always the same ones, so that scores can be compared. Default: 0, which means all. |
| `batch_size` | 1 to 4,096. Rows that are scored together. Default: 32. |
| `max_length` | 16 to 16,384. Longest example in tokens; what goes beyond is cut off. Default: 512, or less if the model cannot read that much. |

`dataset` and `test_file` are older names for `dataset_ref`.

**`POST /api/export`**

| Field | Value |
|---|---|
| `model` | The model to export. Required. |
| `format` | `huggingface` (default), `onnx` or `torchscript`. Each comes with the tokenizer, and with a README that has the Python code to use the model. |
| `max_length` | 16 to 16,384. For `onnx` and `torchscript`: length of the example with which the file is checked. |

### The job object

```json
{
  "id": "317236492351",
  "kind": "merge",
  "name": null,
  "title": "codebert_bcb + codebert_clcdsa (TIES)",
  "status": "done",
  "created_at": 1798237561.2,
  "started_at": 1798237573.4,
  "finished_at": 1798237583.0,
  "params": {"models": ["server://codebert_bcb", "server://codebert_clcdsa"], "base": "microsoft/codebert-base",
             "method": "ties", "trim_percentile": 20},
  "cli": "mergese merge ./codebert_bcb ./codebert_clcdsa --base microsoft/codebert-base --method ties --trim-percentile 20 --output merged",
  "error": null,
  "exit_code": 0,
  "output": {"ref": "job://317236492351/merged", "size": 499970809, "can_evaluate": true},
  "summary": {"can_evaluate": true, "warnings": 0, "head": "merged"},
  "has_result": true,
  "queue_position": null,
  "stage": null,
  "progress": null,
  "expires_at": 1798410383.0
}
```

| Field | Meaning |
|---|---|
| `status` | `pending`, `running`, `done`, `error` or `cancelled`. |
| `title` | The name you gave, or a description. That of a merge names all settings that are not the defaults, such as `codebert_bcb + codebert_clcdsa (TIES, trim 90%)`, and is numbered if you already have a job with this title. That of an evaluation names the rows, the tokens and the averaging if they are not the defaults, such as `codebert_bcb on CLCDSA (sample), 50 rows`. |
| `stage` | `queued`, `downloading` (from Hugging Face) or `running`. `null` once the job has ended. |
| `queue_position` | While it waits: 1 is next. |
| `progress` | While it runs, if known: `{"done": 3, "total": 12, "label": "Trying layer swaps"}`. |
| `params` | The settings, as the server understood them. |
| `cli` | The same job as a command for the command line. `./name` stands for a model or file that only this server has: put your own copy there. |
| `error` | Why it failed, in plain words. |
| `output` | For merges and exports: the reference for further jobs, the size, and whether it can be evaluated as it is. |
| `summary` | The main facts of the report, so that a list of jobs needs no further requests. For evaluations: `accuracy`, `precision`, `recall`, `f1`, `mode`, `positive_class`, `num_classes`, `n_examples`, `n_available` (the rows that these were picked from), `first_rows_only` (`true` if the dataset has more rows than the server read), `max_length` (the tokens really read), `head` (whose classifier), `doubt` (why the scores do not show how good the model is, or `null`; [the values](CLI.md#reports-progress-and-exit-codes)), `layers_chosen_on_this_data` (`true` if a layer swap chose layers of the model by their score on the same data, so that the scores are too good), `notes` (the warnings of the report) and `warnings` (how many these are). |
| `has_result` | Whether there is a report. |
| `expires_at` | When the job and its files will be deleted, or null while it runs and on a server that deletes nothing. Using the result in another job starts the time again. |

All of this changes in one step: a job that says `done` also has its `summary`, `output` and report.

Jobs survive a restart of the server. Those that were waiting or running at that moment end with an error that
says so.

### Follow a job

Ask `GET /api/jobs/<id>?log_offset=0` every second or two. The answer is the job object plus

```json
"log": {"text": "codebert_bcb is server://codebert_bcb\n...", "offset": 1851}
```

Send that `offset` with the next request to get only what is new. One answer holds at most 64 KB of the log.

`GET /api/jobs/<id>/stream` keeps the connection open instead and sends an event `{"line": "..."}` for each line,
and at last an event of the type `end` with `{"status", "exit_code"}`. Lines that start with a colon only show that
the connection is alive. A browser cannot send headers with such a request, so this is the only address that also
takes the token as `?token=`.

### Reports

`GET /api/jobs/<id>/result` gives `{"status": "done", "result": {...}}`. The result is the report that
`--json-out` writes on the command line ([described there](CLI.md#reports-progress-and-exit-codes)), with
references in place of folders. While there is none, the answer is a 409 that says why.

For a merge, `can_evaluate` says whether the new model can be scored as it is. If something other than a missing
classifier prevents that, `evaluate_problem` says what.

`hub_versions` says which version of each model and dataset from Hugging Face the job used, by its commit. The server
adds those of tokenizers that it got for models without one.

```json
"hub_versions": {
  "microsoft/codebert-base": "3b0952feddeffad0063f274080e3c23d75e7eb39",
  "hf-dataset://google/code_x_glue_cc_defect_detection": "69bd48c03223c2104342acd9a807caf61ac3efb8"
}
```

A download holds the model of a merge or export. For an inspection or evaluation, it holds the report and the
log.

### Upload

Send form data with the file in the field `file`. For a model, you can also send the files of its folder, up to
200, each in a field called `files`. Give them their path as their name (`my_model/checkpoint-500/config.json`) if the
folder has other folders inside: two files of the model with the same name are refused. The field `label` gives the
upload a name. Without it, the name of the zip file or folder is used.

```json
{
  "token": "5103e69e163a4501",
  "ref": "upload://5103e69e163a4501",
  "label": "codebert_bcb",
  "size": 499970809,
  "files": ["config.json", "merges.txt", "model.safetensors", "vocab.json"],
  "ignored": ["codebert_bcb/optimizer.pt"],
  "model": {"model_type": "roberta", "hidden_size": 768, "num_hidden_layers": 12, "vocab_size": 50265,
            "num_labels": 2, "label_names": null, "has_head": true, "head_kind": "separate",
            "recorded_base": "microsoft/codebert-base"}
}
```

If you already have a model with this name, `label` gets a number: `codebert_bcb 2`. The same goes for test data.

In `model`, a value is `null` when the files do not tell. `label_names` holds the names of the classes, such as
`{"0": "safe", "1": "vulnerable"}`, if `config.json` has some that say more than the numbers. `has_head` says
whether the model has a classifier, going by the names of its tensors. An evaluation looks closer and can still refuse
it. `head_kind` says where the classifier is: `inside` the weights of the model, or `separate`, in a file of its own
such as `classifier_head.safetensors`. A merge can only merge classifiers of one kind. `recorded_base` is the model
from which it was fine-tuned.

The answer for test data:

```json
{
  "token": "03b7fbfbeaae40b2",
  "ref": "dataset://03b7fbfbeaae40b2",
  "label": "my_pairs",
  "size": 734003,
  "columns": ["code1", "code2", "label"],
  "rows": 200,
  "kind": "pair",
  "label_counts": {"0": 100, "1": 100},
  "label_names": null,
  "ignored_columns": ["id"],
  "rows_preview": [{"code1": "int add(int a, ...", "code2": "int sum(int x, ...", "label": "1"}]
}
```

`kind` is `pair` or `single`. `label_names` holds what the column `label_name` or `label_text` calls the classes. It is
`null` if there is no such column, if a number has several names there, or if the names are only the numbers again. The
preview shows the first three rows, with long code cut short.

### Library

`GET /api/library` lists everything you can use in a request, with its reference in `ref`:

- `uploads`: your models, with `label`, `size`, `mtime`, `expires_at` and `model` (as above).
- `jobs`: models that your jobs made, with `label`, `size`, `kind`, `job_id`, `finished_at`, `expires_at`, `model`.
- `server`: models of the operator. `suggestions`: well-known models on Hugging Face. Without downloads, only those
  that the server already has.
- `datasets`: the same for test data, in `bundled`, `uploads`, `server` and `suggestions`. Where known, with
  `rows`, `kind`, `label_counts` and `label_names`. `only_here` is true for samples that the operator chose instead of
  those that come with MergeSE. Then `bundled://…` means something only on this server.
- `authenticated` and `max_upload_bytes`.

### Visitors, keys and limits

`POST /api/v1/anon-token` answers with `{"token", "expires_at", "renewed"}`. The page sends the solution of
Cloudflare's check as `cf_turnstile_response` if `GET /api/v1/config` says `turnstile_required`. To keep the same
workspace, it sends its old token as `renew`, which works until the files of the visitor would be deleted, and which
needs no new check. `"renewed": false` means that this is a new visitor with an empty workspace.

`GET /api/v1/limits` tells how many jobs you may start per day and at a time, and how many are left. The day
starts at midnight UTC. Without sign-in, it answers `{"auth": "disabled"}`.

`POST /api/v1/keys` takes `email`, `tier` and `daily_limit`, all optional, and needs the token of the
administrator. See [API keys](SECURITY.md#api-keys).

### Other web pages

A web page at another address can only use the API if the server allows that address. The operator adds it to
[`MERGESE_CORS_ORIGINS`](#address). For other pages, the browser keeps the answers to itself, and the server refuses to
change anything. [SECURITY.md](SECURITY.md#in-the-browser) says how far you can rely on that.

---

## Settings

The server reads its settings from environment variables when it starts. For the page on your own computer you
need none of them.

```bash
MERGESE_CHECKPOINTS=/srv/models python server/app.py
```

[DEPLOY.md](DEPLOY.md#settings) shows where to put them on a server. An empty value counts as "not set", except for
`MERGESE_REQUIRE_AUTH`: a slip there would open the server to everybody. For switches, write 1 or 0. A value that cannot
be used stops the server with a message that names it.

### Folders

| Variable | Default | Meaning |
|---|---|---|
| `MERGESE_ARTIFACTS` | `artifacts` | Jobs, results and accounts. The default is next to the program, or in `~/.mergese` if it was installed with pip and without the source code. |
| `MERGESE_UPLOADS` | `uploads` | Uploaded models and test data. Same default place. |
| `MERGESE_CHECKPOINTS` | not set | A folder with models that all visitors can use, one subfolder for each. It must not contain the folders for uploads and results. |
| `MERGESE_DATASETS` | not set | A folder with CSV files that all visitors can use. It must not contain them either. |
| `MERGESE_BENCHMARKS` | the ones that come with MergeSE | A folder with sample datasets and their `index.json`. Each entry of its list `benchmarks` needs a `name` and a `file`, as in [data/benchmarks/index.json](../data/benchmarks/index.json). Commands that MergeSE shows for the terminal name these files `./name.csv`, because other people do not have them. |
| `MERGESE_BIN` | `mergese.py` with the same Python | The command that runs the jobs. |

### Address

| Variable | Default | Meaning |
|---|---|---|
| `MERGESE_HOST` | `127.0.0.1` | Address to listen on. The default lets only this computer in, and without sign-in, `python server/app.py` then only answers at `localhost`, `127.0.0.1` and `[::1]`. To let others in, set `0.0.0.0`, and read [SECURITY.md](SECURITY.md) first. Behind a web server of your own, leave it as it is and switch sign-in on with `MERGESE_REQUIRE_AUTH=1`: MergeSE then answers at every name. The Docker image sets `0.0.0.0`; there, `ports` in `docker-compose.yml` decides who gets in. |
| `MERGESE_PORT` | `8765` | Port to listen on. |
| `MERGESE_BIND` | host and port from above | For gunicorn: anything its option `--bind` accepts, for example a Unix socket. |
| `MERGESE_THREADS` | `16` | Requests that are answered at the same time. `GUNICORN_THREADS` is an older name. |
| `MERGESE_MAX_SSE_STREAMS` | two less than the threads | Uploads, downloads and live logs that can be open at the same time. |
| `MERGESE_TRUSTED_PROXIES` | `127.0.0.0/8,::1` | Addresses of proxies in front of the server. Only these may say, in `X-Forwarded-For`, where a request comes from. |
| `MERGESE_CORS_ORIGINS` | not set | Addresses of other web pages that may use the API, separated by commas, such as `https://tools.example.edu`. `https://mergese.usask.ca` always may, and so may a page that you develop at `http://localhost:5173`. `*` lets all web pages in, see [SECURITY.md](SECURITY.md#in-the-browser). |
| `MERGESE_LOGLEVEL` | `info` | `debug`, `info`, `warning`, `error` or `critical`. |

There is always exactly one server process, because the jobs live in its memory. `MERGESE_WORKERS` has no effect.

### Jobs

| Variable | Default | Meaning |
|---|---|---|
| `MERGESE_MAX_CONCURRENT` | `2` | Jobs that run at the same time. |
| `MERGESE_MAX_QUEUE` | four times that | Jobs that wait or run, of all visitors together. More are refused with a 429. |
| `MERGESE_WORKER_THREADS` | the CPUs, divided by the jobs that run at the same time | Threads of one job. A CPU limit of Docker or systemd is taken into account. |
| `MERGESE_WORKER_TIMEOUT_SEC` | `3600` | Longest time a job may run, in seconds. |
| `MERGESE_WORKER_CPU_SEC` | the time limit, for all CPUs | Longest computing time in seconds, added up over all threads. 0 means no limit. |
| `MERGESE_WORKER_MAX_FILE_BYTES` | `21474836480` | Largest file that a job may write (20 GB). 0 means no limit. |
| `MERGESE_WORKER_AS_BYTES` | `0` | Largest address space of a job. 0 means no limit. PyTorch reserves much more than it uses, so limit the memory of the container instead. |
| `MERGESE_WORKER_MAX_NPROC` | `0` | Most processes and threads of the user that runs the server. 0 means no limit. Counts all programs of that user. |
| `MERGESE_WORKER_OFFLINE` | `1` | Jobs run without a network where the system allows that. See [SECURITY.md](SECURITY.md#what-a-job-can-do). |
| `MERGESE_MAX_LOG_BYTES` | `5242880` | Longest log of a job (5 MB). The rest is left out. |

### Uploads and disk space

| Variable | Default | Meaning |
|---|---|---|
| `MERGESE_MAX_UPLOAD_BYTES` | `3221225472` | Largest upload (3 GB). |
| `MERGESE_MAX_VISITOR_BYTES` | `21474836480` | What one visitor or key may keep on the server, uploads and results together (20 GB). What is still being uploaded or computed counts, too. 0 means no limit. Only with sign-in. |
| `MERGESE_MIN_FREE_BYTES` | `2147483648` | The server refuses uploads, downloads and jobs that would leave less free disk space (2 GB). |
| `MERGESE_MAX_UNCOMPRESSED_BYTES` | `12884901888` | Largest size of a zip file once it is unpacked (12 GB). |
| `MERGESE_MAX_ARCHIVE_ENTRIES` | `10000` | Most files in a zip file. |
| `MERGESE_MAX_COMPRESSION_RATIO` | `200` | Files that were compressed more than this are taken for an attack. |
| `MERGESE_UPLOAD_TTL_HOURS` | `48` | Hours after which uploads are deleted, counted from their last use. |
| `MERGESE_ARTIFACT_TTL_HOURS` | `48` | The same for jobs and their results. |
| `MERGESE_JANITOR` | `1` | 0 switches all automatic deletion off. The page and the API then name no time of deletion. |
| `MERGESE_JANITOR_INTERVAL` | `3600` | Seconds between two rounds of deletion. |
| `MERGESE_ALLOW_PICKLE_UPLOADS` | `0` | 1 accepts `.bin` weights. Opening them can run code, so only do this if you trust everybody who can upload. |
| `MERGESE_ALLOW_LOCAL_PATHS` | `0` | 1 lets requests name any folder of this computer. Only for a server that nobody else can reach. |

### Hugging Face

| Variable | Default | Meaning |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | Where downloaded models are kept. The Docker image sets `/data/hf`. `HF_HUB_CACHE` works, too. |
| `MERGESE_HF_AUTO_PREFETCH` | `1` | 0 switches downloads off. Then only models that are already in this folder can be used. `HF_HUB_OFFLINE=1` does the same. |
| `MERGESE_HF_PREFETCH_MAX_BYTES` | `5368709120` | Largest model that is downloaded (5 GB). 0 means no limit. |
| `MERGESE_HF_CACHE_MAX_BYTES` | `53687091200` | Size of all downloaded models (50 GB). Beyond it, MergeSE deletes those that it has not used for the longest time. 0 means no limit. It also deletes a version of a model once it has a newer one. Models that were there before MergeSE needed them always stay. |
| `MERGESE_HF_DATASET_MAX_ROWS` | `5000` | Most rows that are read from a dataset. They are kept for other jobs, as long as an upload (`MERGESE_UPLOAD_TTL_HOURS`). |
| `MERGESE_DOWNLOAD_TIMEOUT_SEC` | `1800` | Longest time for the downloads of one job, in seconds. |
| `MERGESE_HF_USE_TOKEN` | 1 without sign-in, 0 with it | Use the operator's own Hugging Face login (`HF_TOKEN` or `hf auth login`). It opens your private models to everybody who can use the server. |

Every job asks Hugging Face for the current version of the models and datasets it names, and downloads only what is
missing here. If Hugging Face cannot be reached, the job uses the copy that is here, and a warning in its report says so.
On a server without access to the internet, set `HF_HUB_OFFLINE=1`, so that no job waits for an answer.

### Sign-in

[SECURITY.md](SECURITY.md#who-may-use-the-server) explains how these belong together.

| Variable | Default | Meaning |
|---|---|---|
| `MERGESE_REQUIRE_AUTH` | `0` | 1 asks everybody for a token, and keeps their files apart. |
| `MERGESE_ADMIN_TOKEN` | not set | Secret with which you create API keys over the network. Not set: only on the server itself. |
| `MERGESE_DISABLE_ANON` | `0` | 1 lets only API keys in, for example when the server is misused. |
| `MERGESE_TURNSTILE_SITE_KEY` | not set | Cloudflare Turnstile checks that visitors are people. This is the public key... |
| `MERGESE_TURNSTILE_SECRET` | not set | ...and this the secret one. Set both or none. |
| `MERGESE_ANON_TTL_SEC` | `86400` | How long the token of a visitor is valid, in seconds. The page renews it by itself. |
| `MERGESE_ANON_DAILY_JOBS` | `30` | Jobs per day for a visitor. |
| `MERGESE_ANON_MAX_ACTIVE` | `2` | Jobs of a visitor that wait or run at the same time. |
| `MERGESE_KEY_DAILY_JOBS` | `100` | Jobs per day for a key of the tier `key`. |
| `MERGESE_KEY_MAX_ACTIVE` | `3` | Jobs at the same time for a key of the tier `key`. |
| `MERGESE_APPROVED_DAILY_JOBS` | `1000` | Jobs per day for a key of the tier `approved`. |
| `MERGESE_APPROVED_MAX_ACTIVE` | `5` | Jobs at the same time for a key of the tier `approved`. |
| `MERGESE_AUTH_DB` | `_auth/auth.db` in `MERGESE_ARTIFACTS` | The file with the API keys and job counts. |
| `MERGESE_AUTH_SECRET` | made once and kept next to that file | Secret with which visitor tokens are signed. |
