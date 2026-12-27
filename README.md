# MergeSE

[![CI](https://github.com/srlabUsask/MergeSE/actions/workflows/ci.yml/badge.svg)](https://github.com/srlabUsask/MergeSE/actions/workflows/ci.yml)

MergeSE merges fine-tuned code models, such as CodeBERT, GraphCodeBERT and
UniXcoder, into one model. It needs no training and, for most methods, no data.
You can score the merged model next to the originals, download it, or export it
to ONNX and TorchScript.

There are three ways to use it. They all run the same code.

- **In the browser** at [mergese.usask.ca](https://mergese.usask.ca). Nothing to install, no account.
- **On the command line**, for scripts, large models and full benchmarks.
- **On your own server**, with the same page and an HTTP API for your group.

![The Merge page: two clone detectors joined into one model](docs/images/merge.png)

MergeSE is described in our ASE 2026 Tool Track paper
([arXiv:2608.04181](https://arxiv.org/abs/2608.04181)).

## Your first merge

You need Python 3.10 or newer. A graphics card is not required. MergeSE is tested on
Linux with Python 3.10 to 3.14. On Windows, run the commands in
[WSL](https://learn.microsoft.com/windows/wsl/install). A Mac needs an Apple chip,
because PyTorch no longer supports the older ones.

```bash
git clone https://github.com/srlabUsask/MergeSE.git
cd MergeSE
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu    # with an NVIDIA card, leave this line out
pip install ".[datasets]"
```

To update MergeSE later, run `git pull` and [install it again](docs/CLI.md#update). After
`git pull` alone, the command `mergese` is still the old version.

This merges two public vulnerability detectors that were both fine-tuned from
CodeBERT, and scores the result. The first time, it downloads about 1.5 GB into
`~/.cache/huggingface`. If your home folder is too small for that, set `HF_HOME`
to another folder first.

```bash
mergese merge mahdin70/codebert-devign-code-vulnerability-detector \
              mrm8488/codebert-base-finetuned-detect-insecure-code \
    --base microsoft/codebert-base --method ties --output merged

mergese evaluate merged --task vulnerability_detection \
    --test-file "hf-dataset://google/code_x_glue_cc_defect_detection#split=test#columns=func,target" --limit 200
```

`merged` is an ordinary Hugging Face model folder:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained("merged")
tokenizer = AutoTokenizer.from_pretrained("merged")
```

If your models keep their classifier in a file of its own, such as `classifier_head.bin`,
this code would start with an untrained one. `merged/README.md` has the code that
fits your merge.

## Merge your own models

- **Same shape.** All models need the same architecture, number of layers and
  width. `mergese inspect MODEL_A MODEL_B --base BASE` tells you whether they fit.
- **Same base, ideally.** Give the model they were fine-tuned from with `--base`.
  If one of them started from another pre-trained model, name that one with
  `--source-base`, and its changes are measured from there.
- **Same kind of classifier, if you want one that is ready to use.** With the same
  number of classes, the classifiers are merged too. Otherwise MergeSE merges the
  shared encoder only, and you can score it with the classifier of one of the
  originals: `mergese evaluate merged --head-from MODEL_A ...`.

| Method | `--method` | What it does |
|---|---|---|
| TIES ([Yadav et al., 2023](https://arxiv.org/abs/2306.01708)) | `ties` | Drops each model's smallest changes, picks a direction per parameter by weighted majority, averages the models that agree. A good first choice. |
| DARE-TIES ([Yu et al., 2024](https://arxiv.org/abs/2311.03099)) | `dare-ties` | Drops part of the changes at random, scales up the rest, then applies TIES. |
| Average ([Ilharco et al., 2023](https://arxiv.org/abs/2212.04089)) | `average` | Weighted average of the changes. The baseline to beat. |
| PCB ([Du et al., 2024](https://arxiv.org/abs/2410.02396)) | `pcb` | Keeps the parameters that matter most to their own model and that the others agree with. |
| WUDI ([Cheng et al., 2025](https://arxiv.org/abs/2503.08099)) | `wudi` | Optimises each linear layer so that the models disturb each other less. Slow without a graphics card. |
| Layer swap | `architecture` | Takes a layer from another model only when that raises F1 on your labelled data. |

## Test data

A CSV file with a header row: `code,label` for one piece of code per row, or
`code1,code2,label` for pairs. Labels are whole numbers that start at 0. A dataset
on Hugging Face works too, as in the example above.

Three samples come with MergeSE, with 200 pairs of code each: `bundled://bigclonebench`,
`bundled://clcdsa` and `bundled://gptclonebench`. They are meant for trying things out.
Use the full benchmarks for numbers you publish. The
[command line reference](docs/CLI.md#test-data) describes the format in detail.

## Run the page yourself

```bash
docker compose up -d --build        # then open http://localhost:8765
```

Without Docker:

```bash
pip install ".[server,datasets]"
python server/app.py                # then open http://localhost:8765
```

To pick your own fine-tuned models on the page without uploading them, put them
into a folder called `checkpoints`, one subfolder for each, and name this folder
when you start the server:

```bash
MERGESE_CHECKPOINTS=checkpoints python server/app.py
```

With Docker, see [Offer your own models](docs/DEPLOY.md#offer-your-own-models).

Before you open a server to other people, read [docs/DEPLOY.md](docs/DEPLOY.md)
and [docs/SECURITY.md](docs/SECURITY.md).

## Documentation

- [Command line reference](docs/CLI.md): every command, option and file format.
- [Web page and API](docs/WEB.md): run it locally, call it from scripts.
- [Deployment](docs/DEPLOY.md) and [security](docs/SECURITY.md) for a public server.
- [What changed](CHANGELOG.md) between versions, including what changes results.
- [Contributing](CONTRIBUTING.md): set up, test, add a task or a method.

Something does not work? [Open an issue](https://github.com/srlabUsask/MergeSE/issues/new/choose).

## Cite

If you use the tool, please cite the tool paper:

```bibtex
@inproceedings{Roy2026MergeSE,
  author    = {Roy, Palash R. and Roy, Banani and Schneider, Kevin A. and Roy, Chanchal K.},
  title     = {{MergeSE}: Post-Hoc Model Merging for Software Engineering Tasks without Retraining},
  booktitle = {Proceedings of the 41st IEEE/ACM International Conference on Automated Software Engineering},
  series    = {ASE '26},
  year      = {2026},
  month     = oct,
  location  = {Munich, Germany},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  isbn      = {979-8-4007-2882-2},
  numpages  = {5},
  doi       = {10.1145/3832783.3834630},
  url       = {https://doi.org/10.1145/3832783.3834630},
  note      = {Preprint: \url{https://arxiv.org/abs/2608.04181}}
}
```

If you use the merging approach, please also cite the research paper behind it:

```bibtex
@inproceedings{Roy2026Unified,
  author    = {Roy, Palash R. and Roy, Banani and Schneider, Kevin A. and Roy, Chanchal K.},
  title     = {A Unified Model for Cross-Domain Clone Detection via Model Merging},
  booktitle = {Proceedings of the 41st IEEE/ACM International Conference on Automated Software Engineering},
  series    = {ASE '26},
  year      = {2026},
  month     = oct,
  location  = {Munich, Germany},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  numpages  = {13},
  doi       = {10.1145/3832783.3837415},
  url       = {https://doi.org/10.1145/3832783.3837415}
}
```

## License

Apache-2.0, see [LICENSE](LICENSE).
