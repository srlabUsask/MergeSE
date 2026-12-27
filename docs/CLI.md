# MergeSE CLI

`mergese` merges fine-tuned code models (CodeBERT, GraphCodeBERT, UniXcoder, CodeT5 encoders, ...)
into one model **without any training data**. It also tests the result on your own labelled
examples and exports it for use elsewhere.

A typical session:

```bash
# Do these models fit together?
mergese inspect ./codebert_bcb ./codebert_clcdsa --base microsoft/codebert-base

# Merge them
mergese merge ./codebert_bcb ./codebert_clcdsa --base microsoft/codebert-base --output ./merged

# How good is the result?
mergese evaluate ./merged --test-file test.csv

# Use it elsewhere
mergese export ./merged --format onnx --output merged_onnx/
```

Contents: [Installation](#installation) ·
[Which models can be merged](#which-models-can-be-merged) ·
[inspect](#mergese-inspect) · [merge](#mergese-merge) · [evaluate](#mergese-evaluate) ·
[export](#mergese-export) · [tasks](#mergese-tasks) ·
[Reports and exit codes](#reports-progress-and-exit-codes) · [Python](#use-from-python) ·
[Troubleshooting](#troubleshooting) · [Citing](#citing)

---

## Installation

### Option A - install as a package (recommended)

```bash
git clone https://github.com/srlabUsask/MergeSE.git
cd MergeSE

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# The CPU-only build of PyTorch keeps the install small. Skip this line to get
# the default build, which supports NVIDIA GPUs. On Linux it downloads almost 3 GB more.
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.16"

pip install .
```

This gives you the `mergese` command:

```bash
mergese --version
mergese --help
mergese merge --help
```

Two features need more packages:

```bash
pip install ".[export]"         # to write ONNX files, and to check them
pip install ".[datasets]"       # to read test data from Hugging Face
```

### Option B - run directly from source

```bash
git clone https://github.com/srlabUsask/MergeSE.git
cd MergeSE

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.16"    # or skip this line, see option A

pip install -r requirements.txt    # also what exports, data from Hugging Face and the web server need
python mergese.py --help
```

This way there is no command `mergese`. Write `python mergese.py` where this page or a message says `mergese`. In
another folder, write the path as well, for example `python ~/MergeSE/mergese.py`.

### Update

```bash
cd MergeSE
source .venv/bin/activate
git pull
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.16"    # if you used this line before
pip install .                      # the same as before, for example ".[export]"
mergese --version                  # must say 2.1.0 or higher
```

`git pull` alone is not enough. `pip install .` makes a copy of the program, and the command `mergese` runs
this copy until you install again. If you run MergeSE from its source (option B), use
`pip install -r requirements.txt` in place of `pip install .`.

### Requirements

- Linux, which is what MergeSE is tested on. On Windows, use
  [WSL](https://learn.microsoft.com/windows/wsl/install). A Mac needs an Apple chip, because PyTorch no longer
  supports the older ones.
- Python 3.10 or newer. MergeSE is tested with Python 3.10 to 3.14.
- PyTorch 2.6 to 2.15. Later versions work too, except that they can no longer
  [open old weight files](#is-in-pytorchs-old-file-format) or write TorchScript.
- transformers 4.40 or newer. With 5.4 to 5.8, PyTorch cannot write ONNX or TorchScript files. With 4.54 to 4.57, it
  cannot do it for models like GPT-2.
- safetensors, sentencepiece, protobuf, click, rich, numpy

A GPU is optional. It helps most with `--method wudi` and with large test files.

---

## Which models can be merged

Merging works tensor by tensor, so all models and their base need **the same architecture**: the same
type, number of layers, hidden size, attention heads and feed-forward size. CodeBERT, GraphCodeBERT and
UniXcoder are all RoBERTa models of one size and can be merged with each other. The tasks the models
were trained for do not matter.

A model is a folder, a Hugging Face id such as `microsoft/codebert-base`, or the address of its page there.
If it lies in a folder of that page, for example in `checkpoint-500`, download this folder first.
A folder needs a `config.json` and the weights, as `model.safetensors` or `pytorch_model.bin`, in one file or
several.
The trained classifier can be in two places:

- **inside the model**, as `AutoModelForSequenceClassification` saves it;
- **in a separate file**, `classifier_head.safetensors` or `classifier_head.bin`. This is one linear
  layer that reads the last hidden state of the first token. The safetensors file holds `weight` and
  `bias`, and `num_labels` and `dropout` as metadata. The `.bin` file holds the state dict of the layer, or a
  dictionary with it as `classifier`, `num_labels` and `dropout`.

A folder also needs the tokenizer files that the model was trained with. If your training script did not save them,
copy those of the model that yours was fine-tuned from, and leave none out: all that it has of `tokenizer_config.json`,
`special_tokens_map.json`, `added_tokens.json`, `tokenizer.json`, `vocab.json`, `merges.txt`, `vocab.txt`, `bpe.codes`
and `*.model`. If they are missing or cannot be read, MergeSE uses the tokenizer of that model and says so, provided
that your files name the model and it is on Hugging Face.

Tensor names may differ: a `roberta.` or `module.` prefix, or LayerNorms stored as `gamma` and `beta`,
are translated. If a tensor is left out and that can change the scores, there is a warning that names it. The
report of a merge says what else was left out, and why.

LoRA adapters have to be merged into their base model first (in peft: `merge_and_unload()`). Quantized models, with 8 or
4 bits for each number, cannot be used. After a training with QLoRA, load the base model without `load_in_4bit` or
`load_in_8bit`, merge the adapter into it and save the result.

Entries of `config.json` that only say how a model was run, such as the kind of attention, change nothing. MergeSE runs all
models in the same way.

### Checkpoints of LineVul, CodeXGLUE and other training scripts

Some training scripts put a whole transformers model into a class of their own and save everything. The files of
LineVul then hold two encoders and two classifiers, and only one of each was trained. MergeSE finds out which:
transformers starts every bias at exactly 0, and most trainings change that. It uses the trained parts and names the
others in a warning.

For clone detection, the scripts of CodeXGLUE and GraphCodeBERT train a classifier that reads two pieces of code side by
side. MergeSE cannot run it, so it refuses to score such a model. The encoder can be merged.

These scripts save only the weights, in a file such as `model.bin`. Make a folder for it, put it there as
`pytorch_model.bin`, and copy `config.json` and the tokenizer files of the pre-trained model next to it.

Other scripts save the weights in one file with the number of the epoch and the state of the optimizer, such as
`{"epoch": 3, "model_state_dict": ..., "optimizer_state_dict": ...}`. The `.ckpt` files of PyTorch Lightning are like
this, too. Use such a file in the same way. MergeSE takes the weights out of it and says so. If several entries hold
weights, the message shows how to save the right one alone.

If the script also saved its arguments, a score of NumPy or other Python objects, MergeSE does not open the file, because
that can run code. For a file that you trust, the message shows how to save the weights alone. If the script saved the
whole model with `torch.save(model, ...)`, write `.state_dict()` there in place of `["model_state_dict"]`.

If a file holds two trained encoders and only one of them fits `config.json`, MergeSE uses that one. This is how it
tells a small model from the large one that it learned from. If it cannot tell, it stops, because nothing shows which
encoder your script uses. Of two trained classifiers it uses neither, so only the encoder can be merged. Look up in
your script which part counts, and leave the other one out. The following code leaves out an encoder whose names start
with `roberta.`. The old file can stay, because MergeSE prefers `model.safetensors`:

```python
import torch
from safetensors.torch import save_file

folder = "./two_encoders"
weights = torch.load(f"{folder}/pytorch_model.bin", weights_only=True, map_location="cpu")
weights = weights.get("model_state_dict", weights)      # your script may use another name, such as "state_dict"
kept = {name: tensor.clone() for name, tensor in weights.items() if not name.startswith("roberta.")}
save_file(kept, f"{folder}/model.safetensors", metadata={"format": "pt"})
print(f"Kept {len(kept)} of {len(weights)} tensors")
```

MergeSE can use two kinds of classifiers: those of `AutoModelForSequenceClassification`, and one linear layer that
reads the first token. If your script trained such a layer, write it to a file of its own. The checkpoint does not
tell what the layer reads, so look that up in your script first:

```python
import torch
from safetensors.torch import save_file

folder = "./linear_classifier"
weights = torch.load(f"{folder}/pytorch_model.bin", weights_only=True, map_location="cpu")
weights = weights.get("model_state_dict", weights)      # your script may use another name, such as "state_dict"
head = {name: weights[f"classifier.{name}"].clone() for name in ("weight", "bias")}
save_file(head, f"{folder}/classifier_head.safetensors")
print("The classifier has", len(head["bias"]), "classes")
```

In BERT and ALBERT, the classifier of `AutoModelForSequenceClassification` is one linear layer, too. It reads the
first token through one more layer, the pooler, and MergeSE does the same with a layer called `classifier` in such a
model. If your script applies it to the first token directly, write it to a file of its own as above. Otherwise the
scores are wrong.

If a classifier is *like that of* a class in transformers, *but called* by another name, look up in your script whether
it also works in the same way. If so, rename it. The following code turns `clf` into `classifier`:

```python
import torch
from safetensors.torch import save_file

folder = "./renamed_classifier"
weights = torch.load(f"{folder}/pytorch_model.bin", weights_only=True, map_location="cpu")
weights = weights.get("model_state_dict", weights)      # your script may use another name, such as "state_dict"
renamed = {}
for name, tensor in weights.items():
    if name.startswith("clf."):
        name = name.replace("clf.", "classifier.", 1)
        print("Now called", name)
    renamed[name] = tensor.clone()
save_file(renamed, f"{folder}/model.safetensors", metadata={"format": "pt"})
```

Classifiers of other kinds cannot be used. The encoder can still be merged.

The classifier of CodeXGLUE's defect detection has a single output. MergeSE can merge it if `id2label` in
`config.json` has one entry, such as `{"0": "defect"}`. It does not score such models, because it only scores
models with one output per class.

---

## `mergese inspect`

Checks whether models can be merged, before you spend time on it. With `--base`, it also compares what
fine-tuning changed in each model. If the models come from different checkpoints, add the same `--source-base`
options as for the [merge](#models-from-different-bases), so that each one is compared with its own.

```bash
mergese inspect ./codebert_bcb ./codebert_clcdsa \
    --base microsoft/codebert-base \
    --json-out inspect.json
```

| Verdict        | Meaning                                                                                 |
|----------------|-----------------------------------------------------------------------------------------|
| `COMPATIBLE`   | The models can be merged.                                                               |
| `RISKY`        | They can be merged, but read the reasons first. Typical ones: different tokenizers, models that were fine-tuned from different bases, classifiers that do not match. |
| `INCOMPATIBLE` | They cannot be merged: the architectures differ, the base is incomplete, or a model's weights are broken (NaN). `mergese merge` refuses them. |

The reasons are printed below the verdict and say what to do. `mergese merge` repeats those of `RISKY` as warnings,
except for the ones that its options settle.

In the table of models, *Tokenizer* is the size of the vocabulary, followed by a code. Two models with
the same code read text in the same way. *Made from* is the base that the files of a model name. The comparison shows,
for each pair of models:

- **Cosine**: do the changes point the same way? 1 means the same direction, 0 unrelated, below 0 that
  the models work against each other.
- **Same sign**: of the weights that both models changed, how many moved in the same direction. Chance
  alone gives about 50%.
- **Change A**, **Change B**: how far each model moved away from its base (the L2 norm). If one number is
  much larger, that model will dominate a merge, or it comes from another base.

---

## `mergese merge`

Merges two or more models and writes the result to a new folder.

```bash
# TIES (the default). All models count the same.
mergese merge ./codebert_bcb ./codebert_clcdsa \
    --base microsoft/codebert-base \
    --output ./merged

# DARE-TIES with three models. The third one counts half as much.
mergese merge ./m1 ./m2 ./m3 \
    --base microsoft/codebert-base \
    --method dare-ties --drop-rate 0.3 --trim-percentile 20 \
    --weights 1,1,0.5 \
    --output ./merged_dare

# WUDI on a GPU
mergese merge ./codebert_bcb ./codebert_clcdsa \
    --base microsoft/codebert-base \
    --method wudi --wudi-steps 300 --device cuda \
    --output ./merged_wudi

# PCB, keeping the 10% of the changes with the highest scores
mergese merge ./m1 ./m2 ./m3 \
    --base microsoft/codebert-base \
    --method pcb --pcb-ratio 0.1 \
    --output ./merged_pcb
```

### Methods

All methods start from the *task vectors*: what fine-tuning changed in each model, `θₖ - θ_base`. They
combine these and add the result to the base.

| `--method`     | Idea                                                                                      |
|----------------|-------------------------------------------------------------------------------------------|
| `average`      | The weighted mean of the changes.                                                         |
| `ties`         | TIES (Yadav et al., NeurIPS 2023). In each tensor, ignore the smallest changes. Then let the models vote on the sign of every weight, and average the changes of the models that agree with the winner. |
| `dare-ties`    | DARE (Yu et al., ICML 2024), then TIES. Drop a random share `p` of the changes, scale the others up by `1/(1-p)`, then continue as in `ties`. |
| `wudi`         | WUDI (Cheng et al., ICML 2025). For each linear layer, search for the change that interferes least with what each model learned. The search starts at the mean of the changes, and everything else (embeddings, LayerNorms, biases) is averaged. The code of its authors starts at the sum and leaves everything else as it is in the base. Two clone detectors merged in both ways scored about the same. The slowest method. |
| `pcb`          | PCB (Du et al., NeurIPS 2024). Score every change by how much it matters within its own model and by whether it agrees with the other models. Keep the changes with the highest scores and average them, weighted by score. |
| `architecture` | Swap whole layers and keep the swaps that score better. Needs labelled examples, see [below](#swapping-layers). |

The first five need no data. Which one is best depends on the models, so try several and compare them
with `mergese evaluate`.

### Options

| Option              | Default  | Used by           | Meaning                                                   |
|---------------------|----------|-------------------|-----------------------------------------------------------|
| `--base`            | required | all               | The pre-trained checkpoint that the merged changes are added to. Usually the one the models were fine-tuned from. |
| `--output`, `-o`    | required | all               | A new or empty folder. An earlier merge in it is replaced once the new one is complete, so the disk needs room for both. A folder with anything else in it is refused, and so is a merge that was changed since, for example by training it further. |
| `--source-base`     | `--base` | all but `architecture` | The pre-trained model that each model comes from, if not all come from `--base`. See [below](#models-from-different-bases). |
| `--weights`         | equal    | all but `architecture` | How much each model counts, such as `1,1,0.5`. Only the ratios matter: `1,1` and `0.5,0.5` give the same result. A model with the weight 0 is left out. |
| `--encoder-only`    |          | all but `architecture` | Leave the classifiers out.                           |
| `--include-heads`   |          | all but `architecture` | Stop with an error if the classifiers cannot be merged. |
| `--trim-percentile` | `20`     | `ties`, `dare-ties` | Percentage of the smallest changes in each tensor that is ignored. For `dare-ties`, the changes that were dropped at random count as the smallest, so this only matters above the drop rate. |
| `--drop-rate`       | `0.3`    | `dare-ties`       | Share of the changes that is dropped at random.           |
| `--seed`            | `42`     | `dare-ties`       | The same seed always drops the same changes.              |
| `--wudi-steps`      | `300`    | `wudi`            | Optimisation steps for each linear layer.                 |
| `--wudi-lr`         | `1e-5`   | `wudi`            | Learning rate of the optimisation.                        |
| `--pcb-ratio`       | `0.1`    | `pcb`             | Share of the changes that is kept.                        |
| `--pcb-lambda`      | `1.0`    | `pcb`             | Factor on the merged change before it is added to the base. The paper tunes it for each kind of model. |
| `--pcb-scope`       | `global` | `pcb`             | `global` ranks the scores over the whole model, as in the paper. `tensor` ranks them within each tensor, so that a large one such as the embedding table cannot use up the whole share. |
| `--eval-data`       |          | `architecture`    | Labelled examples, see [Test data](#test-data).           |
| `--eval-limit`      | `200`    | `architecture`    | How many rows of them to use, picked at random (`0` = all). |
| `--eval-batch-size` | `16`     | `architecture`    | Examples that are scored at a time.                       |
| `--eval-max-length` | `256`    | `architecture`    | Longest example, in tokens. What goes beyond is cut off.  |
| `--task`            |          | `architecture`    | Decides which score to improve (see `mergese tasks`).     |
| `--device`          | automatic | `wudi`, `architecture` | `cpu` or `cuda`. By default the GPU, if there is one. |
| `--json-out`        |          | all               | Also write the [report](#reports-progress-and-exit-codes) to this file. |

A setting that the chosen method does not use is refused, so that no experiment runs with other settings than you
think. Only `--seed` and `--device` are accepted by every method. The report lists the settings that a merge used.

### What happens to the classifiers

A fine-tuned model is an encoder with a small classifier on top, which turns the encoder's output into
one score per class. MergeSE looks at the classifiers of the models and decides:

| Situation                                                        | The merged model                        | Status in the report |
|------------------------------------------------------------------|-----------------------------------------|-------------|
| All models have a trained classifier of the same kind and size   | has a merged classifier. You can test it right away. | `merged`    |
| The classifiers differ (say, 2 and 3 classes), a model has none, or you gave `--encoder-only` | is an encoder without a classifier. You can test it with the [classifier of one of the models](#testing-a-merged-encoder). | `none` |
| The same, but the base is itself a fine-tuned model              | keeps the classifier of the base.       | `from_base` |

The output says which case applies, and why. If trained classifiers cannot be merged, this is also a warning, unless
you gave `--encoder-only`.

Classifiers are merged with the same method and settings as the encoder. There is no pre-trained classifier to
compare with, so their own values take the place of the changes. If every base has a classifier of the same kind and
size, the difference from that one is merged instead. A classifier of the base that
[looks new](#all-biases-of--are-0-as-in-a-new-model) is not kept.

Classes are matched by number. If the models name their classes (`id2label` in `config.json`) and the
names do not agree, there is a warning: what one model calls class 1 may be class 0 of the other.

GPT-2 and some models like it have no padding token of their own, so each training script chooses one. The
merged model gets the one that the fine-tuned models were trained with. If they do not agree, or if it is not
a special token of the base, the merged model gets one of the base, usually the end token. Its `config.json`
and its tokenizer files name it.

Detectors made from CodeT5 are often saved as its encoder half, although their base also has a decoder. Then
the merged model is an encoder half, too. If the models have both halves, both are merged. MergeSE can score them if
they have a classifier, but not if they write text, such as summaries.

### Models from different bases

Merging adds up what fine-tuning *changed*. For that, MergeSE has to know what each model was before. If
the models come from different checkpoints, say which, once per model and in the same order:

```bash
mergese merge ./codebert_bcb ./graphcodebert_bcb ./unixcoder_bcb \
    --base microsoft/codebert-base \
    --source-base - \
    --source-base microsoft/graphcodebert-base \
    --source-base microsoft/unixcoder-base \
    --method pcb \
    --output ./merged_cross
```

`-` stands for the `--base`. Without `--source-base`, the difference between the bases is merged along
with what the models learned. MergeSE warns about this if a model's files say where it comes from
(`merge_report.json`, `best_metrics.json`, `clone_detection_config.json` or `config.json`), and the warning contains the
options to add. If the files of all models name the same other checkpoint, the warning tells you to use that one as
`--base` instead. The `config.json` that transformers 4.50 or newer writes does not say it. If the other files do not
say it either, MergeSE warns if the weights are very far from those of the base, but it cannot tell you
[which base is the right one](#it-probably-comes-from-another-base).

Each `--source-base` has to be a pre-trained model. If it is a fine-tuned one, all that it had learned is left out of the
merge. MergeSE warns if it has a classifier or came out of a merge. So if you trained a detector further, name the model
that the first detector was made from, or `-` if that is the `--base`.

Choose a `--base` that at least one of the models comes from. What the models learned is added to it, and that fits the
checkpoint with which they learned it.

The merged model reads code with the tokenizer of `--base`. A model that was trained with another
tokenizer loses part of what it learned, and its embedding table is left out if it has another size. The
report says so. Test such a merge before you rely on it.

### Swapping layers

`--method architecture` does not mix values. It starts with the base, tries every layer of every other
model in its place, and keeps a swap when the score on your examples improves.

```bash
mergese merge ./codebert_clcdsa ./graphcodebert_bcb \
    --base ./codebert_bcb \
    --method architecture --eval-data dev.csv --eval-limit 200 \
    --output ./merged_layers
```

The base has to be one of your fine-tuned models, because its classifier scores the swaps. The merged
model keeps that classifier. Use other examples here than the ones you test the result on, or its score
will look better than it is. `mergese evaluate` warns if both are the same data.

Do not ignore a warning that the labels of the examples may mean the opposite, that they may number the classes in another
order, or that the names of the classes may be in the wrong order. If it is so, the merge keeps the swaps that make the
model worse. [What a label means](#what-a-label-means) says how to settle it.

### What you get

| File                          | Content                                                                  |
|-------------------------------|--------------------------------------------------------------------------|
| `config.json`, `model.safetensors` | The model, as transformers saves it.                                |
| `classifier_head.safetensors` | The merged classifier, if the fine-tuned models have theirs in a separate file. |
| `tokenizer.json`, `vocab.json`, ... | The tokenizer of the base. If the base has none, the one that all fine-tuned models share. |
| `README.md`                   | A model card: what was merged and how, Python code that loads the model, and the command that makes it again. |
| `merge_report.json`           | The same report as with `--json-out`, but with short names in the place of full paths, so that you can publish the folder. |

The same command gives the same model again. With `wudi`, another number of CPU threads changes the last
digits of the values, far too little to matter.

To load the model without MergeSE, use the code in its `README.md`. If there is a
`classifier_head.safetensors`, `AutoModelForSequenceClassification.from_pretrained()` alone is not
enough: it does not know that file and adds an untrained classifier.

### Memory and time

MergeSE reads the models one tensor at a time instead of loading them whole. Measured with three models of
the size of CodeBERT (125 million weights each) on 3 CPU threads:

| Method            | Memory | Time  |
|-------------------|--------|-------|
| `average`         | 1.5 GB | 8 s   |
| `ties`            | 2.6 GB | 13 s  |
| `dare-ties`       | 3.0 GB | 20 s  |
| `pcb`             | 2.1 GB | 27 s  |
| `wudi`, 300 steps | 1.7 GB | 4 min |
| `architecture`, 24 swaps scored on 40 examples | 1.4 GB | 2 min |

The time of an `architecture` merge grows with the number of examples, layers and models.

---

## `mergese evaluate`

Scores a model on labelled examples.

```bash
mergese evaluate ./merged --test-file test.csv --task clone_detection
```

It prints precision, recall, F1 and accuracy, and a table that shows what the examples of each class were
taken for. For two classes, the main score is the F1 of the class that has the label 1 in the test data, for example the
clones. So you can compare the scores of several models on the same data, even if one of them [numbers its
classes](#what-a-label-means) the other way round. Next to the score stand the number and the name that the class has
in the model.

For more classes, the main score is the macro F1, the mean over all classes. A class that occurs neither among the
labels nor among the model's answers is left out of it. The tasks `commit_classification`, `type_inference` and
`exception_type` use the macro F1 for two classes, too.

If the labels are words, such as `clone` and `not_clone`, none of them is 1. Then the F1 is about class 1 of the model,
and another model can have another class 1. A warning names the class, and says how to get scores that you can compare.

| Option         | Default           | Meaning                                                               |
|----------------|-------------------|-----------------------------------------------------------------------|
| `--test-file`  | required          | Labelled examples: a CSV file, a sample, or a dataset on Hugging Face. See [below](#test-data). |
| `--task`       | `clone_detection` | What the model was trained for. `mergese tasks` lists the names. It decides which score counts. |
| `--metric`     | `auto`            | `binary` is the F1 of class 1, `macro` the mean over all classes. `auto` takes what suits the task. |
| `--head-from`  |                   | Use the trained classifier of this model, see [below](#testing-a-merged-encoder). |
| `--max-length` | `512`             | Longest example, in tokens. What goes beyond is cut off, and *Cut short* counts how often. Use the value the model was trained with. |
| `--limit`      | `0`               | Only use this many rows (`0` = all). They are picked at random, but always the same ones, so the scores of several models can be compared. |
| `--batch-size` | `32`              | Examples that are scored at a time. It changes the speed, not the scores. |
| `--device`     | automatic         | `cpu` or `cuda`. By default the GPU, if there is one.                 |
| `--json-out`   |                   | Also write the [report](#reports-progress-and-exit-codes) to this file. |
| `--dataset`    |                   | Another name for `--test-file`.                                       |

A model without a trained classifier is refused. Any score would come from random numbers.

MergeSE scores models that choose one class for each example. A model with a single output, which is a
probability or a number, or one that can give an example several labels at once (`problem_type` in its
`config.json` says so), can be merged and exported, but not scored.

### Test data

**A CSV file.** The first row names the columns. Other columns may be there, too; they are ignored.

- `code,label` for models that read single pieces of code
- `code1,code2,label` for models that compare pairs

```csv
code1,code2,label
"int add(int a, int b) { return a + b; }","def add(a, b): return a + b",1
"int add(int a, int b) { return a + b; }","def size(x): return len(x)",0
```

- The names of the CodeXGLUE benchmarks work as well: `func` for `code`, `target` for `label`. If a file has both
  names, `code` and `label` count. If a column that counts is there twice, MergeSE stops, because it cannot know which
  one is right.
- Labels are the numbers of the classes, starting with 0. If the model names its classes (`id2label` in
  `config.json`), the names work as well. `True` and `False` count as 1 and 0.
- A column called `label_name` or `label_text` can say what the numbers mean. Then
  [the names decide](#what-a-label-means).
- Some models have numbers for names, such as `{"0": "1", "1": "0"}`, because the training script listed the
  labels in the order in which it came across them. Then the names count: a 1 in the file is the class called
  1, which is the model's first output. MergeSE says so in a warning. The same goes for `1.0` and `0.0`, and for
  `True` and `False`: 1, 1.0 and True all mean the same class.
- Code with commas, quotes or line breaks has to be in double quotes, and every double quote inside of it is written
  twice (`""`). Excel, pandas and Python's `csv` module do that by themselves. If you write the file in another way,
  take care of empty strings: `""` in the code becomes `""""` in the file. Otherwise, MergeSE reads a single quote
  there, and nothing shows the mistake.
- Spaces between the commas and these quotes are fine, and so are semicolons or tabs instead of commas. Do not put
  spaces in front of a quote at the start of a row or after a tab. There, they look like the indentation of code
  without quotes.
- The file has to be saved as UTF-8. In Excel, choose the type *CSV UTF-8 (Comma delimited)*.
- The model gets the code as it is in the file, only with the line ends of Windows (`\r\n`) turned into `\n`. Some
  training scripts change the code first. Then [the test data needs the same change](#code-as-the-model-learned-it).

Every row that is used is checked before the model starts. Rows that cannot be scored are listed with
their number, where the header is row 1.

**A sample that comes with MergeSE.** `bundled://bigclonebench`, `bundled://clcdsa` and
`bundled://gptclonebench` hold 200 pairs of code each, half of them clones. Use them to try things out: with so few
rows, differences of a few hundredths can be chance, and in the first two samples, long code is cut off after 1,200 or
1,500 characters. For results that you publish, use the full benchmarks:
[BigCloneBench](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Clone-detection-BigCloneBench),
[CLCDSA](https://github.com/Kawser-nerd/CLCDSA) and [GPTCloneBench](https://zenodo.org/records/10198952).
The clones of GPTCloneBench are easy to spot: GPT-3 kept the name of the function nearly always. In the sample, a rule
that calls a pair a clone if both functions have the same name gets an F1 of 0.99, so a good score proves little there.
If you make pairs from the full benchmark, note that each of its files holds both functions of one pair. The pairs in its
folder `false_semantic_clones` are clones, too, only almost identical ones. Pairs that are not clones have to be made
from functions of different files.

```bash
mergese evaluate ./clone_detector --test-file bundled://bigclonebench
```

**A dataset on Hugging Face.** Write `hf-dataset://`, its name, and what to read from it, in quotes:

```bash
mergese evaluate ./vulnerability_detector --task vulnerability_detection \
    --test-file "hf-dataset://google/code_x_glue_cc_defect_detection#split=test#columns=func,target"
```

- `#split=` is `test` unless you say otherwise. Some datasets have no labels there. Then name another split.
- `#columns=` names the code column (or two of them) and then the label. Leave it out if the columns are
  called as in a CSV file. If the label is called `label` or `target`, a column `label_name` or `label_text`
  [counts, too](#what-a-label-means).
- `#config=` is for datasets with several subsets.
- The address of the dataset's page works, too. That of its viewer also names the split it shows, and MergeSE reads
  this one. The address of a single file does not work, because MergeSE reads whole splits.
- With `--limit`, the rows are picked from the first 5,000 of the split, because reading all of a large dataset
  would take long. If the split has more, a warning says so.

This needs version 4 or newer of the package `datasets` ([installation](#installation)). Rows without code or label are
left out, and you are told how many. If a dataset declares its labels as classes (`ClassLabel`), -1 means that a row has
no label. In all other datasets, -1 is a label like any other, so the model needs a class called -1. Datasets that need a
program of their own to be read are refused.

### Code as the model learned it

Many training scripts, among them those of CodeXGLUE, CodeT5 and UniXcoder, put the code on one line before the model
sees it: `" ".join(code.split())`. Others, such as LineVul, leave it as it is. MergeSE cannot see which one it was, and it
matters. On 1,000 functions of Devign, the accuracy of the detector `neuralsentry/vulnerabilityDetection-StarEncoder-Devign`
falls from 0.69 to 0.51 if they are put on one line. That of `mrm8488/codebert-base-finetuned-detect-insecure-code` rises
from 0.47 to 0.54.

So look into the training script. If it changes the code, do the same to the test data. This puts all code on one line:

```python
import pandas as pd

rows = pd.read_csv("test.csv", keep_default_na=False)
for column in ["code1", "code2"]:       # or only ["code"], or ["func"]
    rows[column] = [" ".join(code.split()) for code in rows[column]]
rows.to_csv("test_one_line.csv", index=False)
print(rows.head())
```

For a dataset on Hugging Face, begin with `rows = datasets.load_dataset("<name>", split="test").to_pandas()`.

### What a label means

Every training script numbers its classes in an order of its own, so 1 can mean one class in the data and another in
the model. MergeSE therefore compares the names of the classes, if both sides have some. A model has them in `id2label`,
and a CSV file in the column `label_name` or `label_text`. A dataset on Hugging Face can have such a column, too, or
declare names for its labels. The samples call their classes `not_clone` and `clone`.

- If the model knows all names in the data, they decide, and not the numbers.
- If the model knows all names but one, such as `not_clone`, and has a single class left, such as `non-clone`, the two
  are taken for the same class. Two different numbers never are.
- If the model knows only some of the names, or none, the numbers decide. If these contradict the names, MergeSE stops
  and says what to do.
- If the model calls its classes just 0, 1 and so on, these can be the labels of its training data and not the names.
  The script `run_classification.py` of Hugging Face writes the labels there. So the numbers decide if the data has
  other names, such as 1 and 2. If it calls its label 0 "1" and its label 1 "0", nobody can tell what the model means.
  Then MergeSE stops, too.
- If a number has several names in the file, MergeSE stops if one of them is a class of the model. Most likely, somebody
  mistyped the name in one of the rows. Otherwise only the names that the model knows are used, and a warning says so.

The column `label` can also hold the names themselves. A word that the model does not know is refused there, unless the
model has two classes and the word can only mean the one that is left. If they are called `none` and `79`, for example,
`safe` next to `79` is taken for `none`.

Upper and lower case, spaces, `_` and `-` do not matter, unless classes differ in nothing else, such as the types
`list` and `List`. If the two sides do not use the same names and numbers, a warning says how the labels were read.

If a model has no names for its classes, only the numbers count. When they mean something else in the data, even a good
model gets most rows wrong. A warning comes if a model gives the labels to the wrong rows more often than a model that
guesses, and says what to do. There is another possible reason: test data that is very different from the training data.
So compare what each number stands for.

The clone detector `uclanlp/plbart-java-clone-detection` is an example for turned numbers: its class 0 are the clones.
Tell MergeSE what its classes are called. Get the model with
`hf download uclanlp/plbart-java-clone-detection --local-dir plbart-clones`, add this to the `config.json` in the new
folder, and score that one:

```json
"id2label": {"0": "clone", "1": "not_clone"}
```

Names can be wrong, too. If they are in the wrong order in the `config.json` of the model or in the test data, a good
model gets most rows wrong as well. A warning then says what to correct.

### Testing a merged encoder

If the models have different classifiers, the merged model is an encoder without one. To find out what it
still knows, put the trained classifier of each model on top of it with `--head-from`, and compare the
score with that of the model itself:

```bash
mergese merge ./clone_detector ./vulnerability_detector \
    --base microsoft/codebert-base \
    --output ./merged_both

# The clone detector itself, then the merged encoder in its place
mergese evaluate ./clone_detector --test-file clones.csv --task clone_detection
mergese evaluate ./merged_both --head-from ./clone_detector \
    --test-file clones.csv --task clone_detection

# The same for the other task
mergese evaluate ./vulnerability_detector --test-file functions.csv --task vulnerability_detection
mergese evaluate ./merged_both --head-from ./vulnerability_detector \
    --test-file functions.csv --task vulnerability_detection
```

If both scores of a task are close, the merged encoder has kept what that model learned. Some loss is
normal, because the classifier was trained with another encoder.

---

## `mergese export`

Writes a model in another format, with its trained classifier, and checks that it still gives the same
results.

```bash
mergese export ./merged --format huggingface --output merged_hf/
mergese export ./merged --format onnx --output merged_onnx/
mergese export ./merged --format torchscript --output merged_pt/
```

`--output` is a new or empty folder. It gets the model, its tokenizer, and a README with the Python code to use them:

| `--format`    | What the model is                                                                                       |
|---------------|---------------------------------------------------------------------------------------------------------|
| `huggingface` | Safetensors weights, to load with `transformers`.                                                       |
| `onnx`        | `model.onnx`, for ONNX Runtime and other engines. Needs the packages `onnx` and `onnxscript`. Holds up to 2 GB. |
| `torchscript` | `model.pt`, which PyTorch opens without the model's Python code. Needs a PyTorch below 2.16.            |

`onnx` and `torchscript` can also write that file alone, without the tokenizer: give the name of a new file, such as
`--output merged.onnx`. That is why the name of a new folder ends with a slash here. Without `--format`, the ending
decides: `.onnx` stands for `onnx`, and `.pt`, `.pts` or `.ts` for `torchscript`. Every other name gets the format
`huggingface`. A `--format` that contradicts such an ending is an error.

`onnx` and `torchscript` files take `input_ids` and `attention_mask` (and `token_type_ids` for models that
use them), for any number of examples of any length the model can read. They give one score per class
(`logits`). A model without a classifier gives the hidden states of the encoder instead, and the output
says so. If you take another tokenizer than the one in the folder, it has to add padding on the right
(`padding_side="right"`), with the token that `pad_token_id` in `config.json` stands for. Nearly all do so by
themselves. This runs an ONNX export:

```python
import onnxruntime
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("merged_onnx")
session = onnxruntime.InferenceSession("merged_onnx/model.onnx")

# Two lists for a model that compares pairs of code, one list for a model that reads single pieces.
batch = tokenizer(["int f(int a) { return a; }"], ["int g(int b) { return b; }"],
                  padding=True, truncation=True, max_length=512, return_tensors="np")
inputs = {i.name: batch[i.name] for i in session.get_inputs()}
logits = session.run(["logits"], inputs)[0]
print(logits.argmax(axis=-1))       # the class of each example
```

ONNX Runtime can tell Microsoft about its use, as [its privacy notice](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md)
says. The environment variable `ORT_DISABLE_TELEMETRY=1` stops that. MergeSE sets it for itself.

Before `export` reports success, it runs the original and the exported model on examples of different
lengths. If the results differ, the export is deleted and you get an error. For ONNX this needs the package
`onnxruntime`; without it there is a warning that the file was not checked. `--max-length` sets the length
of the longest example in this check, and `--json-out` writes the report.

---

## `mergese tasks`

Lists the classification tasks that MergeSE knows, with the columns, the main score and the benchmarks
that belong to them. `mergese tasks --json` also describes them.

| Task                      | Input  | Metric    | Benchmarks                                     |
|---------------------------|--------|-----------|------------------------------------------------|
| `clone_detection`         | pair   | binary F1 | BigCloneBench, CLCDSA, GPTCloneBench, POJ-104  |
| `vulnerability_detection` | single | binary F1 | Devign, ReVeal, Big-Vul, D2A, Draper           |
| `defect_prediction`       | single | binary F1 | Defects4J, PROMISE, Bugs.jar, CodeXGLUE-Defect |
| `code_smell_detection`    | single | binary F1 | MLCQ, Qualitas                                 |
| `commit_classification`   | single | macro F1  | CommitSuite, Levin and Yehudai's 1151 commits  |
| `code_review`             | pair   | binary F1 | CodeReview                                     |
| `comment_classification`  | pair   | binary F1 | JITDATA, CCIBench                              |
| `type_inference`          | single | macro F1  | Typilus, Type4Py, ManyTypes4Py                 |
| `exception_type`          | single | macro F1  | CuBERT's exception classification              |
| `custom` (any CSV file)   | auto   | auto      | -                                              |

*Binary F1* is the F1 of the class that the test data calls 1, and *macro F1* the mean over all classes. *auto* stands
for the binary F1 if the model has two classes, and for the macro F1 if it has more. The other tasks, too, use the macro
F1 for a model with more than two classes.

MergeSE brings only small samples of three of these benchmarks. For results that count, pass your own copy as
a CSV file, or name a dataset on Hugging Face (see [Test data](#test-data)).

---

## Reports, progress and exit codes

This section is for scripts that run MergeSE.

`--json-out report.json` writes what a command found out as JSON. It replaces an earlier report, but no other file.
With `--json-out /dev/stdout` or `/dev/stderr`, the report is the last thing that the command prints there.

Every report has `schema` (1), `kind`, `mergese_version`, `elapsed_sec`, `warnings` and `hub_versions` (which version of
each model and dataset from Hugging Face was used, by its commit), and depending on the command:

| Command    | Main entries                                                                                    |
|------------|-------------------------------------------------------------------------------------------------|
| `inspect`  | `verdict`, `reasons`, `models`, `pairs`                                                         |
| `merge`    | `method`, `base`, `recorded_base` (the pre-trained model that the result goes back to, if that is known: `base`, or what a fine-tuned `base` was made from), `models`, `parameters`, `head` (`status`, `num_labels`, `reason`), `can_evaluate`, `evaluate_problem` (what else than a missing classifier keeps the model from being scored, if anything), `how_to_load` (`code` in Python that uses the model without MergeSE, and `text` that says what to know about it), `tensors` (`merged`, `kept_from_base`, `skipped` with the reasons), `layers_chosen_on` (fingerprints of the test data by which a layer swap chose layers of this model, or of one that it was made from), `stats`, `files` (`name`, `size` and `sha256` of each) |
| `evaluate` | `f1`, `precision`, `recall`, `accuracy`, `mode` (`binary` or `macro`), `positive_class` (what the first three are about, if `mode` is `binary`: the `label` and the `name` of the class in the model, and its label `in_data`), `per_class`, `confusion`, `n_examples`, `n_available` (how many rows they were picked from), `first_rows_only` (does the dataset on Hugging Face have more rows, of which only the first ones were read), `truncated_examples`, `head`, `doubt` (why the scores do not show how good the model is), `layers_chosen_on_this_data` (did a layer swap choose layers of the model by their score on the same data, so that the scores are too good) |
| `export`   | `format`, `output_kind` (`logits` or `embeddings`), `includes_head`, `can_evaluate`, `how_to_load` (as above), `check` (`compared_with_pytorch`, `max_difference`), `files` (as above) |

In `confusion`, each row of `matrix` is a true class and each column a predicted one, in the order of
`labels`. `doubt` is `null`, or one of these, and then a warning explains it:

- `one_class`: all rows have the same label.
- `one_label`: the model gives all rows the same label.
- `guessing`: the model hardly tells the two classes apart, or it is no better than guessing.
- `swapped_labels`: the model gives the labels to the wrong rows more often than a model that guesses. The test data may
  number the classes the other way round, or in another order, than the model. Or the names of the classes are in the
  wrong order.

| Exit code | Meaning                                                                                  |
|-----------|------------------------------------------------------------------------------------------|
| `0`       | It worked. `inspect` also ends with `0` if the models do not fit together: read the `verdict` in its report. |
| `2`       | Something you can fix, such as a wrong option, a missing file or a model that does not fit. |
| `1`       | Something went wrong in MergeSE, and the output shows the details for a bug report. Or you pressed Ctrl+C. |
| `143`, `129` | MergeSE was stopped by SIGTERM, such as by a batch system when the time was over, or by SIGHUP, because the terminal was closed or the connection to it was lost. |

A command that fails says why at the end of its output. The message begins with `Error: ` at the start of a line and can
have several lines. If the output is in a file, `sed -n '/^Error: /,$p' output.txt` prints the whole message. A command
that fails writes no report, and an earlier report stays as it is. So look at the exit code first.

Warnings are lines that start with `Warning: `, and the report repeats them. Errors and warnings go to stderr.

If the output does not go to a terminal, progress comes as whole lines, at most about one per second:

```
[progress] {"done": 3, "total": 12, "label": "Trying layer swaps"}
```

---

## Use from Python

Each command is also a function that returns the report as a dictionary:

```python
from mergese import evaluate_model, export_model, inspect_models, merge_checkpoints

models = ["./codebert_bcb", "./codebert_clcdsa"]
print(inspect_models(models, base="microsoft/codebert-base")["verdict"])

report = merge_checkpoints(models, base="microsoft/codebert-base", output="./merged",
                           method="ties", weights=[1, 1])
print(report["head"]["reason"])

scores = evaluate_model("./merged", "test.csv", task="clone_detection")
print(f"F1 {scores['f1']:.3f}, accuracy {scores['accuracy']:.3f}")

export_model("./merged", "./merged_hf")
```

Settings are named like the options, as in `trim_percentile=30`. What you leave out has its usual value. Only these are
different:

| Option                              | In Python                                                                 |
|-------------------------------------|---------------------------------------------------------------------------|
| `--weights`                         | `weights`, a list with one number for each model, such as `[1, 1, 0.5]`.  |
| `--source-base`                     | `source_bases`, a list with one entry for each model. `None` stands for the `base`. |
| `--encoder-only`, `--include-heads` | `encoder_only=True`, `encoder_only=False`                                 |
| `--test-file`, `--dataset`          | `test_file`                                                               |
| `--format`                          | `fmt`                                                                     |
| `--json-out`                        | Not needed, because the function returns the report.                      |

What a user can fix, such as a missing file, raises `mergese_tasks.UserError` with the same message that
the command prints.

The algorithms also work on plain dictionaries of tensors:

```python
import torch
from mergese import average_merge, dare_ties_merge, pcb_merge, ties_merge, wudi_merge

base = {"weight": torch.zeros(2, 2)}
changes = [{"weight": torch.ones(2, 2)}, {"weight": torch.full((2, 2), 3.0)}]      # model minus base
merged, stats = ties_merge(base, changes, weights=[1, 1], trim_percentile=0)
print(merged["weight"])
```

To try a merging method of your own, let MergeSE open the models and write the result:

```python
from mergese import evaluate_model, load_model, save_merged_checkpoint

base = load_model("microsoft/codebert-base").state_dict
models = [load_model(folder).state_dict for folder in ("./codebert_bcb", "./codebert_clcdsa")]
names = [name for name in base if all(name in model for model in models)]
mine = {name: base[name] + sum(0.5 * (model[name] - base[name]) for model in models) for name in names}
save_merged_checkpoint("microsoft/codebert-base", mine, "./merged_my_way")

scores = evaluate_model("./merged_my_way", "test.csv", head_from="./codebert_bcb")
print(f"F1 {scores['f1']:.3f}")
```

What `mine` leaves out stays as it is in the base. The folder has the tokenizer of the base, and its classifier if it has
one. Otherwise, borrow one for the test, as in the example.

You can save the next variant to the same folder. It takes the place of the earlier merge. A folder that holds anything
else, such as a trained model, is refused. This is also so for a merge that you have trained further in its own folder.

---

## Troubleshooting

`mergese --verbose merge ...` shows more details. The option belongs before the name of the command.

### "has no trained classifier that MergeSE can use"

The message says why:

- *it is an encoder without a classifier*: this is a pre-trained model, or a merge of models with different
  classifiers. It cannot give scores by itself.
  [Borrow the classifier of a fine-tuned model](#testing-a-merged-encoder) with `--head-from`.
- *it has an encoder and a decoder, but no classifier*: this model writes text, such as summaries of code, or is a
  pre-trained one. MergeSE can merge it, but not score it.
- *one linear layer*, *a classifier like that of*, *2 classifiers*, *was never trained*, *of a kind that MergeSE cannot
  run*, *tensors that MergeSE does not know*: a training script built its own.
  [Here](#checkpoints-of-linevul-codexglue-and-other-training-scripts) is what you can do.

### "all biases of ... are 0, as in a new model"

Transformers adds a new classifier whenever it opens a pre-trained model for classification, and sets its biases to 0.
Most trainings change them, but LoRA can leave them as they are. So MergeSE cannot tell whether this classifier was
trained. Compare the score with the one that your training script gave. If it is much lower, this is not the trained
classifier. Use the model that was saved right after the training.

### Scores differ from an earlier version

Versions 0.2 and 2.0 left the classifier out of most merged models. `evaluate` and `export` then used a random one,
so the scores of these models were random, too. Version 0.2 often merged nothing at all, and the result was the base.
[Update](#update), then merge and export again.

Scores of models that were not merged are the same as before, with a few exceptions. Some of the old scores are
wrong, for example if the model has no tokenizer files, or if version 0.2 scored a model with three or more classes.
[The change log](../CHANGELOG.md#score-some-other-models-again-too) lists the cases that we know. If you are not
sure, score the model again.

### "is in PyTorch's old file format"

PyTorch 2.16 and later no longer open weight files that were saved before PyTorch 1.6. The one of
`microsoft/codebert-base` is among them. Either stay with an older version:

```bash
pip install "torch<2.16"
```

or make a copy with it once, which every version can open. Then use the copy instead of the original:

```bash
mergese export microsoft/codebert-base --output ./codebert-base
```

### "There is no folder ..., and it could not be downloaded"

The name is neither a folder on your computer nor a model that could be fetched from the Hugging Face
Hub. Check the spelling and your internet connection. Private and gated models need `hf auth login` first.

### On a computer without internet

The compute nodes of many clusters have no internet, but share your home folder with a login node that has it. Run
`mergese inspect` there first, with the same models and the same base. It downloads all that the merge needs. In the job
itself, use the same names, and set this before the command:

```bash
export HF_HUB_OFFLINE=1
```

Without this setting, a command can wait for minutes until it gives up on Hugging Face. If another program downloaded a
model, some of its files can be missing, such as the tokenizer. `mergese inspect` on the login node downloads these, too.
Datasets on Hugging Face cannot be read offline. Download their rows as a CSV file first.

### "... could not be downloaded. Your disk quota is used up"

Models from Hugging Face are kept in your home folder, in `~/.cache/huggingface`. Those of the size of CodeBERT take
500 MB each, which is much for the home folders of some shared computers. To keep them somewhere else, set this before
you run MergeSE, best in your `~/.bashrc`:

```bash
export HF_HOME=/path/with/space/huggingface
```

### "Another run is writing into ..., or was stopped while it did"

Only one command at a time can write into a folder. If two of yours have the same `--output`, give each of them a folder
of its own.

If nothing is running there any more, MergeSE was killed while it wrote, for example because the memory was used up.
While it writes, the files of an earlier merge in the same folder wait in `.mergese-earlier-merge`, a hidden folder
inside of it. If you still need them, move them to another folder. Then delete the files that the message names, and
start the command again.

### "Another base than the one used here is on record"

The files of a model name another checkpoint than `--base` as its origin. What to do depends on that checkpoint:

- If it is a pre-trained model, such as `microsoft/graphcodebert-base`, add the `--source-base` options that the warning
  shows. The reason is explained [above](#models-from-different-bases).
- If it is a fine-tuned model itself, such as a detector that was trained further or an earlier copy of the same model, do
  not add them. All that it had learned would be left out of the merge. If it was made from your `--base`, ignore the
  warning. Otherwise, give the pre-trained model that it was made from as the `--source-base`.

### "It probably comes from another base"

The files of this model do not say what it was fine-tuned from, but its weights differ from the base by more than 37.5%,
or by more than 55% if it has an encoder and a decoder, as CodeT5 has. The vectors of the words do not count here.
Fine-tuning rarely changes a model so much: we measured 575 public models that were made from CodeBERT, CodeBERTa,
GraphCodeBERT, UniXcoder, CodeT5 or PLBART, and all but 10 of them were closer to their base. But CodeBERT and
GraphCodeBERT are about 55% apart, and `microsoft/unixcoder-base` and `microsoft/unixcoder-base-nine` 44%.

Name the checkpoint that the training started from as the `--source-base` of this model, or as `--base` if all models
come from it. If you pre-trained a model further before you fine-tuned it, that further trained model is the base. If the
base is right and the model was trained for a very long time, ignore the warning.

MergeSE cannot notice it if you mix up two bases that are closer to each other, because one was only trained a little
further. `microsoft/codebert-base` and `microsoft/codebert-base-mlm` are 5% apart, `Salesforce/codet5-base` and
`Salesforce/codet5-base-multi-sum` 17%, and `uclanlp/plbart-base` and `uclanlp/plbart-multi_task-all` about 30%.

### "Going by their files, all models were fine-tuned from ..."

The files of all models name the same checkpoint, and it is not the one that you gave as `--base`. Use the one that the
warning names. Otherwise the difference between the two gets merged along with what the models learned. If your `--base`
is a copy of that checkpoint under another name, ignore the warning.

### "not the same tokenizer as the base"

The merged model reads code with the tokenizer of the base, so a model that learned with another tokenizer
loses part of what it knows. Check with `mergese evaluate` whether the result is good enough. If it is not,
merge only models that share a tokenizer.

### "rows that cannot be scored"

The message lists the rows and what is wrong with each. Common causes:

- *the label is 2*, for a model with two classes: the file belongs to another model, or its classes are
  numbered from 1 instead of 0. In that case, subtract 1 from every label. Do not delete the rows, or all other
  labels will be off by one.
- *it has 5 cells but the header has 3*: code with commas has to be in double quotes, and every double quote inside of
  it is written twice (`""`).

### "There is not enough memory"

Close other programs, or use a computer with more memory. A [merge](#memory-and-time) needs between 1.5 and
3 GB for models of the size of CodeBERT. For `evaluate`, a smaller `--batch-size` or `--max-length` helps. On a shared
computer there can also be a limit for each program: `ulimit -v` shows it, in KB.

### A score is lower than expected

- Compare the merged model with each single model on the same file, with the same `--max-length`.
- Look at *Cut short*. If many examples are cut, `--max-length` may be lower than in training.
- Did the training script change the code first? Then [the test data needs the same change](#code-as-the-model-learned-it).
- If a warning says that the labels may mean the opposite, or number the classes in another order, compare what each
  number stands for in the test data and in the model. A column `label_name` in the file
  [settles it](#what-a-label-means). If they stand for the same, the model does not carry over to this test data.
- Read the warnings of the merge again. Different bases, tokenizers or class names all cost quality.
- A merge is a compromise. Try other methods, or give the model that lost most a higher weight.

---

## Citing

The [README](../README.md#cite) has the BibTeX entries of the two papers behind MergeSE.
