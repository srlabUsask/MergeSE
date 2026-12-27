# What changed

## 2.1.0

### Merge again what you merged with 2.0.0 or earlier

Some of the changes in this version change results. If you published or compared scores of models that an earlier
version merged, please merge and score them again. Update first: after `git pull`,
[install MergeSE again](docs/CLI.md#update), or the command `mergese` stays the old version. `mergese --version` must
say 2.1.0. Earlier versions were 0.2.0 (August 2026) and 2.0.0 (October 2026). If you installed 2.0.0 from its tag, it
also says 0.2.0. So did the page at mergese.usask.ca, which ran 0.2.0 at first and 2.0.0 later.

- **Merged models keep a trained classifier.** Earlier versions left the classifier out of most merged models, and
  `evaluate` then scored them with a random one. The same merged model could get an F1 of 0.78 once and 0.09 the next
  time. Now the classifiers are merged like the rest of the model, if all models have the same classes. If they do not,
  only the encoder is merged, and MergeSE says so and refuses to score it without a classifier.
- **Models saved by `Trainer` are merged.** Version 0.2.0 merged nothing if the weights had other names than in the
  base, and did not say so. The result was the base, unchanged. This happened to all folders and uploads that `Trainer`
  or `AutoModelForSequenceClassification` had saved, if the base was a pre-trained model such as
  `microsoft/codebert-base`.
- **The layer norms are merged, too.** Transformers 5.0 to 5.5 saved those of CodeBERT, BERT and models like them under
  old names, `gamma` and `beta`. Earlier versions of MergeSE did not know these, so all layer norms of the merged model
  came from the base, unchanged.
- **Weights only count in relation to each other.** For TIES and DARE-TIES, the weights 0.5 and 0.5 used to give half
  the change that 1 and 1 gave. Now they mean the same. The result is another one than before, unless every model had
  the weight 1.
- **Models can come from different bases.** `--source-base` names the base of each model, so that its changes are
  measured from where it started. Without this, the difference between the bases was merged as if a model had learned
  it. MergeSE warns when the files of a model name another base than the one you gave, or when its weights are much
  further from it than fine-tuning usually leads.
- **WUDI treats CodeT5, PLBART and GPT-2 models in the right way.** It chose its layers by names that only fit CodeBERT
  and its like. In CodeT5 and PLBART models it also worked on the embeddings, and it merged the layers of GPT-2 models
  along the wrong side.
- **Layer swap** (`--method architecture`) scores each swap with the trained classifier of the model it starts from.
  Version 2.0.0 could use a random one. A base without a classifier is now refused.
- **`--limit` and `--eval-limit` pick rows at random**, always the same ones for the same file. They used to take the
  first rows, which in many files all belong to one class.

### Export again what you exported with 2.0.0 or earlier

Please export a model again if one of these is true:

- The output of `export`, or the log on the page, said `newly initialized`, `UNEXPECTED` or
  `not used when initializing`. The first list of the next section explains these words. The exported model then has
  random or untrained weights, and its answers mean nothing. This happened to models without a classifier, like most
  merged models, to those with one in a separate file (`classifier_head.bin`), and to checkpoints like those of LineVul.
- You exported to a folder, Transformers 5 was installed, and the model has no tokenizer files, only some of them, or a
  `tokenizer.json` that prepares or splits code in a way of its own. The folder can then hold another tokenizer.
- You exported a model for pairs of code to ONNX or TorchScript, and it tells the two pieces apart by `token_type_ids`,
  as BERT does, but not CodeBERT. The file does not take these, so its answers can differ from those of the model.

### Score some other models again, too

Scores of models that were not merged are the same as before, with a few exceptions. Please score a model again if you
find it in one of these three lists.

**What the output of `evaluate`, or the log on the page, said:**

- `newly initialized`. Random numbers were used in place of the weights that are named there. This happened to models
  without a trained classifier, like the pre-trained `microsoft/codebert-base`, which MergeSE now refuses to score. It
  also happened when the training script had saved the weights under other names, such as `module.roberta.…`. Now
  MergeSE finds them, or says why it cannot use them.
- `UNEXPECTED` or `not used when initializing`, next to names such as `encoder.roberta.…`. These trained weights were
  left out. This happened to checkpoints of LineVul, and of other scripts that put a whole model of transformers into a
  class of its own. They can hold the encoder or the classifier twice, and MergeSE could take the one that had never
  been trained. Names with `pooler` or `lm_head` in such a list do no harm.
- `using tokenizer from …`, and the name of a model that yours was not trained from. This happened if the tokenizer
  files of your model could not be read, for example because a newer version of Transformers had written them.

**What kind of model it is:**

- It has three or more classes, and the output of version 0.2.0 said `mode=binary`. That was so for all tasks with two
  classes, such as `clone_detection`, which is the default. It was also so for `custom` if the test data only had the
  classes 0 and 1. F1, precision and recall then left out every row in which the label or the answer was another class.
  A model with an accuracy of 0.84 got an F1 of 1.00. The accuracy was right.
- `id2label` in its `config.json` numbers the classes in another way, such as `{"0": "1", "1": "0"}` or
  `{"0": "79", "1": "89"}`. The labels were then taken for the wrong classes.
- Its `tokenizer.json` prepares or splits code in a way of its own, for example by turning it into lower case, and
  Transformers 5 was installed. The code was then read like that of the usual models of the same architecture.
- It has no tokenizer files, or only some of them. Its code may have been read with an empty tokenizer, or with that of
  another model.
- Its tokenizer adds padding on the left (`padding_side` in `tokenizer_config.json`), or, for a model like GPT-2, pads
  with another token than the one that `pad_token_id` in `config.json` stands for. The padding could then change the
  score, unless you used `--batch-size 1`.
- It has a single output, or can give several labels to one example. MergeSE now refuses to score such a model.

**What the test data looks like:**

- Its labels are not numbered from 0, but are, for example, 1 and 2, or -1 and 1. Or there is a class that the model
  does not have. Rows were then compared with the wrong class, counted as wrong, or left out of the F1.
- It names its classes, and the model gives the same names other numbers. If 1 is `vulnerable` in the data and `safe` in
  the model, even a perfect model had an F1 of 0. Names can be in a column `label_name` or `label_text`, or in a dataset
  on Hugging Face. The samples of MergeSE call their classes `not_clone` and `clone`.
- It is the sample of GPTCloneBench that came with MergeSE. Its rows held the wrong pairs: those labelled as clones had
  nothing to do with each other, and those labelled otherwise were almost the same twice. A good detector got a low
  score. This version has a new sample. If you make pairs from the benchmark yourself, note that each of its files holds
  both functions of a pair.
- It is a CSV file with spaces between the commas and the quotes of its cells, with double quotes inside of a cell that
  are not written twice, or with code that has commas but no quotes around it. The model then did not get the code as it
  is in the file.

In a few more cases, the old score is not wrong, but do not compare it with a new one:

- You used `--limit`, or a limit on the page. Now other rows are picked, see above.
- You used a dataset from Hugging Face with more than 5,000 rows on the page. A server now only reads the first 5,000.
- You used a dataset from Hugging Face on the page, and a model that reads more than 2,000 tokens at once. The page cut
  off each piece of code after 8,000 characters.
- The model has three or more classes, the test data only has the classes 0 and 1, and the output of version 2.0.0 said
  `mode=binary`. The F1 was that of class 1. Now it is the macro F1, as for all other test data of such a model.

### New

- A new web page: merge, evaluate, results, library and help. It shows what goes into a merge, checks it before
  anything runs, and scores several models on several data sets in one table that you can copy as CSV or LaTeX.
- `evaluate --head-from MODEL` scores an encoder with the classifier of another model.
- For a model with two classes, the F1 is that of the class which the test data calls 1, and `evaluate` says what this
  class is called. Only `commit_classification`, `type_inference` and `exception_type` use the macro F1, as before.
- `evaluate` and layer swaps warn if the labels of the test data seem to mean the opposite of what the model learned, or
  to number the classes in another order.
- Test data can be a sample that comes with MergeSE (`bundled://bigclonebench`) or a dataset on Hugging Face
  (`hf-dataset://owner/name`), not only a CSV file.
- The address of a page on Hugging Face can stand for the model or dataset it is about.
- A `pytorch_model.bin` can hold more than the weights. PyTorch Lightning and many training scripts save them next to the
  state of the optimizer, and MergeSE finds them there. A `classifier_head.bin` can hold the state dict of the layer alone.
- A layer swap can take the layers from a single model: `mergese merge model_b --base model_a --method architecture`.
- Every merged model comes with a model card and `merge_report.json`, which hold all settings, the versions of models
  and datasets from Hugging Face, and the command that repeats the merge. `merge` and `export` can also write their
  report to another file, with `--json-out`.
- All other reports and the result pages name these versions, too.
- An exported model is run next to the original, and only kept if both give the same results. The report and the
  result page show the Python code that runs it.
- An export to ONNX or TorchScript comes with its tokenizer and that code if `--output` names a folder, such as
  `merged_onnx/`. On the web page, it always does.
- `inspect` says why it calls models risky, and `merge` repeats the reasons as warnings. If no model was fine-tuned from
  the `--base`, both say so and name a better one. With `--source-base`, `inspect` compares each model with its own base,
  as `merge` does.
- Warnings about what quietly ruins results: other tokenizers, other bases, class names in another order, code that was
  cut off, test data with one class only, models that give every row the same label or hardly tell the classes apart, and
  layer swaps that are tested on the data that chose their layers.
- WUDI is about six times faster, and all methods need less than half the memory. Merging three UniXcoder models with
  WUDI took 26 minutes and 4.9 GB on three CPU cores. It takes 4 minutes and 1.7 GB.

### Fixed

- Models without their own tokenizer were read with the tokenizer of CodeBERT, or with an empty one, and got wrong
  scores.
- If some of a model's tokenizer files were missing, Transformers 5 could make up a tokenizer that reads all code as
  unknown words, and a perfect detector got an F1 of 0.67. Now MergeSE names what is missing.
- Some tokenizers prepare code in a way of their own, for example by turning it into lower case. Transformers 5 reads
  them like the usual ones of the architecture, and a perfect detector got an F1 of 0.67. Now they work as their files
  say.
- CodeT5's own tokenizer files can be read with Transformers 5, too. Those of PLBART and DeBERTa v3 could not be read,
  because the packages for them were not installed.
- Checkpoints of LineVul and of scripts like it hold the encoder and the classifier twice, once trained and once as they
  were at the start. MergeSE took the untrained encoder, and even a perfect detector gave every row the same label. Now it
  uses the trained parts and says so. If a checkpoint does not show which of two encoders or classifiers counts, none is
  used.
- The classifier of CodeXGLUE's clone detection is of a kind that MergeSE cannot run, and `evaluate` crashed on such a
  model. Now it says why it does not score it. The encoder can be merged.
- If a classifier looks as if it was never trained, there is a warning.
- Some models number their classes in another order than their outputs (`id2label` is `{"0": "1", "1": "0"}` or
  `{"0": "True", "1": "False"}`). Even a perfect one had an F1 of 0, because the labels of the test data were taken for
  places.
- If the test data names its classes, in a column `label_name` or `label_text` or in a dataset on Hugging Face, rows are
  matched by name. A model that numbers the same classes in another order was scored against the wrong ones.
- A double quote in the wrong place in a CSV file changed the code or joined several rows into one, without a word. Now
  such a file is refused if the mistake can be seen in it, and the message names the row. Spaces between a comma and the
  quotes of a cell do no harm.
- Test data in a JSON file, an Excel workbook or a zip file ended in a traceback. Now the message says how to get a CSV
  file.
- With a tokenizer that adds padding on the left, scores depended on `--batch-size`.
- A merged GPT-2 classifier gets the padding token that the fine-tuned models were trained with. Without one, it could
  not be used on several examples at once.
- One example with the text `</s>` in its code, which is also an HTML tag, stopped the evaluation of a CodeT5 or PLBART
  classifier.
- Weights that are all 0, percentages above 100 and other impossible settings were accepted.
- PCB let a model with the weight 0 change the result. Now such a model is left out, whatever the method is.
- Models with different numbers of attention heads, or with weights that are not numbers (NaN), were merged.
- Quantized models, with 8 or 4 bits for each number, were merged as if these were the weights. Now they are refused, and
  the message says what to do after a training with QLoRA.
- A model whose `config.json` asks for flash attention or names a quantization could only be scored on a computer that
  has the packages for it, and Transformers 5 downloaded compiled code for flash attention. With `"return_dict": false`,
  CodeT5, PLBART and GPT-2 classifiers could not be scored at all. Now MergeSE runs every model in the same way, and
  leaves such entries out of merged models.
- A LoRA adapter next to the weights of a model was left out without a word. Now there is a warning.
- A merge could overwrite one of its own inputs, and a failed merge left half a model behind. Now a command that fails,
  or that you or a batch system stop, leaves nothing behind, and an earlier merge in the output folder stays until the
  new one is complete.
- Two merges that wrote into the same folder at the same moment mixed up their files. Now one of them is saved, and the
  other ends with an error.
- If MergeSE may not write to the place for the result, it says so before the work starts, and not after it.
- With safetensors 0.8, nobody but you could read the weights of a merged or exported model. Now these files get the same
  rights as any other new file.
- A used-up disk quota or a limit for the size of files looked like a defect in MergeSE, and an export to TorchScript
  crashed. Now there is a sentence that says what to do.
- `evaluate` crashed on inputs longer than the model can read, on models in half precision and on CodeT5 encoders. With
  older versions of Transformers, it also crashed on DistilBERT and other models that do not take `token_type_ids`, if
  their tokenizer makes them.
- TorchScript files named folders of the computer they were made on, and with them the user. If you published such a
  file for a paper under double-blind review, replace it.
- `mergese tasks` named benchmarks that do not exist or are made for something else. The rows for commits, comments and
  exceptions now name the right ones.

### Changed

- PyTorch 2.6 to 2.15 and Transformers 4.40 or newer are required. PyTorch 2.16 can no longer open older model files,
  such as those of CodeBERT, and cannot write TorchScript.
- Reading datasets from Hugging Face needs version 4 or newer of the package `datasets`. Older ones can run programs
  that come with a dataset.
- Merged models are written as safetensors only.
- `merge` refuses an output folder that holds other files, or an earlier merge that was changed since, for example by
  training it further. So does `save_merged_checkpoint` in scripts. `export` never replaces a file, and `--json-out`
  replaces nothing but an earlier report.
- `export` goes by the ending of `--output` if there is no `--format`. `--output merged.onnx` used to make a folder of
  this name instead of an ONNX file.
- For scripts that import `mergese`: `detect_input_kind` is gone. `find_columns` in `mergese_data` tells more.
- `merge` refuses settings that the chosen method does not use, such as `--drop-rate` without `--method dare-ties`. It
  used to ignore them, and an experiment with several drop rates gave several copies of one model.
- An empty value is refused, such as that of `--weights "$WEIGHTS"` in a script that never set this variable. It used to
  count as none, so all models had the same weight.
- A CSV file with two columns called `label` is refused, and so is one with two of any other column that MergeSE reads.
  Earlier versions used the last one and did not say so.

### For people who run a server

**Please update public servers soon.** This version closes several ways to reach files of other visitors or of the
server itself. The first update from 0.2.0 or 2.0.0 takes a few more steps than usual, because your settings move to a
file of their own: [docs/DEPLOY.md](docs/DEPLOY.md#update-from-020-or-200) goes through them.

- **API keys no longer disappear.** Earlier versions deleted their own account database when nobody had started a job
  or used a key for 48 hours. After that, every job ended with an internal error until the server was restarted.
- **Jobs survive a restart.** Finished ones keep their results and stay in the list. Those that were running say that
  the server was restarted, instead of being gone.
- **Every job runs within limits** for its time, computing time and file size, and without the server's secrets.
  Downloads from Hugging Face happen in a process of their own. When the disk gets full, the downloaded models that
  nobody used for the longest time are deleted.
- **Models from Hugging Face are up to date and complete.** Earlier versions of the server kept the first copy forever,
  and used it even if some of its files had never arrived. Now every job asks for the current version, and its report
  names the version that it used.
- **The limit for the files of one visitor counts everything.** Only uploads were refused when somebody had used up their
  share. Now merges and exports are refused, too, and what is still being uploaded or computed counts. The space that
  stays free on the disk is kept free in the same way.
- **Many uploads at the same time no longer block the page for others.** The last visitors now hear at once that they
  have to wait a moment.
- Without nginx, 16 people who vanished in the middle of an upload stopped the server for everybody. Now a request ends
  by itself when nothing of it arrives for some minutes.
- **A group behind one address can use the page.** nginx refused most requests when a class or an office opened it
  together. This needs the new settings of nginx. `deploy/provision.sh --replace-nginx` installs them, or without Docker
  `deploy/install_nginx.py --replace-nginx`. Your address, https and all lines that you have added stay.
- The new settings of nginx also keep visitors' tokens and download links out of its logs, with two exceptions that
  [docs/SECURITY.md](docs/SECURITY.md) names.
- `/etc/nginx/sites-available/mergese` is your file now: it holds the address, https and who can open the page. Updates
  leave it alone and only replace MergeSE's own settings, in `/etc/nginx/mergese`.
- `deploy/provision.sh` switches sign-in on for new servers. It can be run again at any time, and leaves your settings
  and the firewall alone.
- Without Docker, `deploy/install_nginx.py` sets up nginx and gets a certificate.
- Without Docker, your settings are in `/etc/mergese.env` now, no longer in the service file, which every update
  replaces. `deploy/install_service.py` moves them there. Sign-in is on, unless you switch it off in that file.
- Without Docker, a job that ran out of memory stopped the server and the jobs of all others. Now only this job ends.
- `python server/app.py` only lets in your own computer now. To let in others, set `MERGESE_HOST=0.0.0.0`, and read
  [docs/SECURITY.md](docs/SECURITY.md) first.
- A MergeSE without sign-in, as on your own computer, is better protected against other web pages that you have open.
- Docker needed 3 CPUs to start MergeSE. On a smaller computer, use `MERGESE_CPUS=2 docker compose up -d --build`.
- A second server that would share the uploads or the results of another one does not start, and names the folder. Each
  of them would delete files that the other one still needs.
- Settings that cannot be used stop the server with a message that names them. A folder that cannot be read is named
  in the log.
- The log names every job that starts or ends. If a job ran out of memory or reached a limit of the server, the log
  says so. It also says when the disk has no room for an upload or a job.
- One upload whose folder the server cannot open no longer takes the library away from everybody.
- `MERGESE_CKPT_HOST` and `MERGESE_DEBUG` are gone. [docs/DEPLOY.md](docs/DEPLOY.md#offer-your-own-models) shows how to
  offer your own models, and `MERGESE_LOGLEVEL=debug` makes the log say more.

### For scripts that use the HTTP API

- All addresses of 2.0.0 still work. [docs/WEB.md](docs/WEB.md#http-api) now describes them completely, with an example.
- Every error is JSON with a sentence that says what is wrong, and often a hint and the name of the field.
- Jobs have a name, their progress, a short summary, and the command that does the same on your own computer. They can
  be deleted, and cancelled while they wait or download.
- An expired visitor token can be renewed, so that visitors keep their work and need not pass the check again.
- Downloads that broke off can be continued. The link for it works for six hours.
- A setting that the chosen method does not use is refused, unless it has its usual value. It used to be ignored.
- An upload in which two files have the same name is refused. The last one used to win, which could be the model of a
  checkpoint in a subfolder.
