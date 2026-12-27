// The engine speaks to people at a command line, and the server to programs, also when they work for this page. Here, their
// sentences get the words that one sees on the page. engine_sentences.json and server_sentences.json in tests/frontend hold
// each of them, before and after.

/** What a model, test data or a job is called, also after it was deleted. The store knows that and puts its function here. */
export const lookup = { name: () => "" };

/** `refs` are the ways in which a request may have named it. */
function gone(...refs) {
  const unknown = /^(server-)?dataset:/.test(refs[0]) ? "This test data" : "This model";
  return `${refs.map(lookup.name).find(Boolean) || unknown} is no longer on the server.`;
}

const CHANGES = [
  [/ with `mergese evaluate --head-from`/, " on the Evaluate page"],
  [/ \(on the command line: --head-from <that model>\)\./, ". On the Evaluate page, choose it under “Classifier from”."],
  [/, use (?:<folder of (.+?)>|(.+?)) as --base\./, ", choose $1$2 as the base model."],
  [/Merge with `--source-base [^`]*`, so/, "On the Merge page, choose for these models what they were fine-tuned from, so"],
  [/, merge with `--source-base [^`]*`, so/, ", choose on the Merge page what these models were fine-tuned from, so"],
  [/Tell `mergese merge` with --source-base which pre-trained model each one comes from\./,
    "On the Merge page, choose the pre-trained model that each one comes from."],
  [/To find out, name the base with --base\. Then each/, "To find out, choose a base model on the Merge page. Then each"],
  [/Name the right base with --source-base, or with --base if all models come from it\./,
    "On the Merge page, click “Fine-tuned from a different base” under the model and name the right one, or change the base model if all models come from it."],
  [/, the --source-base of (.+?), (.+?), so it is/, ", from which the changes of $1 are measured, $2, so it is"],
  [/, give - in its place\. Otherwise, give the/, ", choose that one in its place. Otherwise, choose the"],
  [/As its --source-base, give (.+), or - if that is the one after --base\./, "Choose $1."],
  [/ with the same --source-base options/, " of these models"],
  [/An architecture merge keeps the classifier of its base/, "A layer swap keeps the classifier of the model that it starts from"],
  [/--method architecture scores each layer swap, so its base needs/, "Each layer swap gets a score, so the model that it starts from needs"],
  [/Use one of your fine-tuned models as --base\./, "Put a model with a classifier first."],
  [/--method architecture swaps/, "Layer swap exchanges"],
  [/--encoder-only was given/, "you asked for the encoder only"],
  [/--include-heads asks for/, "You asked for"],
  [/Without --include-heads, only the encoders are merged\./, "Without this wish, only the encoders are merged."],
  [/, name that with --task\./, ", choose test data for that task."],
  [/--metric binary is for/, "The F1 of class 1 is for"],
  [/Use --metric macro\./, "Choose the average over all classes."],
  [/try another --format\./, "try another format."],
  [/Use --format huggingface or torchscript\./, "Choose Hugging Face or TorchScript."],
  [/Either install an older PyTorch \(([^)]*)\), or use a copy of this model that is saved as safetensors\. With the older PyTorch, (`[^`]*`) makes such a copy\./,
    "Upload a copy that is saved as safetensors. To make one, install an older PyTorch on your computer ($1), and run $2."],
  [/Add #config= and one of:/, "Add it again and name one of its subsets:"],
  [/Name them, for example #columns=code,label or #columns=code1,code2,label/, "Add it again and name them, for example code,label or code1,code2,label"],
  [/Choose one with #split=\S+\./, "Add it again with one of them."],
  [/Choose other columns with #columns=\./, "Add it again and name other columns."],
  [/, and only (\S+) is installed: pip install --upgrade transformers tokenizers/, ", and this server only has $1"],
  // From here on: the server.
  [/^Uploaded model not found: (\S+)\.$/, (_, id) => gone(`upload://${id}`)],
  [/^Uploaded dataset not found: (\S+)\.$/, (_, id) => gone(`dataset://${id}`)],
  [/^Job result not found: (\S+)\.$/, (_, id) => gone(`job://${id}/merged`, `job://${id}/exported`)],
  [/^([\w-]+:\/\/.+) (?:has just been deleted|is not on this server any more)\.$/, (_, ref) => gone(ref)],
  [/^models must name at least two models, and at most (\d+)\.$/, "Pick at most $1 models."],
  [/a smaller (?:eval_)?max_length/, "a smaller “Longest input”"],
  [/ A program that sends the files one by one can .*/, ""],
  [/the copy of hf-dataset:\/\//, "the copy of "],
];

/** A sentence of the engine or the server in the words of the page. */
export const inPageWords = (text) => CHANGES.reduce((t, [said, shown]) => t.replace(said, shown), text || "");

/** The report of a job, with everything that the page shows from it in the words of the page. */
export function reportInPageWords(report) {
  const { warnings = [], reasons = [], evaluate_problem: problem, head } = report;
  return { ...report, warnings: warnings.map(inPageWords), reasons: reasons.map(inPageWords), evaluate_problem: inPageWords(problem),
    head: head && head.reason ? { ...head, reason: inPageWords(head.reason) } : head };
}
