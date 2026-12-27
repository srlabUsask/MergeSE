"""The engine's sentences name options of the command line. The page shows the same sentences to people who see no command
line, so frontend/js/words.js changes them. This keeps the two together."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWN = json.loads((ROOT / "tests" / "frontend" / "engine_sentences.json").read_text(encoding="utf-8"))
OPTION = re.compile(r"(?<![\w-])--[a-z]|`mergese |[Aa]rchitecture merge|#(?:config|split|columns)=")
# These only write to a terminal or into a model card, or describe the options themselves.
ELSEWHERE = {"cli", "main", "_merge_card", "_loading_section", "_setting"}


def text(node):
    """What a piece of code makes of a sentence, with X for everything that is filled in, and | between two versions."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else "X"
    if isinstance(node, ast.JoinedStr):
        return "".join(map(text, node.values))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return text(node.left) + text(node.right)
    return f"{text(node.body)}|{text(node.orelse)}" if isinstance(node, ast.IfExp) else "X"


def sentences(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        if node.name not in ELSEWHERE and not node.name.startswith("cmd_"):
            for child in node.body[ast.get_docstring(node) is not None:]:
                yield from sentences(child)
    elif isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.IfExp)) and OPTION.search(text(node)):
        yield text(node)
    else:
        for child in ast.iter_child_nodes(node):
            yield from sentences(child)


def test_every_sentence_with_an_option_is_known():
    """After a change here: is it a sentence that can reach the page? Then say in engine_sentences.json how the page shows it,
    and add what is missing to frontend/js/words.js. If only wrong options lead to it, put it into the other list."""
    found = {sentence for path in sorted(ROOT.glob("mergese*.py"))
             for part in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(part, (ast.FunctionDef, ast.ClassDef))
             for sentence in sentences(part)}
    known = [entry["engine"] for entry in KNOWN["on the page"]] + KNOWN["only on the command line"]
    assert len(known) == len(set(known))
    assert found == set(known)


def test_the_engine_still_says_what_the_table_of_scores_knows():
    """The table points to the notes of an evaluation, but not to those that one of its remarks tells already.
    frontend/js/rules.js knows these by their words, TOLD and BEHIND_A_REMARK."""
    said = {text(node) for path in ROOT.glob("mergese*.py") for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))}
    assert {*KNOWN["told by the table of scores"], *KNOWN["behind a remark of the table"]} - said == set()


def test_the_server_still_says_what_the_page_changes():
    """Its sentences name fields of a request, or numbers of files. If one of them changed, frontend/js/words.js and
    tests/frontend/server_sentences.json have to follow."""
    changed = json.loads((ROOT / "tests" / "frontend" / "server_sentences.json").read_text(encoding="utf-8"))
    said = {text(node) for path in (ROOT / "server").glob("*.py")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))}
    said = [re.compile(re.escape(s).replace("X", ".+")) for s in said if len(s.replace("X", "")) > 15]
    assert not [pair["server"] for pair in changed if not any(sentence.fullmatch(pair["server"]) for sentence in said)]
