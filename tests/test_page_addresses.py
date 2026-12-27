"""People paste addresses of Hugging Face into the page and into commands, and both must take them for the same thing.
The page has its own reader (readAddress in frontend/js/rules.js), which tests/frontend/logic.test.mjs tests with the
same addresses."""
import json
import re
from pathlib import Path

import pytest

from mergese_data import _NO_OWNERS, _OF_A_FILE, _OF_A_VERSION, WITHOUT_OWNER, HubDataset, from_address
from mergese_tasks import UserError

ROOT = Path(__file__).resolve().parents[1]
KNOWN = json.loads((ROOT / "tests" / "frontend" / "addresses.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("address, name", KNOWN["models"].items())
def test_models(address, name):
    assert from_address(address) == name


@pytest.mark.parametrize("address, parts", KNOWN["datasets"].items())
def test_datasets(address, parts):
    columns = {"columns": tuple(parts["columns"].split(","))} if "columns" in parts else {}
    assert HubDataset.parse(from_address(address)) == HubDataset(**{**parts, **columns})


@pytest.mark.parametrize("address, words", [
    *((address, f"version {version} of {name},") for address, (name, version) in KNOWN["versions"].items()),
    *((address, f"about {part} in {name}," if "/datasets/" in address else f"about the folder {part} of {name},")
      for address, (name, part) in KNOWN["inside"].items()),
    *((address, "cannot tell which model or dataset") for address in KNOWN["other pages"])])
def test_addresses_that_cannot_be_used(address, words):
    with pytest.raises(UserError, match=re.escape(words)):
        from_address(address)


@pytest.mark.parametrize("rows, fine", [
    *((rows, True) for rows in KNOWN["rows"]["good"]), *((rows, False) for rows in KNOWN["rows"]["bad"])])
def test_rows_of_a_dataset(rows, fine):
    parts = zip(("config", "split", "columns"), rows)
    ref = "hf-dataset://org/x" + "".join(f"#{key}={value}" for key, value in parts if value)
    if fine:
        HubDataset.parse(ref)
    else:
        with pytest.raises(UserError):
            HubDataset.parse(ref)


def test_the_page_knows_the_same_names():
    script = (ROOT / "frontend" / "js" / "rules.js").read_text(encoding="utf-8")

    def listed(name):
        return set(re.search(rf"const {name} = new Set\(`([^`]*)`", script)[1].split())
    assert listed("WITHOUT_OWNER") == WITHOUT_OWNER
    assert listed("NO_OWNERS") == _NO_OWNERS
    assert listed("OF_A_FILE") == _OF_A_FILE
    assert listed("OF_A_VERSION") == _OF_A_VERSION
