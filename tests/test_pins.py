"""What the workflows install is what a pull request showed.

A version alone names a release, and the files behind it can be swapped; a tag
on an action can be moved. So the packages are pinned to checksums and the
actions to commits, and these tests are what notices a line that is not — an
.in file edited without its .txt worked out again among them.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LISTS = ["requirements", "requirements-dev", ".github/audit/requirements"]

_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)")


def _name(text):
    return re.sub(r"[-_.]+", "-", text).lower()


def _entries(path):
    """The logical lines of a requirements file: comments and blanks dropped,
    lines continued with a backslash joined."""
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def _pins(path):
    found = (_PIN.match(line) for line in _entries(path))
    return {_name(match[1]): match[2] for match in found if match}


@pytest.mark.parametrize("name", LISTS)
def test_every_package_installed_has_a_version_and_a_checksum(name):
    packages = [line for line in _entries(ROOT / f"{name}.txt") if not line.startswith("--")]
    assert packages
    for line in packages:
        assert _PIN.match(line), line[:80]
        assert "--hash=sha256:" in line, line[:80]


@pytest.mark.parametrize("name", LISTS)
def test_nothing_is_built_from_source(name):
    # A source package runs its own setup code on the machine that installs it.
    assert "--only-binary :all:" in _entries(ROOT / f"{name}.txt")


@pytest.mark.parametrize("name", LISTS)
def test_the_worked_out_list_is_that_of_the_one_people_edit(name):
    asked, given = _pins(ROOT / f"{name}.in"), _pins(ROOT / f"{name}.txt")
    assert asked
    assert asked == {package: given.get(package) for package in asked}


def test_the_checks_run_on_the_versions_the_site_runs_on():
    site, checks = _pins(ROOT / "requirements.txt"), _pins(ROOT / "requirements-dev.txt")
    assert site.items() <= checks.items()


def _workflows():
    return sorted((ROOT / ".github" / "workflows").glob("*.yml"))


def test_every_action_is_pinned_to_a_commit():
    used = [(path.name, line.strip()) for path in _workflows()
            for line in path.read_text(encoding="utf-8").splitlines()
            if re.match(r"\s*(- )?uses:", line)]
    assert used
    for name, line in used:
        assert re.search(r"uses: [\w./-]+@[0-9a-f]{40}\b", line), f"{name}: {line}"


def test_the_workflows_install_nothing_without_its_checksum():
    installs = [(path.name, line.strip()) for path in _workflows()
                for line in path.read_text(encoding="utf-8").splitlines()
                if re.search(r"\bpip3? install\b", line)]
    assert installs
    for name, line in installs:
        assert "--require-hashes" in line, f"{name}: {line}"
