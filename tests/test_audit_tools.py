"""Regression tests for the auditor's client-side tools: the pre-push hook, the wrapper and the review script.

Why this test exists: the hook, ``install/vva-audit-run`` and ``install/vva-review-bundle`` are the
deterministic half of the A6 audit. Until now their behaviour was only checked by hand and by the
auditor (an LLM). These tests pin it down without root, without the ``vva-audit`` user and without
network access:

* the hook runs against synthetic repositories in ``tmp_path``; ``sudo`` is replaced on ``PATH`` by a
  fake that records the audited range and prints a canned report;
* the wrapper is *sourced* (its ``main`` only runs when executed) so its checkout and ``/etc`` checks
  can be called on temporary directories;
* the review script's location guard and protected-path detection run on a synthetic bundle.

Owner-only file: like ``install/`` and ``.githooks/``, it is drafted and committed by the owner, never
by the builder (``install/vva-review-bundle`` flags any change to it).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".githooks" / "pre-push"
WRAPPER = ROOT / "install" / "vva-audit-run"
REVIEW = ROOT / "install" / "vva-review-bundle"
ZERO = "0" * 40
CLEAN = "FINDINGS: critical=0 high=0 medium=0 low=0"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git and bash",
)

FAKE_SUDO = """#!/bin/bash
cat > /dev/null
printf '%s\\n' "${@: -1}" >> "$FAKE_LOG"
cat "$FAKE_REPORT"
"""


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    out = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True, env=env)
    return out.stdout.strip()


def _clone(*args: str | Path) -> None:
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    subprocess.run(["git", "clone", "-q", *map(str, args)], check=True, capture_output=True, env=env)


def _commit(repo: Path, name: str, text: str = "x\n") -> str:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", name)
    return _git(repo, "rev-parse", "HEAD")


class HookEnv:
    """A work clone with an ``origin`` remote, a fake ``sudo`` and a canned audit report."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        seed = tmp_path / "seed"
        seed.mkdir()
        _git(seed, "init", "-q", "-b", "main")
        self.c1 = _commit(seed, "a.txt")
        self.c2 = _commit(seed, "b.txt")
        self.c3 = _commit(seed, "c.txt")
        remote = tmp_path / "remote.git"
        _clone("--bare", seed, remote)
        self.work = tmp_path / "work"
        _clone(remote, self.work)
        _git(self.work, "remote", "set-head", "origin", "main")
        bindir = tmp_path / "bin"
        bindir.mkdir()
        sudo = bindir / "sudo"
        sudo.write_text(FAKE_SUDO, encoding="utf-8")
        sudo.chmod(0o755)
        self.log = tmp_path / "audited.log"
        self.report = tmp_path / "report.md"
        self.set_report(f"{CLEAN}\nVERDICT: APPROVE")
        self.env = {
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
            "FAKE_REPORT": str(self.report),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
        }
        self.env.pop("VVA_AUDIT", None)

    def set_report(self, text: str) -> None:
        self.report.write_text(text + "\n", encoding="utf-8")

    def push(self, *lines: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(HOOK), "origin", "x"],
            cwd=self.work,
            input="".join(line + "\n" for line in lines),
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )

    def audited(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").split() if self.log.exists() else []

    def branch(self, name: str, start: str, file: str) -> str:
        _git(self.work, "switch", "-q", "-c", name, start)
        sha = _commit(self.work, file)
        _git(self.work, "switch", "-q", "main")
        return sha


@pytest.fixture
def hook(tmp_path: Path) -> HookEnv:
    return HookEnv(tmp_path)


# ------------------------------------------------------------------------- pre-push hook
def test_fast_forward_audits_remote_to_local(hook: HookEnv) -> None:
    result = hook.push(f"refs/heads/main {hook.c3} refs/heads/main {hook.c1}")
    assert result.returncode == 0, result.stderr
    assert hook.audited() == [f"{hook.c1}..{hook.c3}"]


def _findings(critical: int = 0, high: int = 0, medium: int = 0, low: int = 0) -> str:
    return f"FINDINGS: critical={critical} high={high} medium={medium} low={low}"


@pytest.mark.parametrize(
    ("report", "code"),
    [
        (f"{CLEAN}\nVERDICT: APPROVE", 0),
        (f"[MEDIUM] x\n{_findings(medium=1)}\nVERDICT: APPROVE_WITH_CHANGES", 0),
        (f"[LOW] Grouped\n{_findings(low=1)}\nVERDICT: APPROVE_WITH_CHANGES", 0),
        (f"[HIGH] x\n{_findings(high=1)}\nVERDICT: APPROVE_WITH_CHANGES", 1),
        (f"[CRITICAL] x\n{_findings(critical=1)}\nVERDICT: APPROVE", 1),
        (f"{CLEAN}\nVERDICT: REQUEST_CHANGES", 1),
        ("no verdict here", 1),
        (f"{CLEAN}\nVERDICT: APPROVE\ntrailing text", 1),
        # FINDINGS is mandatory, exact, and right before the VERDICT (owner decision).
        ("VERDICT: APPROVE", 1),
        ("FINDINGS: critical=0 high=0\nVERDICT: APPROVE", 1),
        ("findings: critical=0 high=0 medium=0 low=0\nVERDICT: APPROVE", 1),
        (f"{CLEAN}\nsome text\nVERDICT: APPROVE", 1),
        # FINDINGS alone blocks, even with no tagged finding line...
        (f"{_findings(high=1)}\nVERDICT: APPROVE_WITH_CHANGES", 1),
        # Counts are compared as strings: a huge count must not wrap around to zero.
        ("FINDINGS: critical=18446744073709551615 high=1 medium=0 low=0\nVERDICT: APPROVE", 1),
        ("FINDINGS: critical=00 high=000 medium=0 low=0\nVERDICT: APPROVE", 0),
        # ...and the tag regex is still a safety net if FINDINGS undercounts.
        (f"[HIGH] x\n{CLEAN}\nVERDICT: APPROVE_WITH_CHANGES", 1),
    ],
)
def test_verdict_and_blocking_severities(hook: HookEnv, report: str, code: int) -> None:
    hook.set_report(report)
    result = hook.push(f"refs/heads/main {hook.c3} refs/heads/main {hook.c1}")
    assert result.returncode == code, result.stderr


@pytest.mark.parametrize(
    "line",
    [
        "**[HIGH]** bold",
        "### [HIGH] heading",
        "- [CRITICAL] list item",
        "  [HIGH] indented",
        "> [HIGH] quote",
        "`[HIGH]` x",
        "1. [HIGH] numbered",
        "2) [CRITICAL] numbered",
        "| [HIGH] | table row |",
        "[High] mixed case",
        "[ALTA] Spanish label",
        "[CRÍTICO] Spanish label",
        "[crítica] lower case",
    ],
)
def test_markdown_wrapped_blocking_severities_still_block(hook: HookEnv, line: str) -> None:
    hook.set_report(f"{line}\n{CLEAN}\nVERDICT: APPROVE_WITH_CHANGES")
    result = hook.push(f"refs/heads/main {hook.c3} refs/heads/main {hook.c1}")
    assert result.returncode == 1, result.stderr
    assert "CRITICAL/HIGH" in result.stderr


def test_a_severity_mentioned_mid_sentence_does_not_block(hook: HookEnv) -> None:
    report = "Summary mentions [HIGH] only in passing.\n**[MEDIUM]** x\n| [MEDIUM] | y |\n[ALTERNATIVA] z"
    hook.set_report(f"{report}\n{_findings(medium=2)}\nVERDICT: APPROVE_WITH_CHANGES")
    result = hook.push(f"refs/heads/main {hook.c3} refs/heads/main {hook.c1}")
    assert result.returncode == 0, result.stderr


def test_non_fast_forward_to_default_branch_is_blocked_without_auditing(hook: HookEnv) -> None:
    other = hook.branch("other", hook.c1, "z.txt")
    result = hook.push(f"refs/heads/other {other} refs/heads/main {hook.c3}")
    assert result.returncode == 1
    assert "default branch" in result.stderr
    assert hook.audited() == []


def test_rewind_of_default_branch_is_blocked(hook: HookEnv) -> None:
    _git(hook.work, "branch", "old", hook.c1)
    result = hook.push(f"refs/heads/old {hook.c1} refs/heads/main {hook.c3}")
    assert result.returncode == 1
    assert hook.audited() == []


def test_force_push_to_other_branch_audits_what_it_adds(hook: HookEnv) -> None:
    other = hook.branch("other", hook.c1, "z.txt")
    result = hook.push(f"refs/heads/other {other} refs/heads/topic {hook.c3}")
    assert result.returncode == 0, result.stderr
    assert "not audited" in result.stderr
    assert hook.audited() == [f"{hook.c1}..{other}"]


def test_rewind_of_other_branch_has_nothing_to_audit(hook: HookEnv) -> None:
    _git(hook.work, "branch", "old", hook.c1)
    result = hook.push(f"refs/heads/old {hook.c1} refs/heads/topic {hook.c3}")
    assert result.returncode == 0, result.stderr
    assert "no new commits" in result.stderr
    assert hook.audited() == []


def test_annotated_tag_on_new_commit_is_peeled(hook: HookEnv) -> None:
    new = hook.branch("feat", hook.c3, "n.txt")
    _git(hook.work, "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "v1", "-m", "v1", new)
    tag_object = _git(hook.work, "rev-parse", "v1")
    assert tag_object != new
    result = hook.push(f"refs/tags/v1 {tag_object} refs/tags/v1 {ZERO}")
    assert result.returncode == 0, result.stderr
    assert hook.audited() == [f"{hook.c3}..{new}"]


def test_ref_that_does_not_match_its_sha_is_blocked(hook: HookEnv) -> None:
    result = hook.push(f"refs/heads/main {hook.c2} refs/heads/main {hook.c1}")
    assert result.returncode == 1
    assert hook.audited() == []


def test_missing_origin_head_is_blocked(hook: HookEnv) -> None:
    _git(hook.work, "remote", "set-head", "origin", "-d")
    result = hook.push(f"refs/heads/main {hook.c3} refs/heads/main {hook.c1}")
    assert result.returncode == 1
    assert "origin's default branch" in result.stderr


# ------------------------------------------------------------------------------- wrapper
def _source_wrapper(script: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'source "{WRAPPER}"; {script}'],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _nested_repo(tmp_path: Path) -> tuple[Path, str]:
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    for name in (
        "AGENTS.md",
        "docs/x/AGENTS.md",
        "docs/CLAUDE.md",
        "docs/CONTEXT.md",
        "b/opencode.jsonc",
        "install/vva-audit/opencode/opencode.json",
        "a/.opencode/agents/evil.md",
        "a/.claude/s.md",
        "c/.agents/k.md",
        "prompts/root.md",
        "src/app/prompts/vlm.md",
        "install/vva-audit/opencode/prompts/vva-audit.md",
        "keep.py",
        "docs/AGENTS.md.txt",
    ):
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")
    _git(src, "add", "-A")
    _git(src, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "seed")
    tip = _git(src, "rev-parse", "HEAD")
    bundle = tmp_path / "in.bundle"
    _git(src, "bundle", "create", "-q", str(bundle), "main")
    return bundle, tip


def test_wrapper_checkout_drops_agent_config_at_any_depth_and_prompts_only_at_root(tmp_path: Path) -> None:
    bundle, tip = _nested_repo(tmp_path)
    repo = tmp_path / "repo"
    result = _source_wrapper(f'clone_checkout "{bundle}" "{repo}" "{tip}" "{tip}"', tmp_path)
    assert result.returncode == 0, result.stderr
    files = sorted(str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts)
    assert files == [
        "docs/AGENTS.md.txt",
        "install/vva-audit/opencode/prompts/vva-audit.md",
        "keep.py",
        "src/app/prompts/vlm.md",
    ]


def test_wrapper_rejects_an_excluded_name_left_in_the_checkout(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "z" / ".claude").mkdir(parents=True)
    result = _source_wrapper(f'check_no_excluded "{checkout}"', tmp_path)
    assert result.returncode == 11
    assert "z/.claude" in result.stderr


def test_wrapper_rejects_a_root_prompts_dir_left_in_the_checkout(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "prompts").mkdir(parents=True)
    result = _source_wrapper(f'check_no_excluded "{checkout}"', tmp_path)
    assert result.returncode == 11


def test_wrapper_rejects_a_commit_missing_from_the_bundle(tmp_path: Path) -> None:
    bundle, tip = _nested_repo(tmp_path)
    result = _source_wrapper(f'clone_checkout "{bundle}" "{tmp_path / "repo"}" "{"1" * 40}" "{tip}"', tmp_path)
    assert result.returncode == 10


@pytest.mark.skipif(os.geteuid() == 0, reason="as root every file is root-owned")
def test_wrapper_etc_tree_check_rejects_files_not_owned_by_root(tmp_path: Path) -> None:
    (tmp_path / "opencode").mkdir()
    (tmp_path / "opencode" / "AGENTS.md").write_text("x\n", encoding="utf-8")
    result = _source_wrapper(f'check_root_tree 8 "{tmp_path / "opencode"}"', tmp_path)
    assert result.returncode == 8


@pytest.mark.skipif(os.geteuid() == 0, reason="root can enter a mode-000 directory")
def test_wrapper_leaves_an_unreadable_caller_cwd_before_the_etc_checks(tmp_path: Path) -> None:
    # sudo keeps the caller's cwd (carlosr's 750 repo), which vva-audit cannot enter.
    # GNU find fails there ("cannot restore initial working directory") once it descends
    # into a subdirectory, so main must leave the cwd before check_etc runs find.
    tree = tmp_path / "opencode"
    (tree / "commands").mkdir(parents=True)
    locked = tmp_path / "locked"
    locked.mkdir()
    # The shell starts inside locked and only then drops its permissions: subprocess
    # cannot chdir into a mode-000 directory, but a process already there stays there.
    script = (
        "chmod 000 .; "
        "check_user() { :; }; resolve_opencode() { echo /bin/true; }; "
        f'check_etc() {{ find "{tree}" -type l -print -quit >/dev/null || exit 8; pwd; exit 0; }}; '
        f'main "{"a" * 40}..{"b" * 40}"'
    )
    try:
        result = _source_wrapper(script, locked)
    finally:
        locked.chmod(0o700)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "/"


@pytest.mark.parametrize("bad", ["bad", f"{'a' * 40}..{'b' * 39}", f"{'A' * 40}..{'b' * 40}", ""])
def test_wrapper_rejects_malformed_ranges(tmp_path: Path, bad: str) -> None:
    result = _source_wrapper(f'check_range "{bad}"', tmp_path)
    assert result.returncode == 2


# ------------------------------------------------------------------------- review script
def _review(cwd: Path, home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    return subprocess.run(["bash", str(REVIEW), *args], cwd=cwd, capture_output=True, text=True, env=env, check=False)


def test_review_refuses_to_run_outside_home_before_running_git(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "taller"
    outside.mkdir()
    (outside / "x.bundle").write_text("not a bundle\n", encoding="utf-8")
    result = _review(outside, home, "x.bundle")
    assert result.returncode == 3
    assert "trusted repository" in result.stderr


class ReviewEnv:
    """A trusted repository under a fake HOME and a taller clone that produces bundles."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.home = tmp_path / "home"
        self.trusted = self.home / "vva"
        self.trusted.mkdir(parents=True)
        _git(self.trusted, "init", "-q", "-b", "main")
        _commit(self.trusted, "keep.py")
        self.taller = tmp_path / "taller"
        _clone(self.trusted, self.taller)

    def bundle(self, branch: str, *files: str) -> Path:
        _git(self.taller, "switch", "-q", "-c", branch, "main")
        for name in files:
            _commit(self.taller, name)
        path = self.tmp / f"{branch}.bundle"
        _git(self.taller, "bundle", "create", "-q", str(path), f"main..{branch}")
        return path

    def review(
        self, bundle: Path, wrapper: Path = WRAPPER, base: str = "main", path_prefix: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        # Sourced, so the wrapper under test is this commit's install/vva-audit-run (or a
        # synthetic one), not whatever happens to be installed in /usr/local/bin.
        env = {**os.environ, "HOME": str(self.home), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
        if path_prefix is not None:
            env["PATH"] = f"{path_prefix}:{env['PATH']}"
        return subprocess.run(
            ["bash", "-c", f'source "{REVIEW}"; review "{wrapper}" "{bundle}" "{base}"'],
            cwd=self.trusted,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )


@pytest.fixture
def rev(tmp_path: Path) -> ReviewEnv:
    return ReviewEnv(tmp_path)


def test_review_passes_a_clean_branch(rev: ReviewEnv) -> None:
    result = rev.review(rev.bundle("clean", "src/ok.py", "src/app/prompts/vlm.md"))
    assert result.returncode == 0, result.stderr
    assert "ok: no protected path changed" in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        "src/app/AGENTS.md",
        "AGENTS.md",
        "opencode.json",
        "x/opencode.json",
        "b/opencode.jsonc",
        "x/.opencode/agents/evil.md",
        "docs/CLAUDE.md",
        "prompts/p.md",
        "install/vva-audit-run",
        ".githooks/pre-push",
        "docs/guia-opencode-ubuntu.md",
        "docs/security-decisions.md",
        "tests/test_audit_tools.py",
        ".gitattributes",
        "src/app/.gitattributes",
        ".gitmodules",
        "tests/conftest.py",
        "conftest.py",
        "src/app/conftest.py",
        "pyproject.toml",
        "pytest.ini",
        "tox.ini",
        "setup.cfg",
    ],
)
def test_review_flags_protected_paths(rev: ReviewEnv, path: str) -> None:
    result = rev.review(rev.bundle("dirty", "src/ok.py", path))
    assert result.returncode == 1, result.stderr
    assert path in result.stdout


def test_review_reports_refs_that_are_not_branches(rev: ReviewEnv) -> None:
    _git(rev.taller, "switch", "-q", "-c", "work", "main")
    _commit(rev.taller, "src/ok.py")
    _git(rev.taller, "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "v1", "-m", "v1")
    bundle = rev.tmp / "all.bundle"
    _git(rev.taller, "bundle", "create", "-q", str(bundle), "main..work", "refs/tags/v1")
    result = rev.review(bundle)
    assert result.returncode == 1, result.stderr
    assert "refs/tags/v1" in result.stdout
    assert _git(rev.trusted, "tag", "--list") == ""  # listed, never imported


def test_review_ignores_a_smuggled_tag_named_like_the_base(rev: ReviewEnv) -> None:
    # The builder adds a protected file in C1, an innocent C2, and a tag "main" on C1: if the
    # tag reached the trusted repo, "main" would resolve to C1 and hide AGENTS.md.
    _git(rev.taller, "switch", "-q", "-c", "x", "main")
    c1 = _commit(rev.taller, "src/app/AGENTS.md")
    _commit(rev.taller, "src/ok.py")
    _git(rev.taller, "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "main", "-m", "evil", c1)
    bundle = rev.tmp / "smuggled.bundle"
    _git(rev.taller, "bundle", "create", "-q", str(bundle), "refs/heads/main..refs/heads/x", "refs/tags/main")
    result = rev.review(bundle)
    assert result.returncode == 1, result.stderr
    assert "src/app/AGENTS.md" in result.stdout
    assert "refs/tags/main" in result.stdout
    assert _git(rev.trusted, "tag", "--list") == ""


def test_review_lists_head_of_an_all_bundle_as_not_imported(rev: ReviewEnv) -> None:
    _git(rev.taller, "switch", "-q", "-c", "work", "main")
    _commit(rev.taller, "src/ok.py")
    bundle = rev.tmp / "all.bundle"
    _git(rev.taller, "bundle", "create", "-q", str(bundle), "--all")
    result = rev.review(bundle)
    assert result.returncode == 1, result.stderr
    assert "HEAD" in result.stdout.split("NOT imported", 1)[-1]


def test_review_rejects_an_unknown_base(rev: ReviewEnv) -> None:
    assert rev.review(rev.bundle("clean", "src/ok.py"), base="nope").returncode == 2


def test_review_rejects_a_branch_name_outside_plain_ascii(rev: ReviewEnv) -> None:
    # git's check-ref-format accepts bytes >= 0x80 (for example a UTF-8 C1 control); the
    # script prints branch names and builds refspecs from them, so it only accepts plain ASCII.
    result = rev.review(rev.bundle("café", "src/ok.py"))
    assert result.returncode == 4, result.stdout + result.stderr
    assert _git(rev.trusted, "for-each-ref", "refs/remotes/taller") == ""


def test_review_reads_a_private_copy_and_leaves_the_mailbox_untouched(rev: ReviewEnv) -> None:
    bundle = rev.bundle("clean", "src/ok.py")
    before = bundle.read_bytes()
    result = rev.review(bundle)
    assert result.returncode == 0, result.stderr
    assert bundle.read_bytes() == before
    assert "in.bundle" not in result.stdout + result.stderr


def test_review_rejects_a_copy_that_is_not_a_regular_file(rev: ReviewEnv) -> None:
    # Simulates the builder swapping the mailbox file for a symlink right before the copy:
    # cp -P would then copy the symlink itself. A fake cp produces exactly that result.
    bindir = rev.tmp / "fakebin"
    bindir.mkdir()
    fake_cp = bindir / "cp"
    fake_cp.write_text('#!/bin/bash\nln -s "${@: -2:1}" "${@: -1}"\n', encoding="utf-8")
    fake_cp.chmod(0o755)
    result = rev.review(rev.bundle("clean", "src/ok.py"), path_prefix=bindir)
    assert result.returncode == 4, result.stdout + result.stderr
    assert "changed type" in result.stderr
    assert _git(rev.trusted, "for-each-ref", "refs/remotes/taller") == ""


# The builder can swap the mailbox file for a FIFO between the regular-file check and the
# copy. private_copy is called directly with small bounds so these tests stay fast; review()
# uses COPY_TIMEOUT_S and COPY_MAX_KIB.
def _private_copy(tmp_path: Path, script: str, timeout_s: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'source "{REVIEW}"; {script}'],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_s,
    )


def test_private_copy_stops_a_fifo_with_no_writer(tmp_path: Path) -> None:
    fifo = tmp_path / "in.bundle"
    os.mkfifo(fifo)
    result = _private_copy(tmp_path, f'private_copy "{fifo}" "{tmp_path / "copy"}" 1 64')
    assert result.returncode == 4, result.stderr
    assert "could not copy" in result.stderr


def test_private_copy_stops_a_fifo_with_an_endless_writer(tmp_path: Path) -> None:
    fifo = tmp_path / "in.bundle"
    os.mkfifo(fifo)
    copy = tmp_path / "copy"
    result = _private_copy(tmp_path, f'(yes > "{fifo}") 2>/dev/null & private_copy "{fifo}" "{copy}" 10 64')
    assert result.returncode == 4, result.stderr
    assert "could not copy" in result.stderr
    assert "límite" not in result.stderr and "limit exceeded" not in result.stderr  # no job-status noise
    assert copy.stat().st_size <= 64 * 1024


def test_private_copy_rejects_a_regular_file_over_the_size_limit(tmp_path: Path) -> None:
    big = tmp_path / "big.bundle"
    big.write_bytes(b"\0" * (100 * 1024))
    assert _private_copy(tmp_path, f'private_copy "{big}" "{tmp_path / "copy"}" 10 64').returncode == 4


def test_private_copy_rejects_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("x\n", encoding="utf-8")
    link = tmp_path / "link.bundle"
    link.symlink_to(target)
    result = _private_copy(tmp_path, f'private_copy "{link}" "{tmp_path / "copy"}" 10 64')
    assert result.returncode == 4
    assert "changed type" in result.stderr


def test_private_copy_copies_a_regular_file(tmp_path: Path) -> None:
    src = tmp_path / "in.bundle"
    src.write_bytes(b"bundle bytes\n")
    copy = tmp_path / "copy"
    result = _private_copy(tmp_path, f'private_copy "{src}" "{copy}" 10 64')
    assert result.returncode == 0, result.stderr
    assert copy.read_bytes() == b"bundle bytes\n"
    assert not copy.is_symlink()


def test_review_rejects_a_bundle_without_branches(rev: ReviewEnv) -> None:
    _git(rev.taller, "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "v1", "-m", "v1")
    bundle = rev.tmp / "tags.bundle"
    _git(rev.taller, "bundle", "create", "-q", str(bundle), "refs/tags/v1")
    assert rev.review(bundle).returncode == 4


@pytest.mark.parametrize(
    "wrapper_text",
    [
        None,  # no wrapper at all
        "readonly EXCLUDED_ROOT_NAMES=(prompts)\n",  # no EXCLUDED_NAMES
        "readonly EXCLUDED_NAMES=(CLAUDE.md)\nreadonly EXCLUDED_ROOT_NAMES=(prompts)\n",  # AGENTS.md missing
        "readonly EXCLUDED_NAMES=(AGENTS.md opencode.json .opencode)\n",  # no EXCLUDED_ROOT_NAMES
        "readonly EXCLUDED_NAMES=(AGENTS.md opencode.json .opencode *)\nreadonly EXCLUDED_ROOT_NAMES=(prompts)\n",
    ],
)
def test_review_fails_closed_when_the_wrapper_lists_cannot_be_read(rev: ReviewEnv, wrapper_text: str | None) -> None:
    wrapper = rev.tmp / "fake-vva-audit-run"
    if wrapper_text is not None:
        wrapper.write_text("#!/bin/bash\n" + wrapper_text, encoding="utf-8")
    result = rev.review(rev.bundle("dirty", "src/app/AGENTS.md"), wrapper=wrapper)
    assert result.returncode == 5, result.stdout + result.stderr
    assert "ok: no protected path changed" not in result.stdout
