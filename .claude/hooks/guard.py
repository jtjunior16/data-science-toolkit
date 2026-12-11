#!/usr/bin/env python3
"""PreToolUse gate for Claude's actions (universal-rules §2 and §5).

Blocks (exit 2, reason on stderr so Claude sees it):
  1. Reading, editing or grepping .env files (except .env.example)
  2. Bash commands that touch .env, except the allowed paths:
     scripts/sync_env.py, `cp .env.example .env` when .env doesn't exist,
     `--env-file .env` (loads values into a tool without showing them), and
     read-only git metadata (`git check-ignore`, `git status`, `git ls-files`).
     Quoted text, comments and heredoc bodies are data and aren't scanned,
     unless an interpreter (python, bash, node, pwsh …) runs them as code.
  3. Force-pushes: plain --force anywhere; any force to main/master
  4. Creating a branch whose name breaks `type/short-kebab-description`
  5. Committing on main/master, or pushing to it (changes reach main via PRs).
     The branch is tracked through the command, so `git switch -c x && git commit`
     commits on x. Exceptions: the first commit of an empty repo, and its first
     push (no origin/main yet), so a new project can be published.

Watches Claude only. Git hooks (.pre-commit-config.yaml) cover every commit.
"""

import json
import os
import re
import shlex
import subprocess
import sys

BRANCH_TYPES = ("feat", "fix", "refactor", "docs", "test", "chore", "data")
BRANCH_RE = re.compile(rf"^({'|'.join(BRANCH_TYPES)})/[a-z0-9]+(-[a-z0-9]+)*$")
PROTECTED_BRANCHES = {"main", "master"}

# .env, .env.local, .env.production … but NOT .env.example
ENV_TOKEN = re.compile(r"(?<![\w.-])\.env(?:\.(?!example\b)[\w-]+)?(?![\w.-])")

# Commands that run text as code: their quoted args and heredoc bodies are scanned.
INTERPRETERS = re.compile(
    r"^(python[\d.]*|py|bash|sh|zsh|dash|node|deno|perl|ruby|powershell|pwsh|eval|ssh)$"
)
# A quoted string right after one of these flags is code, whatever the command.
CODE_FLAGS = {"-c", "-command", "--command", "-encodedcommand"}
# Prefixes that run the next word as the command.
WRAPPERS = {"sudo", "env", "time", "nohup", "exec", "command", "xargs", "!", "then", "do", "else"}
UV_VALUE_OPTS = {
    "--with", "--env-file", "--python", "-p", "--directory", "--project", "--group",
    "--extra", "--package", "--with-requirements", "--index", "--from",
}  # fmt: skip
GIT_VALUE_OPTS = {"-c", "-C", "--git-dir", "--work-tree", "--namespace"}
GIT_METADATA = {"check-ignore", "status", "ls-files"}  # never print .env contents
SEPARATORS = ("&&", "||", ";", "|")
HEREDOC_RE = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]+)'|\"([^\"\n]+)\"|(\\?)([\w.-]+))")


def block(reason: str) -> None:
    print(f"Blocked by project-format-toolkit guard: {reason}", file=sys.stderr)
    sys.exit(2)


def is_protected_env_path(path: str) -> bool:
    name = re.split(r"[\\/]", path or "")[-1]  # handles Windows and Unix paths
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def current_branch(cwd: str) -> str:
    try:
        out = subprocess.run(
            ["git", "symbolic-ref", "--short", "HEAD"],  # works before the first commit too
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def git_ok(cwd: str, *args: str) -> bool:
    try:
        r = subprocess.run(["git", *args], cwd=cwd or None, capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


# ---------------------------------------------------------------- command scanner


class Segment:
    """One simple command: the text between unquoted separators.

    `text` keeps quotes but drops comments and heredoc bodies. `quotes` holds
    (start, end, quote_char) spans in `text`. `heredocs` holds (body, delimiter_quoted).
    `sep` is the separator that follows this segment ("" for the last one).
    """

    def __init__(self) -> None:
        self.text = ""
        self.quotes: list = []
        self.heredocs: list = []
        self.sep = ""


def _read_heredocs(cmd: str, i: int, pending: list) -> int:
    """Consume heredoc bodies starting at cmd[i] (just after a newline)."""
    lines = cmd[i:].split("\n")
    used = 0
    for seg, delim, strip_tabs, quoted in pending:
        body = []
        while used < len(lines):
            line = lines[used]
            used += 1
            if (line.lstrip("\t") if strip_tabs else line).rstrip("\r") == delim:
                break
            body.append(line)
        seg.heredocs.append(("\n".join(body), quoted))
    pending.clear()
    return min(len(cmd), i + sum(len(x) + 1 for x in lines[:used]))


def scan(cmd: str) -> list:
    segs = [Segment()]
    pending: list = []
    i, n = 0, len(cmd)
    while i < n:
        seg, c = segs[-1], cmd[i]
        if c in "'\"":
            j = i + 1
            while j < n and cmd[j] != c:
                j += 2 if (c == '"' and cmd[j] == "\\") else 1
            start = len(seg.text)
            seg.text += cmd[i : j + 1]
            seg.quotes.append((start, len(seg.text), c))
            i = j + 1
            continue
        if c == "\\" and i + 1 < n:
            seg.text += " " if cmd[i + 1] == "\n" else cmd[i : i + 2]  # line continuation
            i += 2
            continue
        if c == "#" and (i == 0 or cmd[i - 1] in " \t\n;&|("):
            j = cmd.find("\n", i)
            i = n if j < 0 else j  # comment: dropped
            continue
        if c == "\n":
            i = _read_heredocs(cmd, i + 1, pending) if pending else i + 1
            seg.sep = "\n"
            segs.append(Segment())
            continue
        if cmd.startswith("<<", i) and not cmd.startswith("<<<", i):
            m = HEREDOC_RE.match(cmd, i)
            if m:
                delim = m.group(2) or m.group(3) or m.group(5)
                quoted = bool(m.group(2) or m.group(3) or m.group(4))
                pending.append((seg, delim, bool(m.group(1)), quoted))
                seg.text += m.group(0)
                i = m.end()
                continue
        op = next((s for s in SEPARATORS if cmd.startswith(s, i)), None)
        if op:
            seg.sep = op
            segs.append(Segment())
            i += len(op)
            continue
        seg.text += c
        i += 1
    return segs


def words_of(text: str) -> list:
    lex = shlex.shlex(text.strip().lstrip("({").strip(), posix=True)
    lex.whitespace_split = True
    lex.escape = ""  # keep Windows backslash paths intact
    lex.commenters = ""
    try:
        return list(lex)
    except ValueError:  # unbalanced quotes
        return text.split()


def base(word: str) -> str:
    return re.split(r"[\\/]", word)[-1].lower().removesuffix(".exe")


def command_words(text: str) -> list:
    """The words of a segment, starting at the real command (skips env, sudo, uv run …)."""
    w = words_of(text)
    i = 0
    while i < len(w):
        if re.match(r"^[A-Za-z_]\w*=", w[i]):
            i += 1
        elif w[i] in WRAPPERS:
            i += 1
            while i < len(w) and w[i].startswith("-"):
                i += 1
        elif base(w[i]) == "uv" and i + 1 < len(w) and w[i + 1] == "run":
            i += 2
            while i < len(w) and w[i].startswith("-"):
                i += 2 if (w[i] in UV_VALUE_OPTS and "=" not in w[i]) else 1
        else:
            break
    return w[i:]


def git_subcommand(words: list) -> tuple:
    """('commit', [args]) for `git [-c x] commit args`, or (None, [])."""
    if not words or base(words[0]) != "git":
        return None, []
    i = 1
    while i < len(words) and words[i].startswith("-"):
        i += 2 if words[i] in GIT_VALUE_OPTS else 1
    if i >= len(words):
        return None, []
    return words[i], words[i + 1 :]


# ---------------------------------------------------------------- .env checks


def env_scan_text(seg: Segment) -> str:
    """The parts of a segment that could touch a file: data-only text masked out."""
    words = command_words(seg.text)
    interp = bool(words) and bool(INTERPRETERS.match(base(words[0])))
    out, pos = [], 0
    for s, e, q in seg.quotes:
        out.append(seg.text[pos:s])
        inner = seg.text[s + 1 : e]
        if inner.endswith(q):
            inner = inner[:-1]
        before = seg.text[:s].split()
        keep = (
            interp
            or (bool(before) and before[-1].lower() in CODE_FLAGS)
            or (not re.search(r"\s", inner) and bool(ENV_TOKEN.search(inner)))  # a quoted path
            or (q == '"' and ("$(" in inner or "`" in inner))  # command substitution
        )
        out.append(seg.text[s:e] if keep else " ")
        pos = e
    out.append(seg.text[pos:])
    for body, quoted in seg.heredocs:
        if interp or (not quoted and ("$(" in body or "`" in body)):
            out.append("\n" + body)
    return "".join(out)


def check_env_in_bash(segs: list, cwd: str) -> None:
    for seg in segs:
        sub, _ = git_subcommand(command_words(seg.text))
        if sub in GIT_METADATA and seg.sep != "|" and ">" not in seg.text:
            continue  # read-only git metadata, output not piped anywhere
        allowed = env_scan_text(seg)
        # Allowed path 1: the sync script (prints key names only)
        allowed = re.sub(r"(\./|\.\\)?scripts[/\\]sync_env\.py(\s+--check)?", " ", allowed)
        # Allowed path 2: loading .env into a tool without displaying it
        allowed = re.sub(r"--env-file[ =]\.env\b", " ", allowed)
        # Allowed path 3: create .env from the template, only if it doesn't exist yet
        cp_template = r"\bcp\s+(\./)?\.env\.example\s+(\./)?\.env\b"
        if re.search(cp_template, allowed):
            if os.path.exists(os.path.join(cwd or ".", ".env")):
                block(
                    ".env already exists. Use scripts/sync_env.py to add missing keys "
                    "instead of overwriting the user's values."
                )
            allowed = re.sub(cp_template, " ", allowed)
        if ENV_TOKEN.search(allowed):
            block(
                "Claude never reads or edits .env (universal-rules §5). Use "
                "scripts/sync_env.py to add keys, and ask the user to fill in values."
            )


# ---------------------------------------------------------------- git checks

NO_MAIN = (
    "changes reach main only through a PR (universal-rules §2). Create a branch first: "
    "`git switch -c feat/<short-description>`, commit there, push it, then `gh pr create`."
)


def _opt_value(args: list, opts: set):
    """Value of the first option in `opts` (`-c name` or `--create=name`), else None."""
    for k, a in enumerate(args):
        if a in opts:
            return args[k + 1] if k + 1 < len(args) else None
        if "=" in a and a.split("=", 1)[0] in opts:
            return a.split("=", 1)[1]
    return None


def created_branch(sub: str, args: list):
    if sub == "switch":
        return _opt_value(args, {"-c", "-C", "--create", "--force-create", "--orphan"})
    if sub in ("checkout", "co"):
        return _opt_value(args, {"-b", "-B", "--orphan"})
    if sub == "branch" and args and not args[0].startswith("-"):
        return args[0]
    return None


def switched_branch(sub: str, args: list, cwd: str, known: set, prev: str):
    """Branch HEAD is on after this switch/checkout, "" if detached, None if unchanged."""
    if sub not in ("switch", "checkout", "co"):
        return None
    new = created_branch(sub, args)
    if new:
        return new
    if "--detach" in args or (sub == "switch" and "-d" in args):
        return ""
    if sub != "switch" and "--" in args:
        return None  # `git checkout [rev] -- path`: restores files
    positional = [a for a in args if not a.startswith("-") or a == "-"]
    if not positional:
        return None
    target = positional[0]
    if target == "-":
        return prev
    if sub == "switch" or target in known:
        return target
    if git_ok(cwd, "show-ref", "--verify", "--quiet", f"refs/heads/{target}"):
        return target
    if git_ok(cwd, "rev-parse", "--verify", "--quiet", target + "^{commit}"):
        return ""  # a commit or remote branch: detached HEAD
    return None  # a file path


def git_steps(segs: list, cwd: str) -> list:
    """[(subcommand, args, branch in effect when it runs)] for each git command, in order."""
    branch = current_branch(cwd)
    prev, known, steps = "", set(), []
    for seg in segs:
        sub, args = git_subcommand(command_words(seg.text))
        if sub is None:
            continue
        steps.append((sub, args, branch))
        created = created_branch(sub, args)
        if created:
            known.add(created)
        nb = switched_branch(sub, args, cwd, known, prev)
        if nb is not None:
            prev, branch = branch, nb
    return steps


def push_targets(args: list, branch: str) -> tuple:
    positional = [a for a in args if not a.startswith("-")]
    remote = positional[0] if positional else "origin"
    refspecs = positional[1:]
    if not refspecs:
        return remote, {branch}  # no refspec: pushes the current branch
    targets = set()
    for r in refspecs:
        dst = r.lstrip("+").split(":")[-1].removeprefix("refs/heads/")
        targets.add(branch if dst == "HEAD" else dst)
    return remote, targets


def check_force_push(steps: list) -> None:
    for sub, args, branch in steps:
        if sub != "push":
            continue
        plain_force = any(a in ("--force", "-f") for a in args)
        lease = any(a.startswith("--force-with-lease") for a in args)
        plus_refspec = any(a.startswith("+") for a in args)
        if plain_force or plus_refspec:
            block(
                "plain force-push is not allowed. On your own feature branch use "
                "--force-with-lease. Never force-push main (universal-rules §2)."
            )
        if lease and push_targets(args, branch)[1] & PROTECTED_BRANCHES:
            block("never force-push main (universal-rules §2).")


def check_main_commit(steps: list, cwd: str) -> None:
    for sub, _, branch in steps:
        if sub != "commit" or branch not in PROTECTED_BRANCHES:
            continue
        if not git_ok(cwd, "rev-parse", "--verify", "--quiet", "HEAD"):
            continue  # first commit of an empty repo: nothing to PR against yet
        block(f"never commit on main: {NO_MAIN}")


def check_main_push(steps: list, cwd: str) -> None:
    for sub, args, branch in steps:
        if sub != "push" or "--delete" in args or "-d" in args:
            continue
        remote, targets = push_targets(args, branch)
        hit = targets & PROTECTED_BRANCHES
        if not hit:
            continue
        b = sorted(hit)[0]
        if not git_ok(cwd, "rev-parse", "--verify", "--quiet", f"refs/remotes/{remote}/{b}"):
            continue  # first publication of a new repo: the remote has no main yet
        block(f"never push to main: {NO_MAIN}")


def check_branch_name(steps: list) -> None:
    for sub, args, _ in steps:
        name = created_branch(sub, args)
        if not name or name in PROTECTED_BRANCHES:
            continue
        if not BRANCH_RE.match(name):
            block(
                f"branch name {name!r} must be `type/short-kebab-description` "
                f"(types: {', '.join(BRANCH_TYPES)}), e.g. feat/churn-by-plan."
            )


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)  # never break Claude on malformed input
    tool = data.get("tool_name", "")
    tin = data.get("tool_input", {}) or {}
    cwd = data.get("cwd", "") or os.getcwd()

    if tool in ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit"):
        path = tin.get("file_path") or tin.get("notebook_path") or ""
        if is_protected_env_path(path):
            block("Claude never reads or edits .env (universal-rules §5).")
    elif tool == "Grep":
        if is_protected_env_path(tin.get("path", "")) or ENV_TOKEN.search(
            tin.get("glob", "") or ""
        ):
            block("Claude never searches inside .env (universal-rules §5).")
    elif tool in ("Bash", "PowerShell"):
        segs = scan(tin.get("command", "") or "")
        check_env_in_bash(segs, cwd)
        steps = git_steps(segs, cwd)
        check_force_push(steps)
        check_main_commit(steps, cwd)
        check_main_push(steps, cwd)
        check_branch_name(steps)
    sys.exit(0)


if __name__ == "__main__":
    main()
