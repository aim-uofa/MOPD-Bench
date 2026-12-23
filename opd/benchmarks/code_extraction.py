"""Faster search for exactly the interval selected by EvalPlus 0.3.1.

The upstream search maximizes nonblank lines in a syntactically valid interval
of at least two lines, breaking ties by earliest start, then earliest end.
We keep that rule, but try the longest intervals first and prune intervals
that cannot improve the incumbent. Tokenization provides conservative bounds:
a backtick outside a string/comment cannot occur in any valid Python prefix.
"""

from bisect import bisect_left
from io import StringIO
import ast
import token
import tokenize
from types import FunctionType


COMPOUND_STARTERS = frozenset({"def", "async", "class", "if", "for", "while", "with", "try", "match"})


def _has_unescaped_newline(line):
    return (len(line) - len(line.rstrip("\\"))) % 2 == 0


def _cannot_start_interval(first_line):
    """True only when `first_line` alone is provably invalid as line 1 of any Python program."""
    if not first_line.strip() or first_line.lstrip().startswith("#"):
        return False
    if not _has_unescaped_newline(first_line):
        return False
    depth = 0
    first_tok = None
    try:
        for item in tokenize.generate_tokens(StringIO(first_line + "\n").readline):
            if item.type in {tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, token.ENDMARKER}:
                continue
            if first_tok is None:
                if item.type == token.INDENT:
                    return True
                first_tok = item
                if item.string == "@" or item.string in COMPOUND_STARTERS:
                    return False
            if item.type == token.ERRORTOKEN:
                return True
            if item.type == token.OP:
                if item.string in "([{":
                    depth += 1
                elif item.string in ")]}":
                    depth -= 1
                    if depth < 0:
                        return True
    except tokenize.TokenError:
        return False
    except IndentationError:
        return True
    if depth != 0 or first_tok is None:
        return False
    try:
        ast.parse(first_line)
        return False
    except SyntaxError:
        return True


def _end_bound(lines, start):
    """Exclusive end bound; never discard a potentially valid interval."""
    first = True
    open_brackets = []
    try:
        for item in tokenize.generate_tokens(StringIO("\n".join(lines[start:])).readline):
            if item.type not in {tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT}:
                if first and item.type == token.INDENT:
                    # Earlier comment-only prefixes are still valid Python.
                    return start + item.start[0] - 1
                first = False
            if item.type == token.OP:
                if item.string in "([{":
                    open_brackets.append(item.start[0])
                elif item.string in ")]}" and open_brackets:
                    open_brackets.pop()
            if item.type == token.ERRORTOKEN:
                if item.string in {"`", "$", "?", "\x00"}:
                    return start + item.start[0] - 1
                if item.string in {"'", '"'}:
                    bad = start + item.start[0] - 1
                    if bad < len(lines) and _has_unescaped_newline(lines[bad]):
                        return bad
    except tokenize.TokenError as err:
        # Python 3.12+ raises TokenError immediately on unclosed single-line quotes
        # (e.g. English contractions like "I'll") before reaching later ``` fences,
        # as well as at EOF for unclosed multi-line strings/brackets.
        msg = err.args[0] if err.args else ""
        loc = err.args[1] if len(err.args) > 1 and isinstance(err.args[1], tuple) else None
        if loc:
            if "unterminated string literal" in msg and "triple-quoted" not in msg:
                bad = start + loc[0] - 1
                if bad < len(lines) and _has_unescaped_newline(lines[bad]):
                    return bad
            elif "multi-line string" in msg or "triple-quoted" in msg:
                return start + loc[0] - 1
        if "multi-line statement" in msg and open_brackets:
            return start + open_brackets[0] - 1
    except IndentationError as err:
        if err.lineno and "unindent does not match" in (getattr(err, "msg", "") or ""):
            return start + err.lineno - 1
    except SyntaxError:
        pass
    return len(lines)


def code_extract(text):
    from evalplus.syncheck import syntax_check

    lines = text.split("\n")
    prefix = [0]
    for line in lines:
        prefix.append(prefix[-1] + bool(line.strip()))
    best, pair = 0, (0, 1)
    for start in range(len(lines) - 1):
        if prefix[-1] - prefix[start] <= best:
            break
        if _cannot_start_interval(lines[start]):
            continue
        bound = _end_bound(lines, start)
        end = bound
        while end > start + 1:
            score = prefix[end] - prefix[start]
            if score <= best:
                break
            snippet = "\n".join(lines[start:end])
            if not syntax_check(snippet):
                try:
                    ast.parse(snippet)
                except SyntaxError as err:
                    if err.lineno and 1 <= err.lineno < (end - start):
                        end = start + err.lineno
                        continue
                except (MemoryError, ValueError, RecursionError):
                    pass
                end -= 1
                continue
            # Descending search finds the maximum score for this start. Match
            # upstream's earliest-end tie break, including trailing blank lines
            # and explicit backslash continuations that require a final newline.
            earliest = bisect_left(prefix, prefix[end], start + 2, end + 1)
            for candidate in range(earliest, end):
                if syntax_check("\n".join(lines[start:candidate])):
                    end = candidate
                    break
            best, pair = score, (start, end)
            break
    return "\n".join(lines[pair[0]:pair[1]])


def sanitize(text, entrypoint=None):
    """Reuse the pinned upstream tree-sitter filtering without global patching."""
    from evalplus.sanitize import extract_target_code_or_empty

    extracted = code_extract(text)
    # Give the upstream function an isolated globals dictionary. Its dependency
    # and definition filtering stay unchanged; the expensive search runs once.
    namespace = dict(extract_target_code_or_empty.__globals__, code_extract=lambda _: extracted)
    filtered = FunctionType(extract_target_code_or_empty.__code__, namespace,
                            argdefs=extract_target_code_or_empty.__defaults__,
                            closure=extract_target_code_or_empty.__closure__)
    return filtered(text, entrypoint).strip() or extracted
