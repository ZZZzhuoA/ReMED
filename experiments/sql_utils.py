"""SQLite tokenization, SQL template split, and result equivalence."""
from collections import Counter
import hashlib
import re


TOKEN = re.compile(
    r"""--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|"""
    r"""\x60[^\x60]*\x60|\[[^\]]*\]|[A-Za-z_]\w*|\d+(?:\.\d+)?|\S"""
)


def equivalent(left, right, sql):
    # The outer ORDER BY, if any, makes row order part of the answer.
    depth = 0
    previous = ""
    ordered = False
    for match in TOKEN.finditer(sql):
        token = match.group().upper()
        if token.startswith(("--", "/*")):
            continue
        if depth == 0 and previous == "ORDER" and token == "BY":
            ordered = True
        depth += (token == "(") - (token == ")")
        previous = token

    def normalize(rows):
        return [tuple(round(value, 9) if isinstance(value, float) else value for value in row)
                for row in rows]

    left, right = normalize(left), normalize(right)
    return left == right if ordered else Counter(left) == Counter(right)


def split_group(sql):
    # Keep exact and literal-only SQL variants together across cases.
    tokens = []
    for match in TOKEN.finditer(sql):
        token = match.group()
        if token.startswith(("--", "/*")) or token == ";":
            continue
        tokens.append("?" if token.startswith("'") or token[0].isdigit()
                      else token.strip('"`[]').casefold())
    return hashlib.sha256(" ".join(tokens).encode()).hexdigest()
