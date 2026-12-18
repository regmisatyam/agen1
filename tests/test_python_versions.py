"""The code has to run on every Python that pyproject.toml promises, and 3.11 is the oldest.

Python 3.12 lifted limits on f-strings, so a line that 3.12 accepts can stop 3.11 from importing the
package at all. That reached master once. Here the newer Pythons look for such lines too, so the
mistake shows up on the computer it was written on."""
import io
import sys
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def newer_fstrings(source):
    """(line, reason) of each f-string that needs Python 3.12. Needs 3.12 itself, which splits f-strings into tokens."""
    open_quotes, found = [], set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        line, text = token.start[0], token.string
        if token.type == tokenize.FSTRING_END:
            open_quotes.pop()
            continue
        # The text of the outermost f-string itself is free; only what stands inside its braces is limited.
        inside = open_quotes[:-1] if token.type == tokenize.FSTRING_MIDDLE else open_quotes
        if inside:
            if "\\" in text:
                found.add((line, "a backslash inside the braces"))
            if token.type == tokenize.COMMENT:
                found.add((line, "a comment inside the braces"))
            elif any(quote in text for quote in inside):
                found.add((line, "the f-string's own quote inside the braces"))
            if token.type in (tokenize.NL, tokenize.NEWLINE) and any(len(quote) == 1 for quote in inside):
                found.add((line, "a line break inside the braces"))
        if token.type == tokenize.FSTRING_START:
            open_quotes.append(text.lstrip("rRfF"))
    return sorted(found)


class PythonVersionTests(unittest.TestCase):
    def test_every_file_compiles_and_no_f_string_needs_a_newer_python(self):
        files = sorted([*(ROOT / "agen1").rglob("*.py"), *(ROOT / "tests").glob("*.py")])
        self.assertGreater(len(files), 40)
        for path in files:
            with self.subTest(path=str(path.relative_to(ROOT))):
                source = path.read_text(encoding="utf-8")
                compile(source, str(path), "exec")
                if sys.version_info >= (3, 12):
                    self.assertEqual(newer_fstrings(source), [], "Python 3.11 cannot read these lines")

    ACCEPTED = ('f"{a}"', 'f"{a[\'b\']}\\n"', 'f"{f\'{a}\'}"', 'f"""{a["b"]}"""', 'f"{a:>{b}}"', 'f"{{}}\\t{a!r}"', "f'{a}' + '\\n'", 'f"""{a +\n b}"""', 'rf"\\d{a}"')
    REJECTED = ('f"{a["b"]}"', "f\"{re.sub(r':\\s+', '', a)}\"", 'f"{\'\\n\'.join(a)}"', 'f"{f"{a}"}"', 'f"{f\'{a}\\n\'}"', 'f"{a +\n b}"', 'f"""{a  # note\n}"""')

    def test_the_check_agrees_with_python_3_11(self):
        for accepted, sources in ((True, self.ACCEPTED), (False, self.REJECTED)):
            for source in sources:
                with self.subTest(source=source):
                    if sys.version_info >= (3, 12):
                        self.assertEqual(not newer_fstrings(source + "\n"), accepted)
                    elif accepted:
                        compile(source, "example", "exec")
                    else:
                        self.assertRaises(SyntaxError, compile, source, "example", "exec")


if __name__ == "__main__":
    unittest.main()
