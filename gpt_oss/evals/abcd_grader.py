import re
import sys


_PATTERNS = [
    # 0)"**Answer:** A" or "*Answers* – B", i.e. markdown‐wrapped "Answer(s)" with an unwrapped letter.
    re.compile(
        r'''(?ix)                   # case‐insensitive, ignore‐space
        (?:\*{1,2}|_{1,2})          # leading *…*  or _…_
        Answer[s]?                  #   Answer or Answers
        \s*[:\-–]?                  #   optional separator
        (?:\*{1,2}|_{1,2})          # closing wrapper
        \s*                         # optional space
        ([ABCD])\b                  # the actual letter
        ''',
        re.X
    ),

    # 0.1)
    re.compile(r'''(?ix)           # ignore case, allow verbose mode
        ^\s*                      # optional leading whitespace
        (?:\*{1,2}|_{1,2})?       # optional markdown wrapper
        Answer                    # require a colon inside or outside the wrapper
        (?: : (?:\*{1,2}|_{1,2})? | (?:\*{1,2}|_{1,2})? \s* : )
        \s*
        (?:\*{1,2}|_{1,2})?       # optional markdown wrapper before letter
        ([ABCD])(?![a-z0-9])      # a complete letter, never the start of a word
        (?:\*{1,2}|_{1,2})?       # optional markdown wrapper after letter
    ''', re.MULTILINE),

    # 1) Answer: (C)   or   Answers: (B)
    re.compile(r'(?ix)\bAnswer[s]?\b\s*[:\-–]?\s*\(\s*([ABCD])\s*\)'),

    # 2) Answer: C    or   Answers – D
    re.compile(r'(?ix)\bAnswer[s]?\b\s*[:\-–]\s*([ABCD])\b'),

    # 3) Standalone declarations can omit the colon, e.g. "Answer B" or "Option C".
    # Requiring the whole line prevents explanatory prose such as
    # "Option B is incorrect" from overriding an earlier explicit answer.
    re.compile(
        r'''(?imx)^\s*
        (?:\*{1,2}|_{1,2})?
        (?:Answers?|Option|Choice)
        (?:\*{1,2}|_{1,2})?
        \s*[:\-–]?\s*
        (?:\*{1,2}|_{1,2})?
        ([ABCD])
        (?:\*{1,2}|_{1,2})?
        \s*[\.)]?\s*$
        '''
    ),

    # Preserve inline forms such as "I choose Option B." as fallbacks.
    # They can also describe rejected choices, so never use them to revise
    # an explicit declaration.
    re.compile(r'(?ix)\bAnswers?\b\s+([ABCD])\b'),
    re.compile(r'(?imx)\b(?:Option|Choice)\b\s*[:\-–]?\s*([ABCD])\b\s*[.)]?\s*$'),

    # 7) LaTeX \boxed{...A...}, catches both \boxed{A} and
    #    \boxed{\text{A } 2.08\times10^{-6}\,\mathrm{m}} etc.
    re.compile(r'(?x)\\boxed\{[^}]*?([ABCD])[^}]*\}', re.MULTILINE),

    # 7.5) LaTeX \boxed{\textbf{...C...}}
    re.compile(r'(?x)\\boxed\{[^}]*?\\textbf\{[^}]*?([ABCD])[^}]*\}[^}]*\}', re.MULTILINE),

    # 7.51) LaTeX \boxed{\text{...C...}}
    re.compile(r'(?x)\\boxed\{[^}]*?\\text\{[^}]*?([ABCD])[^}]*\}[^}]*\}', re.MULTILINE),

    # 4) bare singletons:  (A)  [B]
    re.compile(r'(?x)(?<![A-Za-z0-9])[\(\[]\s*([ABCD])\s*[\)\]](?![A-Za-z0-9])'),

    # 5) Markdown‐wrapped: *A*  **B**  _C_  __D__
    re.compile(r'(?x)(?<![A-Za-z0-9])(?:\*{1,2}|_{1,2})([ABCD])(?:\*{1,2}|_{1,2})(?![A-Za-z0-9])'),

    # 6) LaTeX \textbf{...C...}
    re.compile(r'(?x)\\textbf\{[^}]*?([ABCD])[^}]*\}'),

    # 8) markdown‐wrapped answer plus “)” plus description, e.g. **D) …**
    re.compile(r'''(?x)                        # ignore whitespace in pattern
        (?<![A-Za-z0-9])            # not preceded by word‐char
        (?:\*{1,2}|_{1,2})          # opening ** or __ or * or _
        \s*([ABCD])\)               # capture letter plus “)”
        [^*_\n]+?                   # some text inside wrapper
        (?:\*{1,2}|_{1,2})          # closing wrapper
        (?![A-Za-z0-9])             # not followed by word‐char
    '''),

    # 9) final fallback: a line that's exactly "A", "B.", "C)", "**D**", etc.
    re.compile(r'''(?x)^\s*
        (?:\*{1,2}|_{1,2})?     # optional markdown wrapper
        ([ABCD])                # capture group for letter
        (?:\*{1,2}|_{1,2})?     # optional closing markdown
        \s*[\.\)\-–:]?          # optional separator after the letter
        \s*.*$                  # allow any following text
    ''', re.MULTILINE),
]

# Patterns 0 through 4 explicitly declare an answer using words such as
# "Answer", "Option", or "Choice". Treat them as one declaration class so a
# later declaration wins even when the model changes formatting while
# self-correcting. The remaining patterns are permissive fallbacks and keep
# their historical first-match behavior so later prose cannot override an
# earlier fallback answer.
_NUM_DECLARATION_PATTERNS = 5


def extract_abcd(text: str) -> str | None:
    """
    Scan text (with Markdown/LaTeX wrappers intact) and return
    'A', 'B', 'C', or 'D' if a correct-answer declaration is found.
    Otherwise return None.
    """
    declaration_matches = []
    for prio, pat in enumerate(_PATTERNS[:_NUM_DECLARATION_PATTERNS]):
        for match in pat.finditer(text):
            letter = match.group(1).upper()
            if letter in 'ABCD':
                declaration_matches.append((prio, match, letter))

    if declaration_matches:
        _, _, letter = max(
            declaration_matches,
            key=lambda triple: (triple[1].start(), -triple[0]),
        )
        return letter

    for pat in _PATTERNS[_NUM_DECLARATION_PATTERNS:]:
        match = pat.search(text)
        if match:
            letter = match.group(1).upper()
            if letter in 'ABCD':
                return letter

    return text.removeprefix('**')[:1]


def main():
    if len(sys.argv) > 1:
        # Process files
        for fn in sys.argv[1:]:
            with open(fn, encoding='utf8') as fp:
                text = fp.read()
            ans = extract_abcd(text)
            print(f"{fn} ➜ {ans!r}")
    else:
        # Read from stdin
        for line in sys.stdin:
            ans = extract_abcd(line)
            print(f"{line} ➜ {ans!r}")


if __name__ == "__main__":
    main()
