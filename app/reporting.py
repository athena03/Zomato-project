"""Small helper that lets several scripts write sections of one Markdown report."""
import os
import re


def write_section(path, section_id, markdown, title=None):
    """Insert or replace the block between BEGIN/END markers for `section_id` in `path`.

    Running a script twice replaces its own section instead of duplicating it, and other
    scripts' sections are left untouched.
    """
    begin, end = f"<!-- BEGIN {section_id} -->", f"<!-- END {section_id} -->"
    block = f"{begin}\n{markdown.strip()}\n{end}"
    text = ""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text)
    else:
        if not text and title:
            text = f"# {title}\n"
        text = text.rstrip() + "\n\n" + block + "\n"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
