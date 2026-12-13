"""Embed the model and the page text into web/template.html and write web/index.html.

- data/out/model.json replaces __MODEL__ (one copy, shared by both languages).
- web/i18n.json replaces __I18N__. It holds every piece of page text as
  {"en": {key: text}, "zh": {key: text}}; see the comment at the top of the
  main script in web/template.html for how keys are used.

Run:  python3 -I pipeline/build_page.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_json(*parts):
    """Return the file's text after checking that it parses."""
    text = open(os.path.join(ROOT, *parts), encoding="utf-8").read()
    return text, json.loads(text)  # fail early on a broken file


model, _ = read_json("data", "out", "model.json")
i18n, strings = read_json("web", "i18n.json")

# Warn (do not fail) about keys that only one language has. The page falls
# back to English, then to the key, so a missing translation is not fatal.
for a, b in (("en", "zh"), ("zh", "en")):
    missing = sorted(set(strings[a]) - set(strings[b]))
    if missing:
        print("warning: %d keys in %s are missing from %s: %s" % (len(missing), a, b, ", ".join(missing[:10])))

page = open(os.path.join(ROOT, "web", "template.html"), encoding="utf-8").read()
# "</" is escaped so that no text can close the <script> tag that holds it.
for placeholder, text in (("__MODEL__", model), ("__I18N__", i18n)):
    assert page.count(placeholder) == 1, placeholder
    page = page.replace(placeholder, text.replace("</", "<\\/"))
open(os.path.join(ROOT, "web", "index.html"), "w", encoding="utf-8").write(page)
print("wrote web/index.html")
