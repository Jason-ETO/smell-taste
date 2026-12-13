"""Embed data/out/model.json into web/template.html and write web/index.html.

Run:  python3 -I pipeline/build_page.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = open(os.path.join(ROOT, "data", "out", "model.json")).read()
json.loads(model)  # fail early on a broken file
page = open(os.path.join(ROOT, "web", "template.html")).read()
page = page.replace("__MODEL__", model.replace("</", "<\\/"))
open(os.path.join(ROOT, "web", "index.html"), "w").write(page)
print("wrote web/index.html")
