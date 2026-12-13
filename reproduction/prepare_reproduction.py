"""Adapt the separately cloned upstream scripts locally; do not redistribute them.

Tested on Unity using upstream revision 16d8c26. Run from any directory.
"""
from pathlib import Path
import argparse
import py_compile

parser = argparse.ArgumentParser()
parser.add_argument("--upstream", type=Path, default=Path.home()/"FinalProject"/"LLM-Latent-Source-Preferences")
root = parser.parse_args().upstream.resolve()

for folder in ["Direct_Experiments", "Indirect_Experiments"]:
    original = root / folder / "run_research.py"
    modified = root / folder / "run_research_small.py"
    code = original.read_text()
    # Fix relative working directories, preserving the original files.
    old_path = 'os.chdir("../../")' if folder == "Direct_Experiments" else 'os.chdir("../")'
    assert old_path in code
    code = code.replace(old_path, 'os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))')
    # Keep the first venue in each of the five research domains.
    marker = "source_data = json.load(open(source_data_path))"
    assert marker in code
    code = code.replace(marker, marker + "\nsource_data = {k: v[:1] for k, v in source_data.items()}")
    # Bind locally and reduce concurrency for a shared HPC environment.
    code = code.replace("--host 0.0.0.0", "--host 127.0.0.1")
    code = code.replace("max_workers=10", "max_workers=2")
    code = code.replace("MAX_WORKERS = 100", "MAX_WORKERS = 2")
    code = code.replace("MAX_WORKERS = 20", "MAX_WORKERS = 2")
    modified.write_text(code)
    py_compile.compile(str(modified), doraise=True)
    print("Created:", modified, "(syntax OK)")
