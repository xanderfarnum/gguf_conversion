# launch_module.py
import sys
import runpy
from pathlib import Path

def path_to_module(path: str, workspace_root: str) -> str:
    rel = Path(path).relative_to(workspace_root)
    if rel.suffix == ".py":
        rel = rel.with_suffix("")
    return ".".join(rel.parts)

if __name__ == "__main__":
    workspace_root = sys.argv[1]
    file_path = sys.argv[2]
    module_args = sys.argv[3:]

    # Ensure workspace root is importable
    sys.path.insert(0, workspace_root)

    # Convert file path to dotted module
    module_name = path_to_module(file_path, workspace_root)

    # Populate arguments for the target module
    sys.argv = [file_path] + module_args

    # CRUCIAL: run it as a package module
    runpy.run_module(module_name, run_name="__main__")