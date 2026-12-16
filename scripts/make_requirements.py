"""Writes requirements.txt with the EXACT versions installed in the current environment (the ones the project was run with)."""
from importlib import metadata

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "torch", "joblib",
            "fastapi", "uvicorn", "pydantic", "httpx", "chromadb", "rank-bm25", "sentence-transformers", "transformers",
            "langchain-text-splitters"]
lines = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
for name in PACKAGES:
    try:
        version = metadata.version(name).split("+")[0]          # '2.15.0+cpu' -> '2.15.0' (the extra index supplies the CPU build)
    except metadata.PackageNotFoundError:
        print(f"skipped {name}: not installed")
        continue
    lines.append(f"{name}=={version}")
open("requirements.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"Wrote requirements.txt with {len(lines) - 1} pinned packages")
