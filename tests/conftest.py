import os

# Headless matplotlib for modules that import pyplot (visualization, studies).
os.environ.setdefault("MPLBACKEND", "Agg")
