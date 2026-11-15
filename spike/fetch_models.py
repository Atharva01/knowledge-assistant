import time

from docling_rs import download_models

t = time.perf_counter()
download_models()
print(f"models downloaded in {time.perf_counter() - t:.0f}s")
