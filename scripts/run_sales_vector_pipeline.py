import os
import subprocess
import sys
import time


def run_stage(name: str, script_path: str) -> None:
    print(f"[{name}] Starting: {script_path}")
    start = time.time()
    result = subprocess.run([sys.executable, script_path], check=False)
    elapsed = time.time() - start
    if result.returncode != 0:
        raise RuntimeError(f"[{name}] Failed with exit code {result.returncode} after {elapsed:.1f}s")
    print(f"[{name}] Completed in {elapsed:.1f}s")


def main() -> None:
    export_enabled = os.getenv("PIPELINE_RUN_EXPORT", "1") == "1"
    embed_enabled = os.getenv("PIPELINE_RUN_EMBED", "1") == "1"

    if not export_enabled and not embed_enabled:
        print("Nothing to run. Set PIPELINE_RUN_EXPORT=1 and/or PIPELINE_RUN_EMBED=1")
        return

    print("Sales vector pipeline started")
    print(f"Configuration: PIPELINE_RUN_EXPORT={int(export_enabled)}, PIPELINE_RUN_EMBED={int(embed_enabled)}")

    pipeline_start = time.time()
    if export_enabled:
        run_stage("EXPORT", "scripts/export_sales_for_embeddings.py")

    if embed_enabled:
        run_stage("EMBED", "scripts/embed_sales_to_pgvector.py")

    total = time.time() - pipeline_start
    print(f"Sales vector pipeline finished successfully in {total:.1f}s")


if __name__ == "__main__":
    main()
