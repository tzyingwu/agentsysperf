#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
GAIA Validation Dataset Downloader for AgentSysPerf
===================================================

Downloads GAIA validation metadata and attachments from Hugging Face.

The downloader converts validation metadata to JSONL and copies attachments
into a local dataset directory for the GAIA adapter.

Dataset: https://huggingface.co/datasets/gaia-benchmark/GAIA
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def download(output_dir: Path) -> Path:
    output_dir = Path(output_dir).expanduser()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"GAIA output directory is not empty: {output_dir}")

    try:
        import pandas as pd
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "GAIA download requires pandas and huggingface_hub; install with "
            "`pip install pandas huggingface_hub`."
        ) from error

    try:
        snapshot = Path(snapshot_download(
            repo_id="gaia-benchmark/GAIA",
            repo_type="dataset",
            allow_patterns=["2023/validation/**"],
        ))
    except Exception as error:
        raise RuntimeError(
            "Could not download GAIA validation data. Request access and accept "
            "the terms at https://huggingface.co/datasets/gaia-benchmark/GAIA, "
            "then authenticate with HF_TOKEN or `hf auth login`."
        ) from error
    source_dir = snapshot / "2023" / "validation"
    tasks = pd.read_parquet(source_dir / "metadata.parquet").to_dict(orient="records")
    files_dir = output_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as destination:
        for task in tasks:
            name = task.get("file_name")
            if isinstance(name, str) and name:
                relative_path = Path(name)
                target = (files_dir / relative_path).resolve()
                if relative_path.is_absolute() or ".." in relative_path.parts or not target.is_relative_to(files_dir.resolve()):
                    raise ValueError(f"Invalid GAIA attachment path: {name}")
                source = source_dir / relative_path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            else:
                task["file_name"] = ""
            destination.write(json.dumps(task, default=str) + "\n")
    return metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.home() / ".agentsysperf/datasets/gaia/validation")
    args = parser.parse_args()
    print(f"GAIA validation metadata: {download(args.output_dir)}")


if __name__ == "__main__":
    main()
