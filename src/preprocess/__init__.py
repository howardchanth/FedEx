from __future__ import annotations
import os
from typing import Any

try:
    from cyy_naive_lib.fs.path import list_files, list_files_by_suffixes
except ImportError:
    def list_files(path): return []
    def list_files_by_suffixes(path, suffixes): return []
try:
    from cyy_preprocessing_pipeline.dataset import IOBParser, IOBRecord, JSONParser, JSONRecord
except ImportError:
    class IOBParser: pass
    class IOBRecord: pass
    class JSONParser: pass
    class JSONRecord: pass


def parse_file(file: str) -> Any:
    # Handle mock parsers if cyy_preprocessing_pipeline is missing
    if IOBParser.__name__ != 'IOBParser' or JSONParser.__name__ != 'JSONParser':
        try:
            from cyy_preprocessing_pipeline.dataset import IOBParser as RealIOB, JSONParser as RealJSON
            parsers = {".bio": RealIOB(), ".iob": RealIOB(), ".json": RealJSON()}
        except ImportError:
            raise ImportError("Cannot parse data files: 'cyy_preprocessing_pipeline' is missing or broken.")
    else:
        parsers = {".bio": IOBParser(), ".iob": IOBParser(), ".json": JSONParser()}
    
    for suffix, parser in parsers.items():
        if file.endswith(suffix):
            with open(file, encoding="utf8") as f:
                return parser.parse(f.readlines())
    raise NotImplementedError()


def parse_dir(data_dir: str, suffix: str | None = None) -> dict:
    assert os.path.isdir(data_dir)
    res = {}
    suffixes = []
    if suffix is not None:
        suffixes.append(suffix)
        if suffix == "bio":
            suffixes.append("iob")
        if suffix == "iob":
            suffixes.append("bio")
    files = (
        list_files(data_dir)
        if not suffixes
        else list_files_by_suffixes(data_dir, suffixes=suffixes)
    )
    for file in files:
        res[file] = parse_file(file)
    return res


__all__ = ["IOBRecord", "parse_dir"]
