# Adapted from tiny-voca (Apache-2.0). Durable JSONL journals & shared I/O/CLI helpers.
import hashlib, json, math, os
from pathlib import Path

def file_hash(path):
    d = hashlib.sha256()
    with Path(path).open("rb") as s:
        for chunk in iter(lambda: s.read(1 << 20), b""): d.update(chunk)
    return d.hexdigest()

def json_safe(value):
    if value is None or isinstance(value, (str, bool, int)): return value
    if isinstance(value, float): return value if math.isfinite(value) else str(value)
    if isinstance(value, (bytes, bytearray, memoryview)): return {"binary_bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, dict): return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    raise TypeError(f"unsupported provenance type: {type(value).__name__}")

def recover(path):
    path = Path(path)
    if not path.exists(): return []
    records = []
    with path.open("r+b") as s:
        while (pos := s.tell()) >= 0 and (line := s.readline()):
            if not line.endswith(b"\n"):
                s.seek(pos); s.truncate(); s.flush(); os.fsync(s.fileno()); break
            records.append(json.loads(line))
    return records

def append(stream, value, sync=True):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"); stream.flush()
    if sync: os.fsync(stream.fileno())

def atomic_json(path, value):
    path, tmp = Path(path), Path(path).with_suffix(Path(path).suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as s: append(s, value)
    os.replace(tmp, path)

def atomic_jsonl(path, rows):
    path, tmp = Path(path), Path(path).with_suffix(Path(path).suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)

def read_jsonl(path): return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]

def iter_records(source: Path):
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as s:
            for line in s:
                if line.strip():
                    try: yield json.loads(line)
                    except json.JSONDecodeError as e: yield {"_input_error": str(e)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32): yield from batch.to_pylist()
    else: raise ValueError("input must be .jsonl or .parquet")

def add_args(parser, specs):
    for flag, kw in specs: parser.add_argument(flag, **kw)
    return parser
