import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


class ValidationError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate key: {key}")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValidationError(f"Non-finite JSON constant: {value}")


def decode(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)


def load(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix not in (".yaml", ".yml"):
        return decode(text)
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader: Any, node: Any) -> dict:
        return _pairs([(loader.construct_object(key), loader.construct_object(value)) for key, value in node.value])

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    result = yaml.load(text, Loader=UniqueLoader)
    canonical(result)
    return result


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def json_lines(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8")
    require(bool(content) and content.endswith("\n"), f"Incomplete JSONL: {path}")
    result = [decode(line) for line in content.splitlines()]
    require(all(isinstance(row, dict) for row in result), f"Invalid JSONL: {path}")
    return result


def fields(value: Any, required: set[str], optional: set[str] = frozenset()) -> None:
    require(isinstance(value, dict), "Expected object")
    require(not (required - value.keys()), f"Missing fields: {required - value.keys()}")
    require(not (value.keys() - required - optional), f"Unknown fields: {value.keys() - required - optional}")


def positive(value: Any, name: str, maximum: int = 2**32 - 1) -> None:
    require(type(value) is int and 0 < value <= maximum, f"Invalid {name}: {value}")


def finite(value: Any, name: str) -> None:
    require(type(value) in (int, float) and math.isfinite(value), f"Invalid {name}")


def contained(root: Path, relative: str) -> Path:
    require(isinstance(relative, str) and bool(relative), "Invalid relative path")
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f"Path escapes asset: {relative}")
    return path


def verify_file(path: Path, expected: str) -> None:
    require(isinstance(expected, str) and len(expected) == 64, "Invalid SHA256")
    require(path.is_file(), f"Missing file: {path}")
    require(file_digest(path) == expected, f"SHA256 mismatch: {path}")
