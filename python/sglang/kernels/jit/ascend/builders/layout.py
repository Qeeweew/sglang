"""Resolve component sources without changing DeepJIT's component-relative paths."""

import json
from pathlib import Path


class SourceLayout:
    """Map physical sources to the include tree used by released kernels."""

    def __init__(self, native: Path):
        self.root = native
        registry = native / "components.json"
        entries = (
            json.loads(registry.read_text())["components"] if registry.is_file() else []
        )
        self.directories = {}
        self.files = {}
        for item in entries:
            name = item["name"]
            self.directories[name] = self._path(item.get("path", name))
            for logical, physical in item.get("files", {}).items():
                path = self._path(physical)
                if path in self.files or not path.is_file():
                    raise ValueError(f"Duplicate or missing native source: {path}")
                self.files[path] = self._path(name + "/" + logical)

    def _path(self, name):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Invalid native source path: {name}")
        return self.root / path

    def sources(self, components):
        if components is None:
            return [p for p in self.root.rglob("*") if p.is_file()]
        paths = [p for p in self.root.iterdir() if p.is_file()]
        for name in ("common", "host_memory", *components):
            directory = self.directories.get(name, self.root / name)
            paths.extend(p for p in directory.rglob("*") if p.is_file())
        paths.extend(
            p
            for p, logical in self.files.items()
            if logical.relative_to(self.root).parts[0] in components
        )
        return paths

    def resolve(self, logical):
        """Resolve an include such as qwen4_gdn/layout.h to its source."""
        path = self.root / logical
        for physical, alias in self.files.items():
            if alias == path:
                return physical
        name, *parts = Path(logical).parts
        return self.directories.get(name, self.root / name).joinpath(*parts)

    def snapshot_name(self, source):
        alias = self.files.get(source)
        if alias is None:
            for component, directory in self.directories.items():
                if source.is_relative_to(directory):
                    alias = self.root / component / source.relative_to(directory)
                    break
        return (alias or source).relative_to(self.root.parent).as_posix()
