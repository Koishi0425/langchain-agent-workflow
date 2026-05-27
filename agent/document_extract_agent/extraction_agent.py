from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts import extract_schema as engine


class DocumentExtractAgent:
    """Dedicated agent for product document schema extraction.

    This agent intentionally stays outside the main GraphAgent workflow. It can be
    called by scripts, tests, or a future tool wrapper without changing the main
    agent framework.
    """

    def __init__(
        self,
        *,
        raw_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir).resolve() if raw_dir else engine.RAW_DIR
        self.output_dir = Path(output_dir).resolve() if output_dir else engine.DEFAULT_OUTPUT_DIR

    def list_raw_files(self) -> list[Path]:
        return sorted(self.raw_dir.glob("*.docx"))

    def extract(
        self,
        source: str | Path | None = None,
        *,
        raw_index: int = 1,
        method: str = "rules",
        max_chars: int = 60000,
        max_output_tokens: int = 4000,
        prompt_schema: str = "compact",
    ) -> dict[str, Any]:
        source_path = self._resolve_source(source, raw_index=raw_index)
        parsed = engine.parse_docx(source_path)
        if method == "rules":
            return engine.extract_schema(parsed)
        if method == "llm":
            return engine.extract_schema_llm(
                parsed,
                max_chars=max_chars,
                max_output_tokens=max_output_tokens,
                prompt_schema=prompt_schema,
            )
        raise ValueError(f"Unsupported extraction method: {method}")

    def extract_to_file(
        self,
        source: str | Path | None = None,
        *,
        raw_index: int = 1,
        method: str = "rules",
        output: str | Path | None = None,
        max_chars: int = 60000,
        max_output_tokens: int = 4000,
        prompt_schema: str = "compact",
    ) -> tuple[dict[str, Any], Path]:
        source_path = self._resolve_source(source, raw_index=raw_index)
        data = self.extract(
            source_path,
            method=method,
            max_chars=max_chars,
            max_output_tokens=max_output_tokens,
            prompt_schema=prompt_schema,
        )
        output_path = self._resolve_output(source_path, output=output, method=method)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data, output_path

    def summarize(self, data: dict[str, Any]) -> dict[str, int]:
        return engine._summary(data)

    def _resolve_source(self, source: str | Path | None, *, raw_index: int) -> Path:
        if source is not None:
            path = Path(source)
            return path.resolve() if path.is_absolute() else (engine.PROJECT_ROOT / path).resolve()

        files = self.list_raw_files()
        if not files:
            raise FileNotFoundError(f"No docx files found in {self.raw_dir}")
        if raw_index < 1 or raw_index > len(files):
            raise IndexError(f"raw_index must be between 1 and {len(files)}")
        return files[raw_index - 1]

    def _resolve_output(self, source: Path, *, output: str | Path | None, method: str) -> Path:
        if output is not None:
            path = Path(output)
            return path.resolve() if path.is_absolute() else (engine.PROJECT_ROOT / path).resolve()

        suffix = "llm.schema.json" if method == "llm" else "schema.json"
        return self.output_dir / f"{source.stem}.{suffix}"
