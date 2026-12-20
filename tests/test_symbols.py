"""Tests for multi-language symbol and manifest extraction."""

from __future__ import annotations

import unittest
from pathlib import Path

from archguide.scanner import ScannedFile
from archguide.symbols import extract_file_symbols, format_file_symbols


def _make_file(rel_path: str, language: str, content: str, is_manifest: bool = False) -> ScannedFile:
    return ScannedFile(
        rel_path=rel_path,
        abs_path=Path(rel_path),
        size_bytes=len(content.encode("utf-8")),
        line_count=content.count("\n") + 1,
        language=language,
        content=content,
        is_manifest=is_manifest,
    )


class SymbolExtractorTests(unittest.TestCase):
    def test_python_ast_extraction(self) -> None:
        src = '''"""HTTP API gateway service."""

import os
from .db import Store

DEFAULT_PORT = 8080

class Service(BaseService):
    """Handles inbound requests."""

    def __init__(self, store: Store) -> None:
        self.store = store

    async def handle(self, req_id: str) -> dict:
        return {}

@app.get("/health")
def health() -> str:
    return "ok"

def main() -> None:
    pass

if __name__ == "__main__":
    main()
'''
        fs = extract_file_symbols(_make_file("src/server.py", "python", src))
        self.assertEqual(fs.module_doc, "HTTP API gateway service.")
        self.assertEqual(fs.imports, ["os", ".db"])
        self.assertIn('if __name__ == "__main__"', fs.entry_points)
        self.assertIn("def main()", fs.entry_points)
        self.assertTrue(any("health" in ep for ep in fs.entry_points))

        names = [s.name for s in fs.symbols]
        self.assertIn("DEFAULT_PORT", names)
        self.assertIn("Service", names)
        self.assertIn("health", names)
        service_sym = next(s for s in fs.symbols if s.name == "Service")
        self.assertEqual([c.name for c in service_sym.children], ["__init__", "handle"])

        rendered = format_file_symbols(fs)
        self.assertIn("ENTRY POINT", rendered)
        self.assertIn("class Service(BaseService)", rendered)

    def test_typescript_extraction_ignores_comments_and_strings(self) -> None:
        src = '''import express from "express";
import { UserRepo } from "./repo";

// function commentedOut() {}
const fake = "export class FakeClass {}";

/** Primary user service. */
export class UserService extends BaseService {
}

export interface ApiResult {
  ok: boolean;
}

export const startServer = async (port: number): Promise<void> => {
  const app = express();
  app.get("/users", () => {});
};
'''
        fs = extract_file_symbols(_make_file("src/index.ts", "typescript", src))
        self.assertEqual(fs.imports, ["express", "./repo"])
        names = [s.name for s in fs.symbols]
        self.assertIn("UserService", names)
        self.assertIn("ApiResult", names)
        self.assertIn("startServer", names)
        self.assertNotIn("commentedOut", names)
        self.assertNotIn("FakeClass", names)
        self.assertTrue(any("app.get" in ep for ep in fs.entry_points))
        rendered = format_file_symbols(fs)
        self.assertIn("class UserService extends BaseService", rendered)

    def test_go_and_rust_extraction(self) -> None:
        go_src = '''package main
import (
    "fmt"
    "net/http"
)
type Server struct{}
func (s *Server) Handle(w http.ResponseWriter) {}
func main() { fmt.Println("hi") }
'''
        go_fs = extract_file_symbols(_make_file("cmd/api/main.go", "go", go_src))
        self.assertEqual(go_fs.imports, ["fmt", "net/http"])
        self.assertIn("func main()", go_fs.entry_points)
        self.assertEqual([s.name for s in go_fs.symbols], ["Server", "Handle", "main"])

        rs_src = '''use std::io;
pub struct Config { port: u16 }
pub async fn serve(cfg: Config) -> Result<(), io::Error> { Ok(()) }
fn main() {}
'''
        rs_fs = extract_file_symbols(_make_file("src/main.rs", "rust", rs_src))
        self.assertEqual(rs_fs.imports, ["std::io"])
        self.assertIn("fn main()", rs_fs.entry_points)
        self.assertEqual([s.name for s in rs_fs.symbols], ["Config", "serve", "main"])

    def test_manifest_extraction(self) -> None:
        pkg_json = '''{
  "name": "my-cli",
  "main": "dist/index.js",
  "bin": {"mycli": "bin/cli.js"},
  "scripts": {"build": "tsc", "test": "vitest"},
  "dependencies": {"commander": "^12.0.0"}
}'''
        pkg_fs = extract_file_symbols(_make_file("package.json", "json", pkg_json, is_manifest=True))
        self.assertIn("my-cli", pkg_fs.module_doc)
        self.assertIn("main: dist/index.js", pkg_fs.entry_points)
        self.assertIn("bin `mycli` -> bin/cli.js", pkg_fs.entry_points)
        self.assertEqual(pkg_fs.imports, ["commander"])

        pyproject = '''[project]
name = "demo-tool"
dependencies = ["httpx>=0.27"]

[project.scripts]
demo = "demo_tool.cli:main"
'''
        py_fs = extract_file_symbols(_make_file("pyproject.toml", "toml", pyproject, is_manifest=True))
        self.assertIn("demo-tool", py_fs.module_doc)
        self.assertIn("script `demo` -> demo_tool.cli:main", py_fs.entry_points)
        self.assertEqual(py_fs.imports, ["httpx>=0.27"])
        self.assertIn("script demo = demo_tool.cli:main", format_file_symbols(py_fs))


if __name__ == "__main__":
    unittest.main()
