#!/usr/bin/python3
# -*- coding: utf-8 -*-

import ast
import pathlib
import unittest

from gomoku_15_15.stdio_play import _parse_move, run_stdio_game
from gomoku_9_9 import stdio_play as gomoku9_stdio


class TestStdioMoveParsing(unittest.TestCase):
    def test_parse_compact_coordinate(self):
        self.assertEqual(_parse_move("E5", rows=9, columns=9), 4 * 9 + 4)

    def test_parse_spaced_coordinate(self):
        self.assertEqual(_parse_move("O 15", rows=15, columns=15), 14 * 15 + 14)

    def test_parse_rejects_out_of_bounds(self):
        self.assertIsNone(_parse_move("P1", rows=15, columns=15))
        self.assertIsNone(_parse_move("A16", rows=15, columns=15))

    def test_gomoku9_does_not_import_gomoku15(self):
        source = pathlib.Path(gomoku9_stdio.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertFalse(any(name.startswith("gomoku_15_15") for name in imported))
        self.assertIs(run_stdio_game, gomoku9_stdio.run_stdio_game)


if __name__ == "__main__":
    unittest.main()
