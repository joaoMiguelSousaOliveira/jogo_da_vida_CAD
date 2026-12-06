#!/usr/bin/env python3
"""Testes unitários do validador da linha TIMING (tools/timing_lib.py).

Uso: python3 tests/test_timing_lib.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from timing_lib import TimingError, mcups, parse_timing  # noqa: E402

GOOD = ("TIMING version=seq w=10 h=10 gens=5 gens_run=5 procs=1 threads=1 "
        "read_ms=1 h2d_ms=0 compute_ms=2 d2h_ms=0 write_ms=1 total_ms=5")


def line(**over):
    """GOOD com alguns campos trocados (ex.: line(compute_ms='nan'))."""
    toks = []
    for tok in GOOD.split():
        k = tok.split("=")[0]
        toks.append(f"{k}={over.pop(k)}" if k in over else tok)
    toks += [f"{k}={v}" for k, v in over.items()]
    return " ".join(toks)


class ParseTiming(unittest.TestCase):
    def test_valida(self):
        t = parse_timing(GOOD)
        self.assertEqual(t["version"], "seq")
        self.assertEqual(t["compute_ms"], 2.0)

    def test_extras(self):
        t = parse_timing(line(pop=123, variant="tiled"))
        self.assertEqual(t["pop"], 123.0)
        self.assertEqual(t["variant"], "tiled")

    def test_rejeita_invalidos(self):
        casos = {
            "campo ausente": GOOD.replace(" read_ms=1", ""),
            "tempo negativo": line(compute_ms=-2),
            "gens_run > gens": line(gens_run=9),
            "compute > total": line(compute_ms=99),
            "w zero": line(w=0),
            "sem TIMING": "nada",
            "duas linhas": GOOD + "\n" + GOOD,
        }
        for nome, texto in casos.items():
            with self.subTest(nome), self.assertRaises(TimingError):
                parse_timing(texto)

    def test_rejeita_nao_finitos(self):
        for campo in ("read_ms", "h2d_ms", "compute_ms", "d2h_ms", "write_ms", "total_ms"):
            for valor in ("nan", "NaN", "inf", "-inf", "infinity"):
                with self.subTest(campo=campo, valor=valor), self.assertRaises(TimingError):
                    parse_timing(line(**{campo: valor}))

    def test_rejeita_extra_nao_finito(self):
        for valor in ("nan", "inf"):
            with self.subTest(valor), self.assertRaises(TimingError):
                parse_timing(line(pop=valor))


class Mcups(unittest.TestCase):
    def test_vazao(self):
        # 10*10 células * 5 gerações em 2 ms = 0,25 MCUPS
        self.assertAlmostEqual(mcups(parse_timing(GOOD)), 100 * 5 / (2 * 1e3))

    def test_sem_trabalho_nao_e_nan(self):
        t = parse_timing(line(gens=0, gens_run=0, compute_ms=0))
        self.assertEqual(mcups(t), 0.0)

    def test_tempo_zero_com_trabalho_e_nan(self):
        t = parse_timing(line(compute_ms=0))
        self.assertTrue(math.isnan(mcups(t)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
