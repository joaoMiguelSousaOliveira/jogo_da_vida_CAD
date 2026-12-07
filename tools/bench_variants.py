#!/usr/bin/env python3
"""
Compara BINÁRIOS de simulador em MCUPS (milhões de células atualizadas/s).

Uso:
    python3 tools/bench_variants.py [-s N1,N2,...] [-w TRABALHO] [-r RUNS] rotulo=binario ...

    python3 tools/bench_variants.py -s 256,1024,2048,4096 \\
        anterior=/tmp/life_seq_anterior novo=bin/life_seq native=/tmp/life_seq_native

Todos os binários seguem a interface <bin> entrada saida geracoes e emitem a
linha TIMING (include/timing.h). Para cada tamanho N:
  - gerações = max(5, TRABALHO / N²): o trabalho por tamanho fica ≈ constante
    (padrão 3e8 atualizações de célula), em vez de um número fixo de gerações;
  - 1 execução de aquecimento é descartada e as RUNS seguintes são medidas;
  - reporta a MEDIANA de compute_ms convertida em MCUPS (sem I/O);
  - exige que o checksum seja IDÊNTICO entre todos os binários, senão aborta
    com código 1: comparar o tempo de saídas diferentes não faz sentido.
A razão ("x") é sempre relativa ao primeiro binário da lista.
"""
import argparse
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_seq import DATA, ensure_data  # noqa: E402
from timing_lib import TimingError, mcups, parse_timing  # noqa: E402


def run(binary, in_file, out_file, gens):
    p = subprocess.run([binary, str(in_file), str(out_file), str(gens)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{binary} falhou: {p.stderr.strip()[:200]}")
    try:
        t = parse_timing(p.stderr)
    except TimingError as e:
        raise RuntimeError(f"{binary}: linha TIMING inválida ({e})")
    return mcups(t), p.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("variants", nargs="+", metavar="rotulo=binario")
    # Lista separada por vírgula (um único argumento): com nargs="+" o argparse
    # engoliria os rotulo=binario que vêm depois.
    ap.add_argument("-s", "--sizes", default="256,1024,2048,4096",
                    help="tamanhos N separados por vírgula (padrão 256,1024,2048,4096)")
    ap.add_argument("-w", "--work", type=float, default=3e8,
                    help="atualizações de célula por medição (padrão 3e8)")
    ap.add_argument("-r", "--runs", type=int, default=5, help="execuções medidas")
    args = ap.parse_args()

    try:
        sizes = [int(x) for x in args.sizes.split(",") if x]
    except ValueError:
        ap.error(f"-s espera inteiros separados por vírgula, recebido {args.sizes!r}")
    if not sizes or any(n < 1 for n in sizes):
        ap.error("-s precisa de ao menos um tamanho positivo")

    variants = []
    for v in args.variants:
        label, sep, path = v.partition("=")
        if not sep or not Path(path).exists():
            ap.error(f"esperado rotulo=binario existente, recebido {v!r}")
        variants.append((label, path))

    ensure_data(sizes)
    head = f"{'N':>6} {'gens':>5} |" + "".join(f" {lbl:>14}" for lbl, _ in variants)
    print(head)
    print("-" * len(head))

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.bin"
        for n in sizes:
            in_file = DATA / f"soup_{n}.bin"
            gens = max(5, int(args.work / (n * n)))
            med, checks = {}, set()
            for label, path in variants:
                run(path, in_file, out, gens)                       # aquecimento
                vals = []
                for _ in range(args.runs):
                    rate, cks = run(path, in_file, out, gens)
                    vals.append(rate)
                    checks.add(cks)
                med[label] = statistics.median(vals)
            if len(checks) != 1:
                print(f"\nERRO: checksums diferentes entre os binários em N={n}: {sorted(checks)}",
                      file=sys.stderr)
                return 1
            base = med[variants[0][0]]
            cells = "".join(f" {med[l]:>8.0f} ({med[l] / base:>4.1f}x)" for l, _ in variants)
            print(f"{n:>6} {gens:>5} |{cells}")
    print(f"\nMCUPS, mediana de {args.runs} execuções; checksums idênticos entre os binários.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as e:          # binário falhou ou sem linha TIMING válida
        print(f"ERRO: {e}", file=sys.stderr)
        sys.exit(1)
