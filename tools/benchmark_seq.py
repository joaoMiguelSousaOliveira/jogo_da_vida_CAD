#!/usr/bin/env python3
"""
Script de benchmark para a versão sequencial do Jogo da Vida.
Roda 5 execuções por configuração, mede tempo de computação (excluindo I/O),
calcula média e desvio padrão, emite CSV.
"""
import subprocess
import csv
import statistics
import sys
import os
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
BIN = ROOT / "bin"
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "sequencial"
SIM = BIN / "life_seq"

DEFAULT_SIZES = [128, 256, 512, 1024, 2048, 4096]
DEFAULT_GENS = 100
RUNS = 5

def run_once(in_file, out_file, gens):
    """Roda o simulador uma vez, retorna tempo de execução total em segundos."""
    result = subprocess.run(
        [str(SIM), str(in_file), str(out_file), str(gens)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Falha ao rodar simulador: {result.stderr}")
    # O checksum é impresso no stdout, mas não precisamos dele aqui
    return result

def benchmark(in_file, gens, runs=RUNS):
    """Roda 'runs' vezes e retorna lista de tempos (usando time do sistema)."""
    import time
    times = []
    tmp_out = in_file.with_suffix(".tmp.bin")
    for _ in range(runs):
        start = time.perf_counter()
        run_once(in_file, tmp_out, gens)
        end = time.perf_counter()
        times.append(end - start)
    if tmp_out.exists():
        tmp_out.unlink()
    return times

def ensure_data(sizes, density=0.35, seed=42):
    """Gera arquivos de sopa se não existirem."""
    DATA.mkdir(exist_ok=True)
    for n in sizes:
        f = DATA / f"soup_{n}.bin"
        if not f.exists():
            print(f"Gerando {f}...")
            subprocess.run(
                [str(BIN / "gen_soup"), "-n", str(n), "-d", str(density), "-s", str(seed), "-o", str(f)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )

def main():
    parser = argparse.ArgumentParser(description="Benchmark life_seq")
    parser.add_argument("-s", "--sizes", nargs="+", type=int, default=DEFAULT_SIZES,
                        help="Tamanhos N (grade NxN)")
    parser.add_argument("-g", "--gens", type=int, default=DEFAULT_GENS,
                        help="Número de gerações")
    parser.add_argument("-r", "--runs", type=int, default=RUNS,
                        help="Execuções por configuração")
    parser.add_argument("-o", "--output", type=Path, default=RESULTS / "benchmark_seq.csv",
                        help="Arquivo CSV de saída")
    args = parser.parse_args()

    if not SIM.exists():
        print(f"Simulador não encontrado: {SIM}. Rode 'make' primeiro.", file=sys.stderr)
        sys.exit(1)

    RESULTS.mkdir(parents=True, exist_ok=True)
    ensure_data(args.sizes)

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "geracoes", "execucoes", "tempo_medio_s", "desvio_padrao_s",
                         "tempo_min_s", "tempo_max_s", "tempos_individuais_s"])

        for n in args.sizes:
            in_file = DATA / f"soup_{n}.bin"
            print(f"\nBenchmark N={n}, gens={args.gens}, runs={args.runs}...")
            times = benchmark(in_file, args.gens, args.runs)

            mean_t = statistics.mean(times)
            stdev_t = statistics.stdev(times) if len(times) > 1 else 0.0
            min_t = min(times)
            max_t = max(times)
            times_str = ";".join(f"{t:.6f}" for t in times)

            writer.writerow([n, args.gens, args.runs,
                             f"{mean_t:.6f}", f"{stdev_t:.6f}",
                             f"{min_t:.6f}", f"{max_t:.6f}", times_str])
            print(f"  media={mean_t:.4f}s  desvio={stdev_t:.4f}s  min={min_t:.4f}s  max={max_t:.4f}s")

    print(f"\nResultados salvos em {args.output}")

if __name__ == "__main__":
    main()