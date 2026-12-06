#!/usr/bin/env python3
"""
Benchmark da versão sequencial do Jogo da Vida.

Mede o tempo de COMPUTAÇÃO (compute_ms da linha TIMING, contrato em
include/timing.h), sem leitura/escrita de arquivo nem início de processo.
Faz `--warmup` execuções descartadas (cache de página do arquivo de entrada,
frequência da CPU) e depois `--runs` execuções medidas; emite CSV com média,
desvio, mediana, mínimo, máximo e vazão (MCUPS = milhões de células
atualizadas por segundo, independente do tamanho da grade).

Colunas legadas (lidas por plot_benchmark.py) foram mantidas; tempo_*_s agora
é tempo de computação. As novas ficam no fim.
"""
import argparse
import csv
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from timing_lib import TimingError, mcups, parse_timing  # noqa: E402

ROOT = Path(__file__).parent.parent
BIN = ROOT / "bin"
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "sequencial"
SIM = BIN / "life_seq"

DEFAULT_SIZES = [128, 256, 512, 1024, 2048, 4096]
DEFAULT_GENS = 100
RUNS = 5
WARMUP = 1


def run_once(in_file, out_file, gens):
    """Roda o simulador uma vez e devolve o dict da linha TIMING."""
    result = subprocess.run(
        [str(SIM), str(in_file), str(out_file), str(gens)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Falha ao rodar simulador: {result.stderr}")
    try:
        return parse_timing(result.stderr)
    except TimingError as e:
        raise RuntimeError(f"Saída de tempo inválida ({e}). "
                           "O binário está desatualizado? Rode 'make'.")


def benchmark(in_file, gens, runs=RUNS, warmup=WARMUP):
    """Retorna a lista de dicts TIMING das `runs` execuções medidas."""
    tmp_out = in_file.with_suffix(".tmp.bin")
    try:
        for _ in range(warmup):
            run_once(in_file, tmp_out, gens)
        return [run_once(in_file, tmp_out, gens) for _ in range(runs)]
    finally:
        if tmp_out.exists():
            tmp_out.unlink()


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


def machine_info():
    """Uma linha com a máquina, para registrar de onde vieram os números."""
    cpu = platform.processor() or "?"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return f"{platform.node()} | {cpu} | {os.cpu_count()} CPUs lógicas"


def main():
    parser = argparse.ArgumentParser(description="Benchmark life_seq")
    parser.add_argument("-s", "--sizes", nargs="+", type=int, default=DEFAULT_SIZES,
                        help="Tamanhos N (grade NxN)")
    parser.add_argument("-g", "--gens", type=int, default=DEFAULT_GENS,
                        help="Número de gerações")
    parser.add_argument("-r", "--runs", type=int, default=RUNS,
                        help="Execuções medidas por configuração")
    parser.add_argument("-w", "--warmup", type=int, default=WARMUP,
                        help="Execuções de aquecimento descartadas")
    parser.add_argument("-o", "--output", type=Path, default=RESULTS / "benchmark_seq.csv",
                        help="Arquivo CSV de saída")
    args = parser.parse_args()

    if not SIM.exists():
        print(f"Simulador não encontrado: {SIM}. Rode 'make' primeiro.", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ensure_data(args.sizes)
    print(f"Máquina: {machine_info()}")

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "geracoes", "execucoes", "tempo_medio_s", "desvio_padrao_s",
                         "tempo_min_s", "tempo_max_s", "tempos_individuais_s",
                         "tempo_mediana_s", "tempo_total_medio_s", "mcups_medio", "versao"])

        for n in args.sizes:
            in_file = DATA / f"soup_{n}.bin"
            print(f"\nBenchmark N={n}, gens={args.gens}, "
                  f"warmup={args.warmup}, runs={args.runs}...")
            ts = benchmark(in_file, args.gens, args.runs, args.warmup)

            times = [t["compute_ms"] / 1e3 for t in ts]          # s
            totals = [t["total_ms"] / 1e3 for t in ts]           # s
            rates = [mcups(t) for t in ts]
            mean_t = statistics.mean(times)
            stdev_t = statistics.stdev(times) if len(times) > 1 else 0.0
            times_str = ";".join(f"{t:.6f}" for t in times)

            writer.writerow([n, args.gens, args.runs,
                             f"{mean_t:.6f}", f"{stdev_t:.6f}",
                             f"{min(times):.6f}", f"{max(times):.6f}", times_str,
                             f"{statistics.median(times):.6f}",
                             f"{statistics.mean(totals):.6f}",
                             f"{statistics.mean(rates):.2f}", ts[0]["version"]])
            print(f"  computação: media={mean_t:.4f}s desvio={stdev_t:.4f}s "
                  f"mediana={statistics.median(times):.4f}s min={min(times):.4f}s "
                  f"| {statistics.mean(rates):.1f} MCUPS")

    print(f"\nResultados salvos em {args.output}")


if __name__ == "__main__":
    main()
