#!/usr/bin/env python3
"""
Gera gráficos de benchmark a partir do CSV produzido por benchmark_seq.py.
Plota: tempo de execução, speedup e eficiência.
Pode comparar múltiplos CSVs (ex: seq, mpi, omp-gpu, cuda).
"""
import csv
import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

def read_csv(path):
    data = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            n = int(row["N"])
            data[n] = {
                "mean": float(row["tempo_medio_s"]),
                "stdev": float(row["desvio_padrao_s"]),
                "gens": int(row["geracoes"]),
                "runs": int(row["execucoes"]),
            }
    return data

def plot_time(ax, all_data, labels):
    """Tempo de execução vs N (log-log)."""
    for data, label in zip(all_data, labels):
        ns = sorted(data.keys())
        means = [data[n]["mean"] for n in ns]
        stdevs = [data[n]["stdev"] for n in ns]
        ax.errorbar(ns, means, yerr=stdevs, marker="o", capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Tamanho da grade (N x N)")
    ax.set_ylabel("Tempo médio (s)")
    ax.set_title("Tempo de execução (100 gerações)")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

def plot_speedup(ax, all_data, labels):
    """Speedup vs N. Baseline é o primeiro dataset (sequencial)."""
    if len(all_data) < 2:
        ax.text(0.5, 0.5, "Adicione CSVs de outras versões para speedup",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Speedup (relativo ao sequencial)")
        return

    baseline = all_data[0]
    for data, label in zip(all_data[1:], labels[1:]):
        ns = sorted(set(baseline.keys()) & set(data.keys()))
        if not ns:
            continue
        speedups = [baseline[n]["mean"] / data[n]["mean"] for n in ns]
        ax.plot(ns, speedups, marker="o", label=label)
    # Linha de speedup ideal = 1 (para o próprio sequencial)
    ax.axhline(y=1, color="gray", linestyle="--", alpha=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Tamanho da grade (N x N)")
    ax.set_ylabel("Speedup")
    ax.set_title("Speedup relativo à versão sequencial")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

def plot_efficiency(ax, all_data, labels):
    """Eficiência vs N. Requer saber o número de threads/processos de cada versão."""
    # Como não temos essa info no CSV, plotamos apenas se houver metadados
    # Por enquanto, mostramos speedup ideal (linear) como referência
    if len(all_data) < 2:
        ax.text(0.5, 0.5, "Adicione CSVs de outras versões para eficiência",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Eficiência (speedup / recursos)")
        return

    baseline = all_data[0]
    for data, label in zip(all_data[1:], labels[1:]):
        ns = sorted(set(baseline.keys()) & set(data.keys()))
        if not ns:
            continue
        speedups = [baseline[n]["mean"] / data[n]["mean"] for n in ns]
        # Assumimos que o label contém info de recursos (ex: "MPI 4 proc", "OMP 8 threads")
        # Tentamos extrair número
        import re
        m = re.search(r"(\d+)", label)
        nprocs = int(m.group(1)) if m else 1
        efficiency = [s / nprocs for s in speedups]
        ax.plot(ns, efficiency, marker="o", label=f"{label} (/{nprocs})")
    ax.axhline(y=1, color="gray", linestyle="--", alpha=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Tamanho da grade (N x N)")
    ax.set_ylabel("Eficiência")
    ax.set_title("Eficiência paralela")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

def main():
    parser = argparse.ArgumentParser(description="Gera gráficos de benchmark")
    parser.add_argument("csvs", nargs="+", type=Path, help="Arquivos CSV de benchmark")
    parser.add_argument("-l", "--labels", nargs="+", help="Rótulos para cada CSV (ordem igual)")
    parser.add_argument("-o", "--output-dir", type=Path, default=RESULTS / "sequencial",
                        help="Diretório de saída dos gráficos")
    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.csvs):
        print("Número de rótulos deve igualar número de CSVs", file=sys.stderr)
        sys.exit(1)

    labels = args.labels or [csv.stem for csv in args.csvs]
    all_data = [read_csv(csv) for csv in args.csvs]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Tempo
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_time(ax, all_data, labels)
    fig.tight_layout()
    fig.savefig(args.output_dir / "benchmark_tempo.png", dpi=150)
    plt.close(fig)

    # Speedup
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_speedup(ax, all_data, labels)
    fig.tight_layout()
    fig.savefig(args.output_dir / "benchmark_speedup.png", dpi=150)
    plt.close(fig)

    # Eficiência
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_efficiency(ax, all_data, labels)
    fig.tight_layout()
    fig.savefig(args.output_dir / "benchmark_eficiencia.png", dpi=150)
    plt.close(fig)

    print(f"Gráficos salvos em {args.output_dir}")

if __name__ == "__main__":
    main()