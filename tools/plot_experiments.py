#!/usr/bin/env python3
"""
Gráficos e tabelas dos experimentos (PR 6), a partir da pasta gerada por run_experiments.py.

    python3 tools/plot_experiments.py                          # rodada mais recente (sem _teste)
    python3 tools/plot_experiments.py results/experimentos/<data>_<máquina>_<perfil>
    python3 tools/plot_experiments.py DIR --format png svg -o figuras/
    make plots                                                 # idem, rodada mais recente

    # figuras que comparam rodadas (para os slides), na pasta da rodada de GPU:
    python3 tools/plot_experiments.py GPU_DEPOIS --antes GPU_ANTES --cpu CPU

Lê raw.csv (só execuções com checksum_ok=1) e meta.json; recalcula mediana e desvio de
cada configuração a partir das execuções, para ter barra de erro em qualquer métrica.
Grava em DIR/figuras/ (ou -o):

  strong_tempo        compute_ms x núcleos, um painel por N (barra de erro = desvio)
  strong_speedup      speedup sobre a sequencial x núcleos (MPI puro, OpenMP puro, ideal)
  strong_eficiencia   eficiência = speedup / núcleos
  strong_heatmap      speedup de cada divisão P x T, no maior N
  halo_comm           comm_ms com halo overlap x sendrecv, no maior N
  weak_eficiencia     eficiência fraca T(1) / T(c), com T(1) = MPI 1x1
  gpu_tempo           compute_ms x N, um painel por número de gerações
  gpu_mcups           vazão (MCUPS) x N: OpenMP-GPU contra CUDA contra sequencial
  gpu_speedup         speedup sobre a sequencial: só cálculo e com as transferências
  gpu_transferencia   fração do tempo em h2d / cálculo / d2h, por N e gerações
  gpu_omp_antes_depois  (--antes) speedup do OpenMP-GPU em duas rodadas de GPU, com a CUDA
                      basic de referência: o efeito de uma mudança no OpenMP-GPU
  strong_nos          (--um-no) melhor speedup por número de núcleos: rodada de 1 nó × a de
                      vários nós (--nodes no run_experiments)
  cpu_x_gpu           (--cpu) vazão no mesmo problema: sequencial, MPI + OpenMP com o maior
                      número de núcleos (da rodada de CPU) e as versões de GPU
  tabelas.md          tabelas em Markdown das mesmas grandezas, prontas para os slides

Definições (todas com a MEDIANA de compute_ms, que exclui I/O):
  speedup     S = T_seq / T, com T_seq = life_seq na mesma suíte, N e gerações (PR 1b)
  eficiência  E = S / (P x T)
  fraca       E_f(c) = T(1x1) / T(c), mesma largura e c vezes mais linhas
Suítes ou versões ausentes na rodada são puladas, com aviso.

Baseline anômalo: num tamanho em que a sequencial ficou ao mesmo tempo lenta (vazão abaixo de
90% da mediana dela nas mesmas gerações) e instável (desvio acima de 3%), o speedup fica
inflado. O gpu_speedup marca esses tamanhos com uma faixa e uma nota, e o tabelas.md avisa.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError:
    sys.exit("matplotlib não encontrado: sudo apt install python3-matplotlib "
             "(ou pip install matplotlib num venv)")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "experimentos"

# Paleta de referência validada (skill de dataviz): os três primeiros slots passam no
# teste de daltonismo par a par; nenhuma figura usa mais de três cores de série.
# Cada entidade tem sempre a mesma cor em todas as figuras; a sequencial (baseline) é
# cinza, como as linhas de referência.
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SLOT = ["#257de0", "#f47230", "#00b894"]
SEQ_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STYLE = {
    "seq":        dict(color=INK2, marker="D", label="Sequencial (baseline)"),
    "cuda_basic": dict(color=SLOT[0], marker="o", label="CUDA basic"),
    "cuda_tiled": dict(color=SLOT[1], marker="s", label="CUDA tiled"),
    "omp_gpu":    dict(color=SLOT[2], marker="^", label="OpenMP-GPU"),
    "mpi":        dict(color=SLOT[0], marker="o", label="MPI puro (c×1)"),
    "omp":        dict(color=SLOT[1], marker="s", label="OpenMP puro (1×c)"),
    "overlap":    dict(color=SLOT[0], label="overlap (Isend/Irecv + miolo)"),
    "sendrecv":   dict(color=SLOT[1], label="sendrecv"),
    "compute":    dict(color=SLOT[0], label="cálculo"),
    "h2d":        dict(color=SLOT[1], label="h2d"),
    "d2h":        dict(color=SLOT[2], label="d2h"),
}
GPU_VERSIONS = ["cuda_basic", "cuda_tiled", "omp_gpu"]
# Nome curto no rótulo de fim de linha: a identidade vai no texto, não só na cor.
SHORT = {"mpi": "MPI", "omp": "OpenMP", "cuda_basic": "basic", "cuda_tiled": "tiled",
         "omp_gpu": "OMP-GPU"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 8, "lines.solid_capstyle": "round",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


# --------------------------------------------------------------------------- dados

def num(x):
    return float(x) if x not in ("", None) else None


def load(rundir):
    """Agrupa as execuções válidas por configuração e calcula mediana e desvio."""
    groups = defaultdict(list)
    bad = 0
    with open(rundir / "raw.csv") as f:
        for r in csv.DictReader(f):
            if r["checksum_ok"] != "1":
                bad += 1
                continue
            key = (r["suite"], r["version"], r["halo"], int(r["w"]), int(r["h"]),
                   int(r["gens"]), int(r["procs"]), int(r["threads"]))
            groups[key].append(r)
    stats = {}
    for key, rows in groups.items():
        s = {"runs": len(rows)}
        for k in ("compute_ms", "h2d_ms", "d2h_ms", "comm_ms", "mcups", "total_ms"):
            vals = [num(r[k]) for r in rows if num(r[k]) is not None]
            if vals:
                s[k] = statistics.median(vals)
                s[k + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        stats[key] = s
    return stats, bad


class Run:
    def __init__(self, rundir):
        self.dir = rundir
        self.stats, self.bad = load(rundir)
        try:
            self.meta = json.loads((rundir / "meta.json").read_text())
        except (OSError, ValueError):
            self.meta = {}

    def rows(self, suite, version=None, **kw):
        out = []
        for key, s in self.stats.items():
            su, v, halo, w, h, g, p, t = key
            d = dict(suite=su, version=v, halo=halo, w=w, h=h, gens=g, procs=p, threads=t, **s)
            if su != suite or (version and v != version):
                continue
            if all(d[k] == val for k, val in kw.items()):
                out.append(d)
        return out

    @property
    def nodes(self):
        return int(self.meta.get("nodes") or 1)

    def style(self, name):
        """Estilo da série; com vários nós, a série "OpenMP puro" é 1 rank por nó."""
        st = dict(STYLE[name])
        if name == "omp" and self.nodes > 1:
            st["label"] = f"1 rank por nó ({self.nodes}×c/{self.nodes})"
        return st

    def short(self, name):
        return "por nó" if name == "omp" and self.nodes > 1 else SHORT[name]

    def one(self, suite, version, **kw):
        r = self.rows(suite, version, **kw)
        return r[0] if len(r) == 1 else None

    def source(self):
        m = self.meta
        # dirty None (job sem git): o tabelas.md registra; no rodapé dos slides, sem marca
        commit = (m.get("commit") or "?")[:7] + ("+mudanças" if m.get("dirty") else "")
        gpu = (m.get("gpu") or "").split(",")[0]
        nodes = f" em {self.nodes} nós" if self.nodes > 1 else ""
        bits = [self.dir.name, f"commit {commit}", m.get("cpu", "?"),
                f"{m.get('physical_cores_allowed', '?')} núcleos{nodes}"]
        return "Fonte: " + " · ".join(bits + ([gpu] if gpu else []))


# --------------------------------------------------------------------------- figuras

def new_fig(ncols=1, width=6.0, height=4.6, sharey=True, nrows=1):
    """nrows=1: lista de eixos; nrows>1: lista de linhas (cada uma, lista de eixos)."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols + 0.6, height),
                             sharey=sharey, squeeze=False)
    return fig, (list(axes[0]) if nrows == 1 else [list(r) for r in axes])


def finish(fig, run, outdir, name, formats, title, legend_axes=None, source=None):
    """Título na 1ª linha, legenda na 2ª (à esquerda), gráficos, fonte no rodapé."""
    w_in, h_in = fig.get_size_inches()
    top = 1 - (1.05 if legend_axes is not None else 0.6) / h_in
    fig.text(0.01, 1 - 0.12 / h_in, title, fontsize=17, color=INK, ha="left", va="top")
    fig.text(0.01, 0.04 / h_in, source or run.source(), fontsize=9, color=INK2, ha="left",
             va="bottom", wrap=True)
    if legend_axes is not None:
        h, l = legend_axes.get_legend_handles_labels()
        fig.legend(h, l, loc="upper left", ncol=len(l), bbox_to_anchor=(0.003, 1 - 0.5 / h_in),
                   handlelength=1.8, columnspacing=1.6)
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for ax in fig.axes:
        # só o formatador padrão: rótulos fixos (ex.: P no mapa de calor) ficam como estão
        if (ax.get_yscale() == "linear" and ax.get_label() != "<colorbar>"
                and isinstance(ax.yaxis.get_major_formatter(), ScalarFormatter)):
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",")))
    rect = (0, 0.3 / h_in, 1, top)
    fig.tight_layout(rect=rect)
    if place_end_labels(fig):
        fig.tight_layout(rect=rect)     # abre espaço para os rótulos à direita
    for fmt in formats:
        fig.savefig(outdir / f"{name}.{fmt}", dpi=200)
    plt.close(fig)
    return name


def label_end(ax, x, y, text, color):
    """Rótulo no fim da linha; posicionado em finish(), sem sobrepor os vizinhos."""
    if not hasattr(ax, "_end_labels"):
        ax._end_labels = []
    ax._end_labels.append((x, y, text))


def place_end_labels(fig, gap_pt=14):
    fig.canvas.draw()
    placed = False
    for ax in fig.axes:
        labels = getattr(ax, "_end_labels", [])
        if not labels:
            continue
        px = fig.dpi / 72
        disp = sorted(((ax.transData.transform((x, y))[1], x, y, t) for x, y, t in labels))
        prev = None
        for yd, x, y, t in disp:
            target = yd if prev is None else max(yd, prev + gap_pt * px)
            prev = target
            ax.annotate(t, (x, y), xytext=(8, (target - yd) / px), textcoords="offset points",
                        va="center", fontsize=11, color=INK, annotation_clip=False)
            placed = True
    return placed


def compact(v, _pos=None):
    """1.000 -> 1K, 20000 -> 20K (eixos log)."""
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}K"
    return f"{v:g}".replace(".", ",")


def log_axis(ax, subs=(1, 2, 5)):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    ax.yaxis.set_minor_formatter(NullFormatter())


WIDE_CORES = 16     # acima disso o eixo de núcleos vira log2 (1, 2, 4 ... não se amontoam)


def wide(cores):
    return max(cores) > WIDE_CORES


def cores_axis(ax, cores):
    if wide(cores):
        from matplotlib.ticker import NullLocator
        ax.set_xscale("log", base=2)
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(cores)
    ax.set_xticklabels([str(c) for c in cores])
    ax.set_xlabel("núcleos (P × T)")


def split_series(run, suite, n=None, **kw):
    """MPI puro (c×1) e OpenMP puro (1×c), com o 1×1 nos dois. Com K nós, a 2ª série é
    1 rank por nó (K×c/K): o máximo de OpenMP possível."""
    sel = dict(kw)
    if n is not None:
        sel.update(w=n, h=n)
    rows = [r for r in run.rows(suite, "mpi_omp", **sel)
            if r["halo"] in ("overlap", "")]
    halo1 = {r["halo"] for r in rows}
    mpi = sorted((r for r in rows if r["threads"] == 1), key=lambda r: r["procs"])
    omp = sorted((r for r in rows if r["procs"] == run.nodes), key=lambda r: r["threads"])
    return {"mpi": mpi, "omp": omp}, halo1


def fig_strong(run, outdir, fmts, tables):
    sizes = sorted({r["w"] for r in run.rows("strong", "seq")})
    if not sizes:
        return []
    made = []
    # tempo, speedup e eficiência: um painel por N
    for kind in ("tempo", "speedup", "eficiencia"):
        fig, axes = new_fig(len(sizes), width=4.8, sharey=(kind != "tempo"))
        all_cores = {r["procs"] * r["threads"] for r in run.rows("strong", "mpi_omp")}
        logy = wide(all_cores) and kind in ("tempo", "speedup")
        for ax, n in zip(axes, sizes):
            seq = run.one("strong", "seq", w=n, h=n)
            series, _ = split_series(run, "strong", n)
            for name, rows in series.items():
                c = [r["procs"] * r["threads"] for r in rows]
                all_cores.update(c)
                if kind == "tempo":
                    y = [r["compute_ms"] / 1e3 for r in rows]
                    e = [r["compute_ms_sd"] / 1e3 for r in rows]
                    ax.errorbar(c, y, yerr=e, capsize=3, **run.style(name))
                else:
                    s = [seq["compute_ms"] / r["compute_ms"] for r in rows]
                    y = s if kind == "speedup" else [v / ci for v, ci in zip(s, c)]
                    ax.plot(c, y, **run.style(name))
                    txt = f1(y[-1]) if kind == "speedup" else br(y[-1])
                    label_end(ax, c[-1], y[-1], f"{run.short(name)} {txt}", STYLE[name]["color"])
            ax.margins(x=0.16)
            cs = sorted(all_cores)
            cmax = cs[-1]
            if kind == "tempo":
                ax.axhline(seq["compute_ms"] / 1e3, color=INK2, lw=1.2,
                           label="Sequencial (baseline)")
                ax.set_ylabel("compute (s)")
                if logy:
                    # log: o tempo cai 128x; em escala linear os pontos de muitos núcleos somem
                    ax.set_yscale("log")
                    log_axis(ax, (1, 2, 5))
                else:
                    ax.set_ylim(0, seq["compute_ms"] / 1e3 * 1.12)
            elif kind == "speedup":
                # ideal nos próprios pontos: em eixo log, 2 pontos não desenham a diagonal certa
                ax.plot(cs, cs, color=AXIS, lw=1.2, label="ideal")
                ax.set_ylabel("speedup sobre a sequencial")
                if logy:
                    from matplotlib.ticker import NullLocator
                    ax.set_yscale("log", base=2)
                    ax.yaxis.set_minor_locator(NullLocator())
                    ax.set_yticks(cs, [str(c) for c in cs])
                    ax.set_ylim(0.8, cmax * 1.3)
                else:
                    ax.set_ylim(0, cmax + 0.5)
            else:
                ax.axhline(1.0, color=AXIS, lw=1.2, label="ideal")
                ax.set_ylabel("eficiência")
                top = max([1.25] + [max(l.get_ydata()) + 0.1 for l in ax.get_lines()
                                    if len(l.get_ydata())])
                ax.set_ylim(0, max(ax.get_ylim()[1], top))
            ax.set_title(f"N = {n}²", color=INK2, fontsize=13)
            cores_axis(ax, sorted(all_cores))
        for ax in axes[1:]:
            ax.set_ylabel("")
        gens = run.rows("strong", "seq")[0]["gens"]
        titles = {"tempo": f"Escalabilidade forte: tempo de cálculo ({gens} gerações)",
                  "speedup": f"Escalabilidade forte: speedup sobre a sequencial ({gens} gerações)",
                  "eficiencia": "Escalabilidade forte: eficiência (speedup / núcleos)"}
        made.append(finish(fig, run, outdir, f"strong_{kind}", fmts, titles[kind], axes[0]))

    # mapa de calor P x T no maior N
    n = sizes[-1]
    seq = run.one("strong", "seq", w=n, h=n)
    rows = [r for r in run.rows("strong", "mpi_omp", w=n, h=n) if r["halo"] in ("overlap", "")]
    ps = sorted({r["procs"] for r in rows})
    ts = sorted({r["threads"] for r in rows})
    grid = [[None] * len(ts) for _ in ps]
    for r in rows:
        grid[ps.index(r["procs"])][ts.index(r["threads"])] = seq["compute_ms"] / r["compute_ms"]
    vals = [v for row in grid for v in row if v is not None]
    cmap = LinearSegmentedColormap.from_list("azul", SEQ_RAMP)
    fig, (ax,) = new_fig(1, width=7.4, height=5.6)
    masked = [[float("nan") if v is None else v for v in row] for row in grid]
    im = ax.imshow(masked, cmap=cmap, vmin=min(1.0, min(vals)), vmax=max(vals), origin="lower")
    ax.grid(False)
    lo, hi = min(vals), max(vals)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if v is None:
                ax.text(j, i, "—", ha="center", va="center", color=AXIS, fontsize=12)
            else:
                dark = (v - lo) / ((hi - lo) or 1) > 0.55
                many = len(ts) > 5      # 128 núcleos: 8 colunas; 2 casas não cabem na célula
                ax.text(j, i, f1(v) if many else br(v), ha="center", va="center",
                        fontsize=10 if many else 12, color=SURFACE if dark else INK)
    ax.set_xticks(range(len(ts)), [str(t) for t in ts])
    ax.set_yticks(range(len(ps)), [str(p) for p in ps])
    ax.set_xlabel("threads OpenMP por processo (T)")
    ax.set_ylabel("processos MPI (P)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("speedup sobre a sequencial", color=INK2)
    cb.outline.set_visible(False)
    from matplotlib.ticker import FuncFormatter
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",")))
    made.append(finish(fig, run, outdir, "strong_heatmap", fmts,
                       f"Speedup por divisão P × T (N = {n}², halo overlap)"))

    # tabelas
    for n in sizes:
        seq = run.one("strong", "seq", w=n, h=n)
        base11 = run.one("strong", "mpi_omp", w=n, h=n, procs=1, threads=1)
        lines = [f"### Escalabilidade forte, N = {n}² ({seq['gens']} gerações)", "",
                 "| P × T | halo | compute (ms) | desvio (ms) | speedup | eficiência "
                 "| speedup sobre MPI 1×1 | comm (ms) |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                 f"| seq | — | {f1(seq['compute_ms'])} | {f1(seq['compute_ms_sd'])} | 1,00 | — "
                 f"| — | — |"]
        rows = sorted(run.rows("strong", "mpi_omp", w=n, h=n),
                      key=lambda r: (r["procs"] * r["threads"], r["procs"], r["halo"]))
        for r in rows:
            c = r["procs"] * r["threads"]
            s = seq["compute_ms"] / r["compute_ms"]
            s11 = base11["compute_ms"] / r["compute_ms"] if base11 else None
            lines.append(f"| {r['procs']}×{r['threads']} | {r['halo']} | {f1(r['compute_ms'])} "
                         f"| {f1(r['compute_ms_sd'])} | {br(s)} | {br(s / c)} "
                         f"| {br(s11) if s11 else '—'} | {fmt_opt(r.get('comm_ms'))} |")
        tables.append("\n".join(lines))
    return made


def fig_halo(run, outdir, fmts, tables):
    rows = run.rows("strong", "mpi_omp")
    rows = [r for r in rows if r["procs"] > 1]
    if not rows or {r["halo"] for r in rows} != {"overlap", "sendrecv"}:
        return []
    n = max(r["w"] for r in rows)
    rows = [r for r in rows if r["w"] == n]
    splits = sorted({(r["procs"], r["threads"]) for r in rows},
                    key=lambda s: (s[0] * s[1], s[0]))
    many = len(splits) > 12     # 128 núcleos: dezenas de divisões; rótulos na vertical
    fig, (ax,) = new_fig(1, width=max(9, 0.36 * len(splits)), height=5.4 if many else 4.8)
    width = 0.36
    for k, halo in enumerate(("overlap", "sendrecv")):
        xs, ys, es = [], [], []
        for i, (p, t) in enumerate(splits):
            r = next((r for r in rows if (r["procs"], r["threads"]) == (p, t)
                      and r["halo"] == halo), None)
            if r and "comm_ms" in r:
                xs.append(i + (k - 0.5) * width)
                ys.append(r["comm_ms"])
                es.append(r["comm_ms_sd"])
        ax.bar(xs, ys, width=width, yerr=es, capsize=3, edgecolor=SURFACE, linewidth=1.5,
               error_kw=dict(ecolor=INK2, elinewidth=1), **STYLE[halo])
    ax.set_xticks(range(len(splits)), [f"{p}×{t}" for p, t in splits],
                  rotation=90 if many else 0, fontsize=10 if many else None)
    ax.set_xlabel("P × T")
    ax.set_ylabel("comm (ms)")
    ax.grid(axis="x", visible=False)
    gens = rows[0]["gens"]
    made = [finish(fig, run, outdir, "halo_comm", fmts,
                   f"Comunicação (comm_ms): halo overlap x sendrecv, N = {n}², {gens} gerações",
                   ax)]
    lines = [f"### Halo overlap x sendrecv, N = {n}²", "",
             "| P × T | comm overlap (ms) | comm sendrecv (ms) | compute overlap (ms) "
             "| compute sendrecv (ms) |", "| --- | ---: | ---: | ---: | ---: |"]
    for p, t in splits:
        o = next((r for r in rows if (r["procs"], r["threads"], r["halo"]) == (p, t, "overlap")), {})
        s = next((r for r in rows if (r["procs"], r["threads"], r["halo"]) == (p, t, "sendrecv")), {})
        lines.append(f"| {p}×{t} | {fmt_opt(o.get('comm_ms'))} | {fmt_opt(s.get('comm_ms'))} "
                     f"| {fmt_opt(o.get('compute_ms'))} | {fmt_opt(s.get('compute_ms'))} |")
    tables.append("\n".join(lines))
    return made


def fig_weak(run, outdir, fmts, tables):
    # T(1) = MPI 1x1; com vários nós não há 1x1 (P >= nós): usa a sequencial
    base = (run.one("weak", "mpi_omp", procs=1, threads=1) or run.one("weak", "seq"))
    if not base:
        return []
    base_name = "MPI 1×1" if base["version"] == "mpi_omp" else "sequencial"
    series, _ = split_series(run, "weak")
    fig, (ax,) = new_fig(1, width=9, height=4.8)
    cores = set()
    for name, rows in series.items():
        c = [r["procs"] * r["threads"] for r in rows]
        cores.update(c)
        y = [base["compute_ms"] / r["compute_ms"] for r in rows]
        ax.plot(c, y, **run.style(name))
        label_end(ax, c[-1], y[-1], f"{run.short(name)} {br(y[-1])}", STYLE[name]["color"])
    ax.margins(x=0.14)
    ax.axhline(1.0, color=AXIS, lw=1.2, label="ideal")
    ax.set_ylim(0, 1.25)
    ax.set_ylabel(f"eficiência fraca  T(1) / T(c)\nT(1) = {base_name}")
    cores_axis(ax, sorted(cores))
    made = [finish(fig, run, outdir, "weak_eficiencia", fmts,
                   f"Escalabilidade fraca: {base['w']} colunas × {base['h']} linhas por núcleo, "
                   f"{base['gens']} gerações", ax)]
    seq = run.one("weak", "seq")
    lines = [f"### Escalabilidade fraca ({base['w']} colunas, {base['h']} linhas por núcleo; "
             f"T(1) = {base_name})", "",
             "| P × T | grade | compute (ms) | desvio (ms) | eficiência fraca | comm (ms) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    if seq:
        lines.append(f"| seq | {seq['w']}×{seq['h']} | {f1(seq['compute_ms'])} "
                     f"| {f1(seq['compute_ms_sd'])} | — | — |")
    for r in sorted(run.rows("weak", "mpi_omp"), key=lambda r: (r["procs"] * r["threads"], r["procs"])):
        lines.append(f"| {r['procs']}×{r['threads']} | {r['w']}×{r['h']} | {f1(r['compute_ms'])} "
                     f"| {f1(r['compute_ms_sd'])} | {br(base['compute_ms'] / r['compute_ms'])} "
                     f"| {fmt_opt(r.get('comm_ms'))} |")
    tables.append("\n".join(lines))
    return made


SLOW_REL, SLOW_SD = 0.90, 0.03


def slow_baseline(run, suite):
    """{(N, gerações): fração mais lenta} onde a sequencial ficou lenta E instável.

    Lenta: vazão abaixo de SLOW_REL x a mediana da sequencial nas mesmas gerações.
    Instável: desvio acima de SLOW_SD x a mediana do tempo. As duas juntas separam uma
    anomalia (ex.: 8192², ACHADOS_HPC.md 11.5) de um tamanho só um pouco mais lento."""
    out = {}
    for g in sorted({r["gens"] for r in run.rows(suite, "seq")}):
        seqs = [r for r in run.rows(suite, "seq", gens=g) if r["w"] == r["h"]]
        if len(seqs) < 3:
            continue
        med = statistics.median(r["mcups"] for r in seqs)
        for r in seqs:
            if r["mcups"] < SLOW_REL * med and r["compute_ms_sd"] > SLOW_SD * r["compute_ms"]:
                out[(r["w"], g)] = (1 - r["mcups"] / med, r["compute_ms_sd"] / r["compute_ms"])
    return out


def fig_gpu(run, outdir, fmts, tables, transfer_version):
    rows = run.rows("gpu")
    if not rows:
        return []
    gens_list = sorted({r["gens"] for r in rows})
    versions = [v for v in ["seq"] + GPU_VERSIONS if any(r["version"] == v for r in rows)]
    made = []

    def series(v, g):
        return sorted(run.rows("gpu", v, gens=g), key=lambda r: r["w"])

    for kind in ("tempo", "mcups"):
        fig, axes = new_fig(len(gens_list), width=4.8)
        for ax, g in zip(axes, gens_list):
            for v in versions:
                s = series(v, g)
                if not s:
                    continue
                x = [r["w"] for r in s]
                if kind == "tempo":
                    y = [r["compute_ms"] for r in s]
                    ax.errorbar(x, y, yerr=[r["compute_ms_sd"] for r in s], capsize=3, **STYLE[v])
                else:
                    y = [r["mcups"] for r in s]
                    ax.plot(x, y, **STYLE[v])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            # tempo cobre 5 décadas: só potências de 10; MCUPS cobre 2: 1, 2, 5
            log_axis(ax, (1,) if kind == "tempo" else (1, 2, 5))
            ns = sorted({r["w"] for r in rows})
            ax.set_xticks(ns, [f"{n // 1024}K" if n >= 1024 else str(n) for n in ns])
            ax.minorticks_off()
            ax.set_xlabel("N (grade N × N)")
            ax.set_title(f"{g} gerações", color=INK2, fontsize=13)
            if "seq" in versions and not series("seq", g):
                # a legenda é comum aos painéis: dizer por que a sequencial falta neste
                ax.text(0.98, 0.03, f"sequencial não medida\ncom {g} gerações", ha="right",
                        va="bottom", transform=ax.transAxes, fontsize=10, color=INK2)
        axes[0].set_ylabel("compute (ms)" if kind == "tempo" else "MCUPS (milhões de células/s)")
        title = ("GPU: tempo de cálculo por tamanho de grade" if kind == "tempo"
                 else "GPU: vazão (MCUPS) — OpenMP-GPU x CUDA x sequencial")
        # a legenda vem do painel com mais séries
        lax = max(axes, key=lambda a: len(a.get_legend_handles_labels()[1]))
        made.append(finish(fig, run, outdir, f"gpu_{kind}", fmts, title, lax))

    # speedup: uma coluna por número de gerações em que a sequencial foi medida;
    # linha de cima só o cálculo, linha de baixo com h2d + d2h
    seq_gens = sorted({r["gens"] for r in run.rows("gpu", "seq")})
    if seq_gens:
        # largura mínima: com uma coluna só (perfil rapida) o título não caberia
        fig, grid = new_fig(len(seq_gens), width=max(4.8, 9.6 / len(seq_gens)), height=8.4,
                            sharey="row", nrows=2)
        for col, g in enumerate(seq_gens):
            seqs = {r["w"]: r for r in run.rows("gpu", "seq", gens=g)}
            ns = sorted(seqs)
            for row, with_tx in enumerate((False, True)):
                ax = grid[row][col]
                for v in GPU_VERSIONS:
                    s_ = [r for r in series(v, g) if r["w"] in seqs]
                    if not s_:
                        continue
                    x = [r["w"] for r in s_]
                    y = [seqs[r["w"]]["compute_ms"] /
                         (r["compute_ms"] +
                          (r.get("h2d_ms", 0) + r.get("d2h_ms", 0) if with_tx else 0))
                         for r in s_]
                    ax.plot(x, y, **STYLE[v])
                    label_end(ax, x[-1], y[-1], f"{SHORT[v]} {f1(y[-1])}×", STYLE[v]["color"])
                ax.axhline(1.0, color=AXIS, lw=1.2)
                ax.annotate("1× = sequencial", (0.01, 1.0), xycoords=("axes fraction", "data"),
                            xytext=(0, 4), textcoords="offset points", fontsize=10, color=INK2)
                ax.set_xscale("log", base=2)
                ax.set_xticks(ns, [f"{n // 1024}K" if n >= 1024 else str(n) for n in ns])
                ax.minorticks_off()
                ax.set_xlim(min(ns) / 1.3, max(ns) * 1.3)
                if row == 0:
                    ax.set_title(f"{g} gerações", color=INK2, fontsize=13)
                else:
                    ax.set_xlabel("N (grade N × N)")
        # eixo y comum a cada linha: limites só depois de todas as colunas plotadas (um
        # set_ylim no 1º painel desligaria o autoscale da linha inteira)
        for axrow in grid:
            top = max(max(l.get_ydata()) for a in axrow for l in a.get_lines()
                      if len(l.get_ydata()))
            axrow[0].set_ylim(0, top * 1.1)
        # baseline anômalo: faixa nas duas linhas, nota na de cima
        slow = slow_baseline(run, "gpu")
        for col, g in enumerate(seq_gens):
            for (n, gg), (frac, _sd) in slow.items():
                if gg != g:
                    continue
                for row in (0, 1):
                    grid[row][col].axvspan(n / 1.25, n * 1.25, color=GRID, alpha=0.7, lw=0,
                                           zorder=0)
                grid[0][col].text(n, 0.03, f"sequencial\n{100 * frac:.0f}% mais lenta\nneste N",
                                  transform=grid[0][col].get_xaxis_transform(), ha="center",
                                  va="bottom", fontsize=9, color=INK2)
        grid[0][0].set_ylabel("speedup: só cálculo")
        grid[1][0].set_ylabel("speedup: com h2d + d2h")
        lax = max((a for r in grid for a in r), key=lambda a: len(a.get_legend_handles_labels()[1]))
        made.append(finish(fig, run, outdir, "gpu_speedup", fmts,
                           "GPU: speedup sobre a sequencial, por número de gerações", lax))

    # fração do tempo em transferência
    tv = transfer_version if any(r["version"] == transfer_version for r in rows) else None
    if tv:
        fig, axes = new_fig(len(gens_list), width=4.8)
        for ax, g in zip(axes, gens_list):
            s = series(tv, g)
            x = range(len(s))
            bottom = [0.0] * len(s)
            for part in ("h2d", "compute", "d2h"):
                vals = []
                for r in s:
                    tot = r.get("h2d_ms", 0) + r["compute_ms"] + r.get("d2h_ms", 0)
                    vals.append(100 * r.get(f"{part}_ms", 0) / tot)
                ax.bar(x, vals, bottom=bottom, width=0.6, edgecolor=SURFACE, linewidth=1.5,
                       **STYLE[part])
                bottom = [b + v for b, v in zip(bottom, vals)]
            ax.set_xticks(list(x), [f"{r['w'] // 1024}K" if r["w"] >= 1024 else str(r["w"])
                                    for r in s])
            ax.set_xlabel("N")
            ax.set_ylim(0, 100)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{g} gerações", color=INK2, fontsize=13)
        axes[0].set_ylabel("% de h2d + cálculo + d2h")
        made.append(finish(fig, run, outdir, "gpu_transferencia", fmts,
                           f"GPU ({STYLE[tv]['label']}): quanto do tempo é transferência",
                           axes[0]))

    for g in gens_list:
        seqs = {r["w"]: r for r in run.rows("gpu", "seq", gens=g)}
        lines = [f"### GPU, {g} gerações", "",
                 "| N | versão | h2d (ms) | compute (ms) | desvio (ms) | d2h (ms) | MCUPS "
                 "| speedup (cálculo) | speedup (com transferências) |",
                 "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n in sorted({r["w"] for r in rows if r["gens"] == g}):
            for v in versions:
                r = run.one("gpu", v, w=n, h=n, gens=g)
                if not r:
                    continue
                sq = seqs.get(n)
                tx = r["compute_ms"] + r.get("h2d_ms", 0) + r.get("d2h_ms", 0)
                s1 = br(sq["compute_ms"] / r["compute_ms"]) if sq else "—"
                s2 = br(sq["compute_ms"] / tx) if sq else "—"
                lines.append(f"| {n} | {STYLE[v]['label']} | {f1(r.get('h2d_ms', 0))} "
                             f"| {f1(r['compute_ms'])} | {f1(r['compute_ms_sd'])} "
                             f"| {f1(r.get('d2h_ms', 0))} | {r['mcups']:.0f} | {s1} | {s2} |")
        for (n, gg), (frac, sd) in sorted(slow_baseline(run, "gpu").items()):
            if gg == g:
                lines += ["", f"**Baseline anômalo em {n}²:** a sequencial ficou "
                          f"{100 * frac:.0f}% mais lenta que a mediana dela (desvio de "
                          f"{100 * sd:.0f}%); os speedups desse tamanho ficam inflados."]
        tables.append("\n".join(lines))
    return made


def seq_speedups(run, version, g):
    """{N: speedup sobre a sequencial} da suíte gpu, só onde a sequencial foi medida."""
    seqs = {r["w"]: r["compute_ms"] for r in run.rows("gpu", "seq", gens=g)}
    return {r["w"]: seqs[r["w"]] / r["compute_ms"]
            for r in run.rows("gpu", version, gens=g) if r["w"] in seqs}


def fig_omp_before_after(run, before, outdir, fmts, tables, labels):
    """Speedup do OpenMP-GPU em duas rodadas (antes e depois de uma mudança)."""
    gens = sorted({r["gens"] for r in run.rows("gpu", "seq")}
                  & {r["gens"] for r in before.rows("gpu", "seq")})
    gens = [g for g in gens if seq_speedups(run, "omp_gpu", g)
            and seq_speedups(before, "omp_gpu", g)]
    if not gens:
        print("aviso: --antes sem OpenMP-GPU e sequencial nas mesmas gerações nas duas "
              "rodadas; gpu_omp_antes_depois pulada", file=sys.stderr)
        return []
    lab_before, lab_after = labels
    fig, axes = new_fig(len(gens), width=4.8)
    lines = ["### OpenMP-GPU: antes × depois", "",
             f"Antes: `{before.dir.name}`. Depois: `{run.dir.name}`. Speedup sobre a sequencial "
             "da mesma rodada (só cálculo).", "",
             "| N | gerações | antes | depois | ganho (antes / depois, em tempo) | CUDA basic |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ax, g in zip(axes, gens):
        a, b = seq_speedups(before, "omp_gpu", g), seq_speedups(run, "omp_gpu", g)
        c = seq_speedups(run, "cuda_basic", g)
        ns = sorted(set(a) & set(b))
        for sp, lab, ls, fill in ((a, lab_before, "--", SURFACE), (b, lab_after, "-", SLOT[2])):
            y = [sp[n] for n in ns]
            ax.plot(ns, y, color=SLOT[2], marker="^", ls=ls, mfc=fill, mec=SLOT[2],
                    label=f"OpenMP-GPU: {lab}")
            label_end(ax, ns[-1], y[-1], f"{f1(y[-1])}×", INK)
        if c:
            cn = sorted(n for n in c if n in ns)
            ax.plot(cn, [c[n] for n in cn], color=SLOT[0], marker="o", lw=1.5, alpha=0.8,
                    label="CUDA basic (referência)")
        ax.axhline(1.0, color=AXIS, lw=1.2)
        ax.annotate("1× = sequencial", (0.01, 1.0), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", fontsize=10, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        log_axis(ax, (1, 2, 5))
        ax.set_xticks(ns, [f"{n // 1024}K" if n >= 1024 else str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlim(min(ns) / 1.3, max(ns) * 1.3)
        ax.set_xlabel("N (grade N × N)")
        ax.set_title(f"{g} gerações", color=INK2, fontsize=13)
        for n in ns:
            lines.append(f"| {n} | {g} | {br(a[n])} | {br(b[n])} | {f1(b[n] / a[n])}× "
                         f"| {br(c[n]) if n in c else '—'} |")
    axes[0].set_ylabel("speedup sobre a sequencial (log)")
    src = f"Fontes: antes {before.dir.name} · depois {run.dir.name} · " \
          f"{(run.meta.get('gpu') or '').split(',')[0]}"
    made = [finish(fig, run, outdir, "gpu_omp_antes_depois", fmts,
                   "OpenMP-GPU: speedup antes × depois", axes[0], source=src)]
    tables.append("\n".join(lines))
    return made


def fig_cpu_gpu(run, cpu, outdir, fmts, tables):
    """Vazão no mesmo problema: CPU (sequencial e o maior P×T) contra as versões de GPU."""
    common = []
    for r in cpu.rows("strong", "seq"):
        n, g = r["w"], r["gens"]
        if any(run.one("gpu", v, w=n, h=n, gens=g) for v in GPU_VERSIONS):
            common.append((n, g))
    if not common:
        print("aviso: --cpu sem N e gerações em comum entre a suíte strong e a gpu; "
              "cpu_x_gpu pulada", file=sys.stderr)
        return []
    common.sort()
    ncores = max(r["procs"] * r["threads"] for r in cpu.rows("strong", "mpi_omp"))
    cpu_name = cpu.meta.get("cpu", "CPU")
    gpu_name = (run.meta.get("gpu") or "GPU").split(",")[0]
    fig, axes = new_fig(len(common), width=5.6, height=5.2, sharey=False)
    lines = ["### CPU × GPU no mesmo problema", "",
             f"CPU: `{cpu.dir.name}` ({cpu_name}). GPU: `{run.dir.name}` ({gpu_name}). Só "
             "cálculo; speedup sobre a sequencial da rodada de CPU.", "",
             "| N | gerações | versão | compute (ms) | bilhões de células/s | speedup |",
             "| ---: | ---: | --- | ---: | ---: | ---: |"]
    for ax, (n, g) in zip(axes, common):
        seq = cpu.one("strong", "seq", w=n, h=n, gens=g)
        par = min((r for r in cpu.rows("strong", "mpi_omp", w=n, h=n, gens=g)
                   if r["procs"] * r["threads"] == ncores), key=lambda r: r["compute_ms"],
                  default=None)
        bars = [("Sequencial\n(1 núcleo)", seq, INK2)]
        if par:
            bars.append((f"MPI + OpenMP\n({ncores} núcleos,\n{par['procs']}×{par['threads']})",
                         par, INK))
        for v in GPU_VERSIONS:
            r = run.one("gpu", v, w=n, h=n, gens=g)
            if r:
                bars.append((STYLE[v]["label"].replace(" ", "\n", 1), r, STYLE[v]["color"]))
        vals = [n * n * g / r["compute_ms"] / 1e6 for _, r, _ in bars]
        x = range(len(bars))
        ax.bar(x, vals, width=0.65, color=[c for _, _, c in bars], edgecolor=SURFACE,
               linewidth=1.5)
        for i, v in zip(x, vals):
            ax.annotate(f1(v), (i, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(list(x), [lab for lab, _, _ in bars], fontsize=10)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"N = {n}², {g} gerações", color=INK2, fontsize=13)
        for (lab, r, _), v in zip(bars, vals):
            lines.append(f"| {n} | {g} | {lab.replace(chr(10), ' ')} | {f1(r['compute_ms'])} "
                         f"| {f1(v)} | {br(seq['compute_ms'] / r['compute_ms'])} |")
    axes[0].set_ylabel("bilhões de células/s")
    src = (f"Fontes: CPU {cpu.dir.name} · {cpu_name} · {ncores} núcleos  |  "
           f"GPU {run.dir.name} · {gpu_name}")
    made = [finish(fig, run, outdir, "cpu_x_gpu", fmts,
                   f"CPU ({ncores} núcleos) × GPU: vazão no mesmo problema (só cálculo)",
                   source=src)]
    tables.append("\n".join(lines))
    return made


def best_by_cores(run, n):
    """{núcleos: linha com o menor compute_ms} da suíte strong em N (qualquer divisão e halo)."""
    best = {}
    for r in run.rows("strong", "mpi_omp", w=n, h=n):
        c = r["procs"] * r["threads"]
        if c not in best or r["compute_ms"] < best[c]["compute_ms"]:
            best[c] = r
    return best


def fig_nodes(run, one, outdir, fmts, tables):
    """Melhor divisão por número de núcleos: rodada de 1 nó × esta (K nós).

    Base comum: a sequencial da rodada de 1 nó. Cada rodada pode cair em nós de velocidade
    diferente (no NPAD a sequencial variou 17% entre nós da amd-512); dividir cada uma pela
    sua própria sequencial misturaria essa diferença com o efeito de usar mais nós."""
    sizes = sorted({r["w"] for r in run.rows("strong", "seq")}
                   & {r["w"] for r in one.rows("strong", "seq")})
    if not sizes or run.nodes == one.nodes:
        print("aviso: --um-no sem N em comum na suíte strong, ou com o mesmo número de nós; "
              "strong_nos pulada", file=sys.stderr)
        return []
    from matplotlib.ticker import NullLocator
    k = run.nodes
    fig, axes = new_fig(len(sizes), width=4.8)
    lines = [f"### Melhor divisão por número de núcleos: {one.nodes} nó × {k} nós", "",
             f"{one.nodes} nó: `{one.dir.name}`. {k} nós: `{run.dir.name}`. Speedup das duas "
             f"sobre a **mesma** base, a sequencial da rodada de {one.nodes} nó; a última coluna "
             f"compara tempos (> 1: {k} nós mais rápido).", ""]
    allc = set()
    for ax, n in zip(axes, sizes):
        s1, sk = one.one("strong", "seq", w=n, h=n), run.one("strong", "seq", w=n, h=n)
        base = s1["compute_ms"]
        b1, bk = best_by_cores(one, n), best_by_cores(run, n)
        for b, lab, color, marker in ((b1, f"{one.nodes} nó", SLOT[0], "o"),
                                      (bk, f"{k} nós", SLOT[1], "s")):
            cs = sorted(b)
            y = [base / b[c]["compute_ms"] for c in cs]
            allc.update(cs)
            ax.plot(cs, y, color=color, marker=marker, label=lab)
            label_end(ax, cs[-1], y[-1], f"{lab} {f1(y[-1])}", color)
        cs = sorted(allc)
        ax.plot(cs, cs, color=AXIS, lw=1.2, label="ideal")
        cores_axis(ax, cs)
        ax.set_yscale("log", base=2)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticks(cs, [str(c) for c in cs])
        ax.set_ylim(0.8, max(cs) * 1.3)
        ax.margins(x=0.16)
        ax.set_title(f"N = {n}²", color=INK2, fontsize=13)
        lines += [f"N = {n}²: sequencial {f1(base)} ms ({one.nodes} nó) e {f1(sk['compute_ms'])} ms "
                  f"(nó da rodada de {k} nós).", "",
                  f"| núcleos | {one.nodes} nó: melhor | ms | speedup | {k} nós: melhor | ms "
                  f"| speedup | T({one.nodes} nó) / T({k} nós) |",
                  "| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |"]
        for c in sorted(set(b1) | set(bk)):
            def cell(b):
                if c not in b:
                    return "—", "—", "—", None
                r = b[c]
                return (f"{r['procs']}×{r['threads']} {r['halo']}".strip(), f1(r["compute_ms"]),
                        br(base / r["compute_ms"]), r["compute_ms"])
            d1, t1, v1, x1 = cell(b1)
            dk, tk, vk, xk = cell(bk)
            ratio = br(x1 / xk) if x1 and xk else "—"
            lines.append(f"| {c} | {d1} | {t1} | {v1} | {dk} | {tk} | {vk} | {ratio} |")
        lines.append("")
    axes[0].set_ylabel(f"speedup sobre a sequencial ({one.nodes} nó)")
    for ax in axes[1:]:
        ax.set_ylabel("")
    src = (f"Fontes: {one.nodes} nó {one.dir.name} · {k} nós {run.dir.name} · "
           f"{run.meta.get('cpu', '?')}")
    made = [finish(fig, run, outdir, "strong_nos", fmts,
                   f"Escalabilidade forte: melhor divisão P×T, {one.nodes} nó × {k} nós",
                   axes[0], source=src)]
    tables.append("\n".join(lines).rstrip())
    return made


def br(x):
    """Número com vírgula decimal (slides em português)."""
    return f"{x:.2f}".replace(".", ",")


def f1(x):
    return f"{x:.1f}".replace(".", ",")


def fmt_opt(x):
    return "—" if x is None else f1(x)


def latest_run():
    # perfil teste (e o antigo _quick) não serve para os slides: nunca é o padrão
    runs = sorted(d for d in RESULTS.glob("*_*") if d.is_dir()
                  and not d.name.endswith(("_quick", "_teste")) and (d / "raw.csv").exists())
    return runs[-1] if runs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("rundir", nargs="?", type=Path,
                    help="pasta de uma rodada (padrão: a mais recente que não seja do perfil teste)")
    ap.add_argument("-o", "--outdir", type=Path, help="padrão: RUNDIR/figuras")
    ap.add_argument("--format", nargs="+", default=["png"], choices=["png", "svg", "pdf"])
    ap.add_argument("--transfer-version", default="cuda_basic", choices=GPU_VERSIONS,
                    help="versão do gráfico de transferência (padrão cuda_basic)")
    ap.add_argument("--antes", type=Path, metavar="RODADA",
                    help="outra rodada de GPU: gera gpu_omp_antes_depois (OpenMP-GPU antes × "
                         "depois de uma mudança; RUNDIR é o depois)")
    ap.add_argument("--rotulos", nargs=2, default=["antes", "depois"], metavar=("ANTES", "DEPOIS"),
                    help="nomes das duas rodadas na legenda do gpu_omp_antes_depois")
    ap.add_argument("--um-no", type=Path, metavar="RODADA",
                    help="rodada de CPU com outro número de nós (ex.: 1): gera strong_nos, o melhor "
                         "speedup por número de núcleos nas duas")
    ap.add_argument("--cpu", type=Path, metavar="RODADA",
                    help="rodada com a suíte strong: gera cpu_x_gpu (vazão da CPU com o maior "
                         "número de núcleos contra a GPU, nos N em comum)")
    args = ap.parse_args()

    rundir = args.rundir or latest_run()
    if not rundir or not (rundir / "raw.csv").exists():
        print("Nenhuma rodada encontrada (rode make experiments, ou passe a pasta).",
              file=sys.stderr)
        return 2
    run = Run(rundir)
    if not run.stats:
        print(f"{rundir}/raw.csv sem execuções válidas.", file=sys.stderr)
        return 1
    outdir = args.outdir or rundir / "figuras"
    outdir.mkdir(parents=True, exist_ok=True)

    tables, made = [], []
    made += fig_strong(run, outdir, args.format, tables)
    made += fig_halo(run, outdir, args.format, tables)
    made += fig_weak(run, outdir, args.format, tables)
    made += fig_gpu(run, outdir, args.format, tables, args.transfer_version)
    for opt in ("antes", "cpu", "um_no"):
        other = getattr(args, opt)
        if other and not (other / "raw.csv").exists():
            print(f"--{opt.replace('_', '-')}: {other}/raw.csv não existe", file=sys.stderr)
            return 2
    if args.antes:
        made += fig_omp_before_after(run, Run(args.antes), outdir, args.format, tables,
                                     args.rotulos)
    if args.cpu:
        made += fig_cpu_gpu(run, Run(args.cpu), outdir, args.format, tables)
    if args.um_no:
        made += fig_nodes(run, Run(args.um_no), outdir, args.format, tables)

    m = run.meta
    head = [f"# Resultados — {rundir.name}", "",
            f"- Máquina: {m.get('cpu', '?')}, {m.get('physical_cores_allowed', '?')} núcleos "
            f"físicos; GPU: {m.get('gpu') or '—'}",
            f"- Commit: `{(m.get('commit') or '?')[:12]}`"
            + {True: " (com mudanças não commitadas)",
               None: " (sem registro de mudanças não commitadas)"}.get(m.get("dirty"), ""),
            f"- Data: {m.get('date', '?')}; {(m.get('args') or {}).get('runs', '?')} medidas por "
            "configuração (mediana; desvio padrão amostral)",
            "- `compute` exclui I/O; speedup = T_seq / T, eficiência = speedup / (P × T)"]
    if run.bad:
        head.append(f"- **{run.bad} execução(ões) com checksum diferente da sequencial "
                    "foram descartadas**")
    (outdir / "tabelas.md").write_text("\n".join(head) + "\n\n" + "\n\n".join(tables) + "\n")

    skipped = {"strong", "weak", "gpu"} - {r[0] for r in run.stats}
    for s in sorted(skipped):
        print(f"aviso: suíte {s} ausente nesta rodada; figuras dela puladas", file=sys.stderr)
    print(f"{len(made)} figuras e tabelas.md em {outdir}")
    for name in made:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
