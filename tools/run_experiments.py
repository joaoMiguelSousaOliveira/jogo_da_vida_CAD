#!/usr/bin/env python3
"""
Matriz de experimentos do Jogo da Vida (PR 5): um comando, um CSV pronto para análise.

    python3 tools/run_experiments.py --profile slides      # a rodada dos slides (NPAD)
    python3 tools/run_experiments.py                       # perfil completa: a matriz inteira
    python3 tools/run_experiments.py --profile rapida      # minutos, para conferir mudanças
    python3 tools/run_experiments.py --profile teste       # segundos (= --quick)
    python3 tools/run_experiments.py --suite strong weak   # só CPU
    python3 tools/run_experiments.py --suite gpu --versions cuda_tiled omp_gpu
    python3 tools/run_experiments.py --dry-run             # só lista o que rodaria
    make experiments EXP_ARGS="--suite gpu"

Perfis (--profile; qualquer opção explícita vale por cima do perfil)
  teste     N = 256/512, 10 gerações, 2 medidas: testa o script e os gráficos. Segundos.
  rapida    strong 4096 e 8192; weak 4096 colunas x 1024 linhas por núcleo; GPU até 8192
            com 10/100/1000 gerações, mas a sequencial só em 100; 3 medidas. Minutos.
  slides    A DOS SLIDES (NPAD): a completa sem o strong 8192² e sem as 1000 gerações da
            GPU, com a sequencial em todos os tamanhos (até 32768²). ~1/3 do tempo da
            completa, sem perder nenhuma comparação da apresentação.
  completa  a matriz inteira do plano (padrões abaixo), com a sequencial da GPU em TODOS
            os tamanhos e gerações, inclusive 32768² x 1000. Para quando o time precisar
            dos pontos que o slides corta.

Suítes
  strong  escalabilidade forte na CPU: N fixo (--strong-sizes), gerações fixas, todas as
          divisões P x T de cada contagem de núcleos (--cores; padrão: 1, 2, 4, ... até
          o número de núcleos FÍSICOS disponíveis), mais a sequencial como baseline.
          Com P > 1 roda os dois modos de halo (--halo), para medir a sobreposição.
  weak    escalabilidade fraca na CPU: largura fixa (--weak-width) e altura =
          --weak-rows x (P*T), ou seja, trabalho por núcleo constante. Para cada contagem
          c roda MPI puro (c x 1) e OpenMP puro (1 x c), mais a sequencial com c = 1.
  gpu     N de --gpu-sizes, gerações de --gpu-gens, versões cuda_basic, cuda_tiled e
          omp_gpu; a sequencial (baseline do speedup) é medida em todas as gerações de
          --gpu-gens, inclusive as maiores (--gpu-seq-gens restringe, para rodadas rápidas).

Cada configuração: --warmup execuções descartadas e --runs medidas. Toda execução:
  - tem o checksum conferido contra o da life_seq na mesma entrada (pelo sha256) e
    gerações (rodada uma vez e guardada em results/experimentos/ref_checksums.json). Se o checksum não bate, a
    linha vai para o CSV bruto com checksum_ok=0, fica fora do resumo e o script termina
    com código 1;
  - tem a linha TIMING validada (tools/timing_lib.py) e conferida contra o pedido:
    version, w, h, gens, procs e threads iguais aos esperados (nada de fallback silencioso:
    um mpirun que subiu 1 rank, ou um OpenMP que caiu na CPU, vira erro).

Afinidade fixa e registrada: OMP_PROC_BIND=close, OMP_PLACES=cores; o MPI é lançado por
--mpi-launch (padrão Open MPI, cada rank preso a T núcleos); processos de um só rank
(seq, CUDA, OpenMP-GPU) presos ao primeiro núcleo disponível com taskset.

Saída em results/experimentos/<data>_<máquina>/:
  raw.csv      uma linha por execução medida (inclusive as que falharam no checksum)
  summary.csv  por configuração: mediana, desvio e mínimo de compute_ms, medianas dos
               demais tempos e MCUPS (só execuções válidas)
  meta.json    máquina, CPU, núcleos, GPU, driver, compiladores e comandos de build,
               MPI, hash do commit, entradas (com sha256) e argumentos
  log.txt      o que foi rodado, na ordem, com o comando exato
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from timing_lib import TimingError, mcups, parse_timing  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin"
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "experimentos"

DENSITY = 0.35
SEED = 42

GPU_VERSIONS = ["cuda_basic", "cuda_tiled", "omp_gpu"]
# Variáveis que mudam o comportamento dos simuladores: o script define as suas e
# remove as herdadas, para um job script não alterar o experimento sem aparecer no CSV.
SCRUB_ENV = ["LIFE_REDUCE_EVERY", "LIFE_HALO", "LIFE_VARIANT", "OMP_NUM_THREADS",
             "OMP_PROC_BIND", "OMP_PLACES", "OMP_TARGET_OFFLOAD", "OMP_DYNAMIC"]

# Perfis de rodada (--profile). "completa" é o padrão do argparse acima; os outros só
# trocam padrões, e qualquer opção passada explicitamente vale por cima.
PROFILES = {
    # segundos: testa o script e a cadeia até os gráficos; números sem valor
    "teste": dict(runs=2, warmup=1, cores=[1, 2, 4], strong_sizes=[256], strong_gens=10,
                  weak_width=256, weak_rows=64, weak_gens=10,
                  gpu_sizes=[256, 512], gpu_gens=[10]),
    # minutos: mesmas suítes em tamanhos menores, sequencial da GPU só em 100 gerações;
    # para conferir uma mudança ou ensaiar a apresentação, não para os slides
    "rapida": dict(runs=3, warmup=1, strong_sizes=[4096, 8192], weak_width=4096,
                   weak_rows=1024, gpu_sizes=[1024, 2048, 4096, 8192], gpu_seq_gens=[100]),
    # A RODADA DOS SLIDES (NPAD): a completa sem o que pouco acrescenta e custa caro.
    # - strong sem 8192²: 4096² (pouco trabalho por rank: a comunicação domina) e 16384²
    #   (o caso que escala) já contam a história; 8192² fica no meio.
    # - GPU sem 1000 gerações: compute_ms exclui transferências, então com 100 gerações o
    #   speedup já está em regime; 1000 só multiplica tempos por 10, e a sequencial (baseline
    #   e referência do checksum) em 32768² x 1000 sozinha leva ~20 min.
    # Mantém: todos os tamanhos da GPU com a sequencial, todas as divisões P x T, os dois
    # halos, o weak inteiro e 5 medidas.
    "slides": dict(strong_sizes=[4096, 16384], gpu_gens=[10, 100]),
    # a matriz inteira do plano, com a sequencial em TODOS os tamanhos e gerações da GPU
    # (inclusive 32768² com 1000 gerações); para quando o time precisar desses pontos
    "completa": {},
}

RAW_COLS = ["suite", "version", "halo", "w", "h", "gens", "gens_run", "procs", "threads",
            "rep", "read_ms", "h2d_ms", "compute_ms", "d2h_ms", "write_ms", "total_ms",
            "comm_ms", "mcups", "checksum", "checksum_ref", "checksum_ok"]
SUM_COLS = ["suite", "version", "halo", "w", "h", "gens", "procs", "threads", "runs",
            "compute_ms_median", "compute_ms_stdev", "compute_ms_min",
            "read_ms_median", "h2d_ms_median", "d2h_ms_median", "write_ms_median",
            "total_ms_median", "comm_ms_median", "mcups_median"]


class RunError(RuntimeError):
    pass


# --------------------------------------------------------------------------- máquina

def physical_cores():
    """Núcleos físicos entre as CPUs que este processo pode usar (cpuset do job)."""
    cpus = sorted(os.sched_getaffinity(0))
    cores = set()
    for c in cpus:
        topo = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        try:
            cores.add(((topo / "physical_package_id").read_text().strip(),
                       (topo / "core_id").read_text().strip()))
        except OSError:
            cores.add(("?", str(c)))
    return len(cores), cpus


def cmd_out(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_info():
    """(commit, dirty). Sem `git` (nós de computação do NPAD), o job exporta EXP_COMMIT e
    EXP_DIRTY, lidos do repositório no nó de login; dirty fica None se ninguém souber."""
    commit = cmd_out(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    status = cmd_out(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    if commit and len(commit) == 40 and status is not None:
        return commit, bool(status)
    dirty = {"1": True, "0": False}.get(os.environ.get("EXP_DIRTY", ""))
    return os.environ.get("EXP_COMMIT") or None, dirty


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def machine_meta(args, ncores, cpus, inputs, mpi_launch):
    cpu = platform.processor() or "?"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    commit, dirty = git_info()
    first = lambda s: s.splitlines()[0] if s else None  # noqa: E731
    last = lambda s: s.splitlines()[-1] if s else None  # noqa: E731
    return {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "kernel": platform.release(),
        "cpu": cpu,
        "logical_cpus_allowed": len(cpus),
        "physical_cores_allowed": ncores,
        "nodes": args.nodes,
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "mem_total_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "gpu": cmd_out(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                        "--format=csv,noheader"]),
        "nvcc": last(cmd_out(["nvcc", "--version"])),
        "gcc": first(cmd_out(["gcc", "--version"])),
        "gcc_offload": first(cmd_out([os.environ.get("OMPGPU_CC", "gcc-15"), "--version"])),
        "mpicc": cmd_out([os.environ.get("MPICC", "mpicc"), "--showme"]),
        "mpirun": first(cmd_out([shlex.split(mpi_launch)[0], "--version"])),
        "mpi_launch": mpi_launch,
        # Comandos de compilação que o make usa com as variáveis do ambiente atual
        # (make -n -B não compila nada). Quem compilou com outras variáveis (ex.:
        # OMPGPU_CC=gcc-15) deve exportá-las antes de rodar, para o registro bater.
        "build_make_n": cmd_out(["make", "-C", str(ROOT), "--no-print-directory", "-n", "-B",
                          "bin/life_seq", "bin/life_mpi_omp", "bin/life_omp_gpu",
                          "bin/life_cuda"]),
        "commit": commit,
        "dirty": dirty,
        "density": DENSITY,
        "seed": SEED,
        "inputs": inputs,
        "affinity": {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores",
                     "single_process_pin": pin_prefix()},
        "args": vars(args),
    }


# --------------------------------------------------------------------------- execução

def pin_prefix():
    """Prende processos de um só rank ao primeiro núcleo disponível (o cpuset do job)."""
    if not shutil.which("taskset"):
        return []
    return ["taskset", "-c", str(min(os.sched_getaffinity(0)))]


def base_env():
    env = {k: v for k, v in os.environ.items() if k not in SCRUB_ENV}
    env.update(OMP_PROC_BIND="close", OMP_PLACES="cores")
    return env


def soup(w, h):
    """Sopa padrão (densidade 0,35, semente 42); gera se não existir."""
    f = DATA / (f"soup_{w}.bin" if w == h else f"soup_{w}x{h}.bin")
    if not f.exists():
        DATA.mkdir(exist_ok=True)
        # Gera num temporário e renomeia (atômico): dois jobs que compartilham data/ nunca
        # leem um arquivo pela metade. Se os dois gerarem, o conteúdo é idêntico.
        tmp = f.with_name(f"{f.name}.tmp{os.getpid()}")
        try:
            subprocess.run([str(BIN / "gen_soup"), "-n", str(w), "-H", str(h), "-d",
                            str(DENSITY), "-s", str(SEED), "-o", str(tmp)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(tmp, f)
        finally:
            tmp.unlink(missing_ok=True)
    return f


class Runner:
    def __init__(self, args, bins, outdir):
        self.args = args
        self.bins = bins
        self.mpi_launch = args.mpi_launch
        self.nodes = args.nodes
        self.pin = pin_prefix()
        self.ref_path = args.ref_cache
        try:
            self.refs = json.loads(self.ref_path.read_text())
        except (OSError, ValueError):
            self.refs = {}
        self.log = open(outdir / "log.txt", "w")
        self.raw_f = open(outdir / "raw.csv", "w", newline="")
        self.raw = csv.DictWriter(self.raw_f, RAW_COLS)
        self.raw.writeheader()
        self.sha = {}              # nome da entrada -> sha256
        self.groups = {}           # chave da configuração -> lista de linhas válidas
        self.problems = []

    def say(self, msg):
        print(msg, flush=True)
        self.log.write(msg + "\n")
        self.log.flush()

    def command(self, version, inp, gens, procs, threads, halo):
        exe = str(self.bins[version])
        env = base_env()
        args = [str(inp), "/dev/null", str(gens)]
        if version == "mpi_omp":
            env["OMP_NUM_THREADS"] = str(threads)
            env["LIFE_HALO"] = halo
            launch = self.mpi_launch.format(procs=procs, threads=threads,
                                            ppn=procs // self.nodes, nodes=self.nodes)
            return shlex.split(launch) + [exe] + args, env
        env["OMP_NUM_THREADS"] = "1"
        if version == "omp_gpu":
            env["OMP_TARGET_OFFLOAD"] = "MANDATORY"
        if version.startswith("cuda_"):
            args.append(version.split("_", 1)[1])
        return self.pin + [exe] + args, env

    def run_once(self, version, inp, w, h, gens, procs=1, threads=1, halo=""):
        cmd, env = self.command(version, inp, gens, procs, threads, halo)
        # Sessão própria: no timeout, mata o grupo inteiro (mpirun e os ranks), não só
        # o lançador, para nenhum rank órfão continuar ocupando núcleos.
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
        try:
            stdout, stderr = p.communicate(timeout=self.args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            raise RunError(f"passou de {self.args.timeout} s")
        if p.returncode != 0:
            raise RunError(f"código {p.returncode}: {stderr.strip()[-300:]}")
        out = stdout.split()
        if len(out) != 2 or out[0] != "checksum":
            raise RunError(f"stdout inesperado: {stdout.strip()[:200]!r}")
        try:
            t = parse_timing(stderr)
        except TimingError as e:
            raise RunError(f"TIMING inválido: {e}")
        want = {"version": version, "w": w, "h": h, "gens": gens,
                "procs": procs, "threads": threads}
        bad = [f"{k}={t[k]} (esperado {v})" for k, v in want.items() if t[k] != v]
        if version == "mpi_omp" and t.get("halo") != halo:
            bad.append(f"halo={t.get('halo')} (esperado {halo})")
        if bad:
            raise RunError("TIMING não confere com o pedido: " + ", ".join(bad))
        return t, out[1], cmd

    def reference(self, inp, w, h, gens):
        # Chave pelo conteúdo da entrada: um data/soup_N.bin antigo, gerado com outra
        # semente ou densidade, não herda a referência de outro arquivo.
        key = f"{w}x{h}_{self.sha[inp.name][:16]}_g{gens}"
        if key not in self.refs:
            self.say(f"  referência: life_seq {w}x{h} gens={gens}")
            _, cks, _ = self.run_once("seq", inp, w, h, gens)
            self.refs[key] = cks
            self.save_refs()
        return self.refs[key]

    def save_refs(self):
        """Grava o cache juntando o que outro job tenha gravado (temporário + rename)."""
        try:
            self.refs = {**json.loads(self.ref_path.read_text()), **self.refs}
        except (OSError, ValueError):
            pass
        tmp = self.ref_path.with_name(f"{self.ref_path.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.refs, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, self.ref_path)

    def config(self, suite, version, w, h, gens, procs=1, threads=1, halo=""):
        inp = soup(w, h)
        label = (f"[{suite}] {version}{'/' + halo if halo else ''} {w}x{h} gens={gens}"
                 f" P={procs} T={threads}")
        try:
            ref = self.reference(inp, w, h, gens)
            for _ in range(self.args.warmup):
                self.run_once(version, inp, w, h, gens, procs, threads, halo)
            meds = []
            for rep in range(self.args.runs):
                t, cks, cmd = self.run_once(version, inp, w, h, gens, procs, threads, halo)
                if rep == 0:
                    self.log.write("    $ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
                ok = cks == ref
                row = {k: t.get(k, "") for k in RAW_COLS if k in t}
                row.update(suite=suite, halo=halo, rep=rep, mcups=f"{mcups(t):.3f}",
                           comm_ms=t.get("comm_ms", ""), checksum=cks, checksum_ref=ref,
                           checksum_ok=int(ok))
                self.raw.writerow(row)
                self.raw_f.flush()
                if ok:
                    key = (suite, version, halo, w, h, gens, procs, threads)
                    self.groups.setdefault(key, []).append(t)
                    meds.append(t["compute_ms"])
                else:
                    self.problems.append(f"{label} rep={rep}: checksum {cks} != {ref}")
            if meds:
                self.say(f"{label}: compute_ms mediana={statistics.median(meds):.3f}"
                         f" ({len(meds)}/{self.args.runs} válidas)")
            if len(meds) < self.args.runs:
                self.say(f"{label}: CHECKSUM DIFERENTE da sequencial em "
                         f"{self.args.runs - len(meds)} execução(ões)")
        except RunError as e:
            self.problems.append(f"{label}: {e}")
            self.say(f"{label}: FALHOU: {e}")

    def write_summary(self, path):
        def med(ts, k):
            vals = [t[k] for t in ts if isinstance(t.get(k), float)]
            return f"{statistics.median(vals):.6f}" if vals else ""
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, SUM_COLS)
            wr.writeheader()
            for key, ts in self.groups.items():
                suite, version, halo, w, h, gens, procs, threads = key
                c = [t["compute_ms"] for t in ts]
                wr.writerow({
                    "suite": suite, "version": version, "halo": halo, "w": w, "h": h,
                    "gens": gens, "procs": procs, "threads": threads, "runs": len(ts),
                    "compute_ms_median": f"{statistics.median(c):.6f}",
                    "compute_ms_stdev": f"{statistics.stdev(c):.6f}" if len(c) > 1 else "0",
                    "compute_ms_min": f"{min(c):.6f}",
                    "read_ms_median": med(ts, "read_ms"), "h2d_ms_median": med(ts, "h2d_ms"),
                    "d2h_ms_median": med(ts, "d2h_ms"), "write_ms_median": med(ts, "write_ms"),
                    "total_ms_median": med(ts, "total_ms"), "comm_ms_median": med(ts, "comm_ms"),
                    "mcups_median": f"{statistics.median(mcups(t) for t in ts):.3f}",
                })


# --------------------------------------------------------------------------- matriz

def splits(c):
    """Todas as divisões P x T com P*T = c."""
    return [(p, c // p) for p in range(1, c + 1) if c % p == 0]


def default_cores(ncores, nodes=1):
    """Potências de 2 até ncores (e ncores); com K nós, só contagens >= K (1 rank por nó)."""
    cs, c = [], 1
    while c < ncores:
        cs.append(c)
        c *= 2
    return [c for c in cs + [ncores] if c >= nodes]


def plan(args, ncores):
    """Lista de configurações: (suite, version, w, h, gens, procs, threads, halo).

    Com --nodes K > 1, toda configuração usa os K nós: P é múltiplo de K e os ranks são
    divididos igualmente ({ppn} = P / K no lançador). Assim cada medição cruza a rede; o
    caso de 1 nó é outra rodada (--nodes 1)."""
    k = args.nodes
    cores = args.cores or default_cores(ncores, k)
    jobs = []
    if "strong" in args.suite:
        for n in args.strong_sizes:
            jobs.append(("strong", "seq", n, n, args.strong_gens, 1, 1, ""))
            for c in cores:
                for p, t in splits(c):
                    if p % k:
                        continue
                    for halo in (args.halo if p > 1 else args.halo[:1]):
                        jobs.append(("strong", "mpi_omp", n, n, args.strong_gens, p, t, halo))
    if "weak" in args.suite:
        w, g = args.weak_width, args.weak_gens
        jobs.append(("weak", "seq", w, args.weak_rows, g, 1, 1, ""))
        for c in cores:
            if c % k:
                continue
            h = args.weak_rows * c
            # MPI puro (c x 1) e o máximo de OpenMP: 1 rank por nó (K x c/K)
            for p, t in sorted({(c, 1), (k, c // k)}):
                jobs.append(("weak", "mpi_omp", w, h, g, p, t, args.halo[0]))
    if "gpu" in args.suite:
        for n in args.gpu_sizes:
            for g in args.gpu_gens:
                if g in args.gpu_seq_gens:
                    jobs.append(("gpu", "seq", n, n, g, 1, 1, ""))
                for v in args.versions:
                    jobs.append(("gpu", v, n, n, g, 1, 1, ""))
    return jobs


def parse_args(ncores):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--suite", nargs="+", choices=["strong", "weak", "gpu"],
                    default=["strong", "weak", "gpu"])
    ap.add_argument("--profile", choices=sorted(PROFILES), default="completa",
                    help="conjunto de padrões (ver PERFIS abaixo); opções explícitas valem por cima")
    ap.add_argument("--quick", action="store_true", help="o mesmo que --profile teste")
    ap.add_argument("--runs", type=int, default=5, help="execuções medidas (padrão 5)")
    ap.add_argument("--warmup", type=int, default=1, help="execuções descartadas (padrão 1)")
    ap.add_argument("--nodes", type=int, default=1,
                    help="nós da alocação (padrão 1). Com K > 1, P é múltiplo de K e os ranks "
                         "se dividem igualmente entre os nós; núcleos = K x os deste nó")
    ap.add_argument("--cores", type=int, nargs="+",
                    help="contagens P*T (padrão: potências de 2 até os núcleos físicos, e eles)")
    ap.add_argument("--strong-sizes", type=int, nargs="+", default=[4096, 8192, 16384])
    ap.add_argument("--strong-gens", type=int, default=100)
    ap.add_argument("--weak-width", type=int, default=8192)
    ap.add_argument("--weak-rows", type=int, default=2048, help="linhas por núcleo")
    ap.add_argument("--weak-gens", type=int, default=100)
    ap.add_argument("--halo", nargs="+", choices=["overlap", "sendrecv"],
                    default=["overlap", "sendrecv"],
                    help="modos de halo no strong com P > 1 (o 1º vale para o resto)")
    ap.add_argument("--gpu-sizes", type=int, nargs="+",
                    default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--gpu-gens", type=int, nargs="+", default=[10, 100, 1000])
    ap.add_argument("--gpu-seq-gens", type=int, nargs="*", default=None,
                    help="gerações em que a sequencial é medida na suíte gpu (padrão: todas "
                         "as de --gpu-gens; sem valores: nenhuma)")
    ap.add_argument("--versions", nargs="+", choices=GPU_VERSIONS, default=GPU_VERSIONS,
                    help="versões de GPU")
    ap.add_argument("--mpi-launch", default=None,
                    help="lançador MPI ({procs}, {threads}, {ppn} = ranks por nó e {nodes} são "
                         "substituídos). Padrão: 'mpirun -np {procs} --map-by slot:PE={threads} "
                         "--bind-to core'; com --nodes > 1, '--map-by ppr:{ppn}:node:PE={threads}'")
    ap.add_argument("--bin", action="append", default=[], metavar="VERSAO=CAMINHO",
                    help="usa outro binário para uma versão (ex.: omp_gpu=bin/life_omp_gpu_nvc)")
    ap.add_argument("--ref-cache", type=Path, default=RESULTS / "ref_checksums.json",
                    help="cache dos checksums de referência da life_seq")
    ap.add_argument("--timeout", type=float, default=3600, help="segundos por execução")
    ap.add_argument("-o", "--outdir", type=Path, help="pasta de saída")
    ap.add_argument("--dry-run", action="store_true",
                    help="só lista as configurações que seriam rodadas e sai")
    pre = ap.parse_known_args()[0]
    profile = "teste" if pre.quick else pre.profile
    if pre.nodes < 1:
        ap.error("--nodes espera um inteiro >= 1")
    ncores *= pre.nodes             # nós iguais (partição homogênea)
    # Só troca os padrões: o que for passado explicitamente continua valendo.
    defaults = dict(PROFILES[profile])
    if "cores" in defaults:
        defaults["cores"] = [c for c in defaults["cores"] if c <= ncores and c >= pre.nodes]
    ap.set_defaults(**defaults)
    args = ap.parse_args()
    args.profile = profile
    if args.mpi_launch is None:
        args.mpi_launch = ("mpirun -np {procs} --map-by ppr:{ppn}:node:PE={threads} --bind-to core"
                           if args.nodes > 1 else
                           "mpirun -np {procs} --map-by slot:PE={threads} --bind-to core")
    if args.gpu_seq_gens is None:
        args.gpu_seq_gens = list(args.gpu_gens)
    if args.runs < 1 or args.warmup < 0:
        ap.error("--runs >= 1 e --warmup >= 0")
    if args.cores and any(c < 1 for c in args.cores):
        ap.error("--cores espera inteiros >= 1")
    if args.cores and args.nodes > 1 and any(c % args.nodes for c in args.cores):
        ap.error(f"com --nodes {args.nodes}, cada contagem de --cores precisa ser múltipla de "
                 f"{args.nodes}")
    if args.cores and max(args.cores) > ncores:
        print(f"AVISO: --cores passa de {ncores} núcleos físicos disponíveis: "
              "haverá oversubscription e os tempos não servem para escalabilidade",
              file=sys.stderr)
    return args


def main():
    ncores, cpus = physical_cores()
    args = parse_args(ncores)
    per_node, ncores = ncores, ncores * args.nodes
    jobs = plan(args, ncores)
    if args.dry_run:
        for suite, version, w, h, gens, procs, threads, halo in jobs:
            print(f"[{suite}] {version}{'/' + halo if halo else ''} {w}x{h} gens={gens}"
                  f" P={procs} T={threads}")
        print(f"perfil {args.profile}: {len(jobs)} configurações x ({args.warmup} aquecimento"
              f" + {args.runs} medidas)")
        return 0

    runner_bins = {"seq": BIN / "life_seq", "mpi_omp": BIN / "life_mpi_omp",
                   "cuda_basic": BIN / "life_cuda", "cuda_tiled": BIN / "life_cuda",
                   "omp_gpu": BIN / "life_omp_gpu"}
    for spec in args.bin:
        v, sep, path = spec.partition("=")
        if not sep or v not in runner_bins:
            print(f"--bin espera VERSAO=CAMINHO com VERSAO em {sorted(runner_bins)}",
                  file=sys.stderr)
            return 2
        runner_bins[v] = Path(path).resolve()
    needed = {v for _, v, *_ in jobs} | {"seq"}
    missing = [f"{v}: {runner_bins[v]}" for v in sorted(needed)
               if not os.access(runner_bins[v], os.X_OK)]
    if not os.access(BIN / "gen_soup", os.X_OK):
        missing.append(f"gen_soup: {BIN / 'gen_soup'}")
    if missing:
        print("Binários ausentes (make, make mpi, make cuda, make omp-gpu) ou use --suite/"
              "--versions:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    if "mpi_omp" in needed and not shutil.which(shlex.split(args.mpi_launch)[0]):
        print(f"Lançador MPI não encontrado: {args.mpi_launch.split()[0]} (PATH ou "
              "--mpi-launch)", file=sys.stderr)
        return 2

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    nos = f"_{args.nodes}nos" if args.nodes > 1 else ""
    outdir = args.outdir or RESULTS / f"{stamp}_{platform.node()}_{args.profile}{nos}"
    outdir.mkdir(parents=True, exist_ok=True)
    args.ref_cache.parent.mkdir(parents=True, exist_ok=True)

    runner = Runner(args, runner_bins, outdir)
    runner.say(f"perfil {args.profile}: {len(jobs)} configurações x ({args.warmup} aquecimento + "
               f"{args.runs} medidas);"
               f" {ncores} núcleos físicos"
               + (f" ({args.nodes} nós x {per_node})" if args.nodes > 1 else "")
               + f"; saída em {outdir}")

    inputs = {}
    for _, _, w, h, *_ in jobs:
        f = soup(w, h)
        if f.name not in inputs:
            inputs[f.name] = {"w": w, "h": h, "sha256": sha256(f)}
            runner.sha[f.name] = inputs[f.name]["sha256"]
    (outdir / "meta.json").write_text(json.dumps(
        machine_meta(args, ncores, cpus, inputs, args.mpi_launch),
        indent=1, ensure_ascii=False, default=str) + "\n")

    t0 = time.monotonic()
    for job in jobs:
        runner.config(*job)
    runner.raw_f.close()
    runner.write_summary(outdir / "summary.csv")

    runner.say(f"\nfim em {time.monotonic() - t0:.0f} s; {outdir / 'raw.csv'}, "
               f"{outdir / 'summary.csv'}")
    if runner.problems:
        runner.say(f"\n{len(runner.problems)} PROBLEMA(S) (fora do resumo):")
        for p in runner.problems:
            runner.say("  " + p)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
