#!/usr/bin/env python3
"""
timing_lib — leitura e validação da linha TIMING (contrato em include/timing.h).

Como módulo:
    from timing_lib import parse_timing, mcups
    t = parse_timing(stderr_text)       # dict; levanta TimingError se inválido
    t["compute_ms"], mcups(t)

Como ferramenta (usada por tests/test_timing.sh):
    python3 tools/timing_lib.py ARQUIVO [chave=valor ...]
    # valida o contrato e confere que os campos dados batem (ex.: w=100 gens=10)
    # ARQUIVO = "-" lê do stdin. Código de saída 0 = ok, 1 = inválido.
"""
import math
import sys

STR_KEYS = {"version"}
INT_KEYS = ["w", "h", "gens", "gens_run", "procs", "threads"]
TIME_KEYS = ["read_ms", "h2d_ms", "compute_ms", "d2h_ms", "write_ms", "total_ms"]
REQUIRED = ["version"] + INT_KEYS + TIME_KEYS


class TimingError(ValueError):
    pass


def parse_timing(text):
    """Extrai e valida a linha TIMING de `text` (normalmente o stderr)."""
    lines = [ln for ln in text.splitlines() if ln.startswith("TIMING ")]
    if len(lines) != 1:
        raise TimingError(f"esperada exatamente 1 linha TIMING, encontradas {len(lines)}")

    raw = {}
    for tok in lines[0].split()[1:]:
        if "=" not in tok:
            raise TimingError(f"campo sem '=': {tok!r}")
        k, v = tok.split("=", 1)
        if k in raw:
            raise TimingError(f"campo repetido: {k}")
        raw[k] = v

    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise TimingError("campos obrigatórios ausentes: " + ", ".join(missing))

    t = {}
    for k, v in raw.items():
        if k in STR_KEYS:
            t[k] = v
        elif k in INT_KEYS:
            try:
                t[k] = int(v)
            except ValueError:
                raise TimingError(f"{k} não é inteiro: {v!r}")
        else:  # tempos e extras: número se der, texto caso contrário
            try:
                t[k] = float(v)
            except ValueError:
                if k in TIME_KEYS:
                    raise TimingError(f"{k} não é número: {v!r}")
                t[k] = v
            # float() aceita 'nan', 'inf' e 'infinity'; nenhuma medição válida é
            # não finita, e NaN passaria despercebido pelas comparações abaixo.
            if isinstance(t[k], float) and not math.isfinite(t[k]):
                raise TimingError(f"{k} não é finito: {v!r}")

    for k in TIME_KEYS:
        if t[k] < 0:
            raise TimingError(f"{k} negativo: {t[k]}")
    for k in ("w", "h", "procs", "threads"):
        if t[k] < 1:
            raise TimingError(f"{k} deve ser >= 1: {t[k]}")
    if not 0 <= t["gens_run"] <= t["gens"]:
        raise TimingError(f"gens_run={t['gens_run']} fora de [0, gens={t['gens']}]")
    if t["compute_ms"] > t["total_ms"] + 1.0:
        raise TimingError("compute_ms maior que total_ms")
    return t


def mcups(t):
    """Milhões de atualizações de célula por segundo (vazão; compute_ms).

    0.0 quando não houve trabalho (gens_run == 0); nan só se houve trabalho
    mas o tempo medido é zero (não deve ocorrer com resolução de 1 ns)."""
    if t["gens_run"] == 0:
        return 0.0
    if t["compute_ms"] <= 0:
        return float("nan")
    return t["w"] * t["h"] * t["gens_run"] / (t["compute_ms"] * 1e3)


def _equal(value, expected):
    """Compara o valor já convertido com o texto esperado (número ou string)."""
    if isinstance(value, str):
        return value == expected
    try:
        return float(expected) == value
    except ValueError:
        return False


def _main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    text = sys.stdin.read() if argv[1] == "-" else open(argv[1]).read()
    try:
        t = parse_timing(text)
    except TimingError as e:
        print(f"TIMING inválido: {e}", file=sys.stderr)
        return 1
    for exp in argv[2:]:
        k, _, v = exp.partition("=")
        if k not in t or not _equal(t[k], v):
            print(f"TIMING: esperado {k}={v}, obtido {t.get(k)!r}", file=sys.stderr)
            return 1
    print(f"ok version={t['version']} compute_ms={t['compute_ms']:.6f} mcups={mcups(t):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
