#!/usr/bin/env bash
# Testes de corretude com padrões de comportamento conhecido.
#
# Uso:
#   tests/run_tests.sh                       # testa o oráculo bin/life_ref
#   SIM="./bin/life_seq" tests/run_tests.sh  # testa outro simulador
#   SIM="mpirun -np 4 ./bin/life_mpi" tests/run_tests.sh
#
# Interface exigida do simulador (todas as versões do projeto):
#   <simulador> <entrada.bin> <saida.bin> <geracoes>
# Ele deve ler a entrada, rodar exatamente <geracoes> gerações B3/S23 com
# fronteira toroidal e gravar a grade final em <saida.bin>.
#
# Além dos padrões, compara o simulador com o oráculo (bin/life_ref) em sopas
# aleatórias de tamanhos "chatos" (ímpares, não quadradas), bit a bit.

set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
B="$ROOT/bin"
P="$ROOT/patterns"
SIM="${SIM:-$B/life_ref}"
read -ra SIMCMD <<< "$SIM"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

# rle <padrao> <LxA> <x,y> <saida>
rle() { "$B/rle2grid" -g "$2" -p "$3" "$P/$1.rle" "$4" 2>/dev/null; }

# sim <entrada> <saida> <geracoes>
sim() { "${SIMCMD[@]}" "$1" "$2" "$3" > /dev/null 2>"$TMP/sim.err"; }

# same <a> <b> : 0 se idênticas
same() { "$B/gridcmp" -q "$1" "$2"; }

# expect_same <descricao> <entrada> <geracoes> <esperado>
expect_same() {
    if ! sim "$2" "$TMP/out.bin" "$3"; then
        bad "$1 (simulador falhou: $(head -c 200 "$TMP/sim.err"))"; return
    fi
    if same "$4" "$TMP/out.bin"; then ok "$1"; else bad "$1"; fi
}

# expect_diff <descricao> <entrada> <geracoes> <nao-esperado>
expect_diff() {
    if ! sim "$2" "$TMP/out.bin" "$3"; then
        bad "$1 (simulador falhou)"; return
    fi
    if same "$4" "$TMP/out.bin"; then bad "$1"; else ok "$1"; fi
}

pop_of() { "$B/gridsum" "$1" | sed -E 's/.*pop=([0-9]+).*/\1/'; }

# Fixtures com verificação: apagam a saída anterior e falham se o gerador/oráculo
# falhar ou não produzir arquivo. Sem isso, um erro na geração deixaria o arquivo
# do caso anterior no lugar e os dois simuladores concordariam sobre a grade errada.
# fixture <largura> <altura> <densidade> <semente> <saida>
fixture() { rm -f "$5"; "$B/gen_soup" -n "$1" -H "$2" -d "$3" -s "$4" -o "$5" > /dev/null 2>&1 && [ -s "$5" ]; }
# oracle <entrada> <geracoes> <saida>
oracle()  { rm -f "$3"; "$B/life_ref" "$1" "$3" "$2" > /dev/null 2>&1 && [ -s "$3" ]; }

echo "Simulador: $SIM"

# ------------------------------------------------------------------
echo "[1] Ferramentas"
"$B/test_grid_io" "$TMP" > /dev/null && ok "test_grid_io (header comum de I/O)" || bad "test_grid_io"

"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 7 -o "$TMP/s1.bin" 2>/dev/null
"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 7 -o "$TMP/s2.bin" 2>/dev/null
"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 8 -o "$TMP/s3.bin" 2>/dev/null
same "$TMP/s1.bin" "$TMP/s2.bin" && ok "gen_soup: mesma semente => mesma grade" || bad "gen_soup determinismo"
same "$TMP/s1.bin" "$TMP/s3.bin" && bad "gen_soup: sementes diferentes" || ok "gen_soup: sementes diferentes => grades diferentes"

"$B/gen_soup" -n 1000 -d 0.35 -s 1 -o "$TMP/big.bin" 2>/dev/null
pop=$(pop_of "$TMP/big.bin")
if [ "$pop" -gt 345000 ] && [ "$pop" -lt 355000 ]; then ok "gen_soup: densidade ~0.35 ($pop/1000000)"
else bad "gen_soup: densidade fora do esperado ($pop)"; fi

"$B/gen_soup" -n 10 -d 0 -o "$TMP/d0.bin" 2>/dev/null && [ "$(pop_of "$TMP/d0.bin")" = 0 ] \
    && ok "gen_soup: d=0 => vazia" || bad "gen_soup d=0"
"$B/gen_soup" -n 10 -d 1 -o "$TMP/d1.bin" 2>/dev/null && [ "$(pop_of "$TMP/d1.bin")" = 100 ] \
    && ok "gen_soup: d=1 => cheia" || bad "gen_soup d=1"

"$B/gridcmp" -q "$TMP/s1.bin" "$TMP/s3.bin"; [ $? -eq 1 ] && ok "gridcmp: retorna 1 se diferentes" || bad "gridcmp diferentes"
"$B/gridcmp" -q "$TMP/s1.bin" "$TMP/big.bin"; [ $? -eq 1 ] && ok "gridcmp: dimensoes diferentes" || bad "gridcmp dimensoes"
"$B/gridcmp" -q "$TMP/s1.bin" "$TMP/nao_existe.bin" 2>/dev/null; [ $? -eq 2 ] && ok "gridcmp: retorna 2 em erro" || bad "gridcmp erro"

# uma única célula trocada precisa ser detectada
cp "$TMP/s1.bin" "$TMP/s1x.bin"
printf '\x01' | dd of="$TMP/s1x.bin" bs=1 seek=$((8 + 59 * 100 + 99)) conv=notrunc status=none
printf '\x00' | dd of="$TMP/s1.bin"  bs=1 seek=$((8 + 59 * 100 + 99)) conv=notrunc status=none
n=$("$B/gridcmp" "$TMP/s1.bin" "$TMP/s1x.bin" | grep -c "linha 59, coluna 99")
[ "$n" = 1 ] && ok "gridcmp: localiza a ultima celula (59,99)" || bad "gridcmp localizacao"

printf 'x = 3, y = 1\n3q!\n' > "$TMP/ruim.rle"
"$B/rle2grid" "$TMP/ruim.rle" "$TMP/ruim.bin" 2>/dev/null && bad "rle2grid aceitou tag invalida" || ok "rle2grid: rejeita tag invalida"
"$B/rle2grid" -g 2x2 "$P/glider.rle" "$TMP/ruim.bin" 2>/dev/null && bad "rle2grid aceitou padrao maior que a grade" || ok "rle2grid: rejeita padrao que nao cabe"

# ------------------------------------------------------------------
echo "[2] Vidas paradas (still lifes): nao mudam"
for pat in block beehive; do
    rle "$pat" 16x16 6,6 "$TMP/in.bin"
    expect_same "$pat apos 1 geracao"   "$TMP/in.bin" 1  "$TMP/in.bin"
    expect_same "$pat apos 17 geracoes" "$TMP/in.bin" 17 "$TMP/in.bin"
done

# ------------------------------------------------------------------
echo "[3] Osciladores: voltam ao estado inicial apos o periodo"
for spec in blinker:2 toad:2 beacon:2 pulsar:3 pentadecathlon:15; do
    pat=${spec%%:*}; per=${spec##*:}
    rle "$pat" 32x24 8,8 "$TMP/in.bin"
    expect_diff "$pat muda em 1 geracao"            "$TMP/in.bin" 1               "$TMP/in.bin"
    expect_same "$pat periodo $per"                 "$TMP/in.bin" "$per"          "$TMP/in.bin"
    expect_same "$pat apos 10 periodos ($((10*per)) ger.)" "$TMP/in.bin" $((10 * per)) "$TMP/in.bin"
done

# o pentadecathlon NAO pode ter periodo menor (3 e 5 dividem 15)
rle pentadecathlon 32x24 8,8 "$TMP/in.bin"
expect_diff "pentadecathlon nao tem periodo 3" "$TMP/in.bin" 3 "$TMP/in.bin"
expect_diff "pentadecathlon nao tem periodo 5" "$TMP/in.bin" 5 "$TMP/in.bin"

# ------------------------------------------------------------------
echo "[4] Glider: desloca (+1,+1) a cada 4 geracoes; fronteira toroidal"
rle glider 32x32 5,5 "$TMP/g0.bin"
rle glider 32x32 6,6 "$TMP/g1.bin"
rle glider 32x32 10,10 "$TMP/g5.bin"
expect_same "glider: 4 geracoes => (+1,+1)"  "$TMP/g0.bin" 4  "$TMP/g1.bin"
expect_same "glider: 20 geracoes => (+5,+5)" "$TMP/g0.bin" 20 "$TMP/g5.bin"
expect_same "glider: 128 ger. em 32x32 da a volta no toro" "$TMP/g0.bin" 128 "$TMP/g0.bin"

# glider começando colado no canto: atravessa as duas bordas logo
rle glider 32x32 29,29 "$TMP/gc.bin"
expect_same "glider no canto (29,29): volta apos 128 ger." "$TMP/gc.bin" 128 "$TMP/gc.bin"

# grade nao quadrada: detecta troca de largura/altura e indice errado
# periodo no toro 40x24: 4 * mmc(40,24) = 480
rle glider 40x24 3,3  "$TMP/r0.bin"
rle glider 40x24 13,13 "$TMP/r1.bin"
expect_same "glider em 40x24: 40 ger. => (+10,+10)" "$TMP/r0.bin" 40  "$TMP/r1.bin"
expect_same "glider em 40x24: volta apos 480 ger."  "$TMP/r0.bin" 480 "$TMP/r0.bin"
expect_diff "glider em 40x24: NAO volta apos 160 ger." "$TMP/r0.bin" 160 "$TMP/r0.bin"

# ------------------------------------------------------------------
echo "[5] Gosper glider gun: +5 celulas (1 glider) a cada 30 geracoes"
rle gosper_glider_gun 128x128 2,2 "$TMP/gun.bin"
gun_ok=1
for k in 1 2 4 8; do
    g=$((30 * k))
    if sim "$TMP/gun.bin" "$TMP/out.bin" "$g"; then
        p=$(pop_of "$TMP/out.bin")
        [ "$p" = $((36 + 5 * k)) ] || { gun_ok=0; echo "        gen $g: pop $p, esperado $((36 + 5 * k))"; }
    else
        gun_ok=0
    fi
done
[ $gun_ok = 1 ] && ok "gun: populacao 36+5k nas geracoes 30k (k=1,2,4,8)" || bad "gun: populacao"

# ------------------------------------------------------------------
echo "[6] Validacao cruzada com o oraculo (sopas aleatorias, bit a bit)"
for spec in 64x64:1 97x61:37 33x128:100 200x3:25; do
    dims=${spec%%:*}; gens=${spec##*:}
    w=${dims%%x*}; h=${dims##*x}
    if ! fixture "$w" "$h" 0.35 2026 "$TMP/soup.bin" || ! oracle "$TMP/soup.bin" "$gens" "$TMP/ref.bin"; then
        bad "sopa ${w}x${h}, $gens geracoes (falha ao gerar a entrada ou a referencia)"; continue
    fi
    expect_same "sopa ${w}x${h}, $gens geracoes" "$TMP/soup.bin" "$gens" "$TMP/ref.bin"
done

# ------------------------------------------------------------------
echo "[7] Kernel vetorizado: grades estreitas e larguras em torno dos limites de SIMD"
# O interior do kernel e vetorizado e roda w-2 iteracoes (as colunas 0 e w-1 sao
# tratadas a parte). Erros de borda, de resto do laco vetorizado e de aliasing
# (h == 1 e h == 2 repetem linhas) so aparecem com larguras/alturas pequenas ou
# com o interior perto de multiplos de 16/32/64. Por isso a lista tem, para cada
# um desses multiplos m, as larguras w = m-1, m, m+1 (interior m-3..m-1) e tambem
# w = m+1, m+2, m+3 (interior m-1, m, m+1: encaixe exato e sobra de 1 celula).
# Compara bit a bit com o oraculo. (A cobertura exaustiva de larguras e de acessos
# fora dos limites esta em bin/test_life_kernel.)
narrow_total=0; narrow_bad=0
for w in 1 2 3 4 5 7 8 9 15 16 17 18 19 31 32 33 34 35 63 64 65 66 67 100; do
    for h in 1 2 3 5 8; do
        if ! fixture "$w" "$h" 0.45 $((w * 31 + h)) "$TMP/nsoup.bin"; then
            narrow_total=$((narrow_total + 2)); narrow_bad=$((narrow_bad + 2))
            echo "        falha ao gerar a entrada ${w}x${h}"; continue
        fi
        for gens in 1 4; do
            narrow_total=$((narrow_total + 1))
            if ! oracle "$TMP/nsoup.bin" "$gens" "$TMP/nref.bin"; then
                narrow_bad=$((narrow_bad + 1)); echo "        oraculo falhou em ${w}x${h}, $gens geracao(oes)"; continue
            fi
            rm -f "$TMP/nout.bin"
            if sim "$TMP/nsoup.bin" "$TMP/nout.bin" "$gens"; then
                if ! same "$TMP/nref.bin" "$TMP/nout.bin"; then
                    narrow_bad=$((narrow_bad + 1))
                    echo "        diverge do oraculo: ${w}x${h}, $gens geracao(oes)"
                fi
            else
                sim_status=$?
                narrow_bad=$((narrow_bad + 1))
                echo "        falha do simulador: ${w}x${h}, ${gens} geracao(oes) (exit=$sim_status)"
                if [[ -s "$TMP/sim.err" ]]; then
                    echo "        diagnostico do simulador:"
                    sed 's/^/          /' "$TMP/sim.err"
                else
                    echo "          stderr vazio"
                fi
            fi
        done
    done
done
[ "$narrow_bad" = 0 ] && ok "$narrow_total casos (24 larguras x 5 alturas x 2 geracoes) identicos ao oraculo" \
                      || bad "grades estreitas: $narrow_bad de $narrow_total com falha"

# ------------------------------------------------------------------
echo
echo "Resultado: $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
