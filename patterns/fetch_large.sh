#!/usr/bin/env bash
# Baixa padrões grandes (demonstração) do catálogo público da LifeWiki e
# converte para grid.bin.  Uso: patterns/fetch_large.sh
#
# Se o download for bloqueado (o site às vezes responde 403 para clientes
# não-navegador), baixe manualmente pelo navegador:
#     https://conwaylife.com/wiki/OTCA_metapixel   (link "RLE")
# e salve como patterns/large/otcametapixel.rle; depois rode este script de novo.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p large
ROOT=..

fetch() {  # nome-do-arquivo-na-lifewiki
    if [ -s "large/$1" ]; then echo "large/$1 ja existe"; return 0; fi
    if curl -fsSL "https://conwaylife.com/patterns/$1" -o "large/$1.tmp"; then
        mv "large/$1.tmp" "large/$1"
        echo "baixado: large/$1"
    else
        rm -f "large/$1.tmp"
        echo "falha ao baixar $1 — baixe manualmente (veja o cabecalho deste script)" >&2
        return 1
    fi
}

if fetch otcametapixel.rle; then
    # margem de 64 celulas em volta do metapixel (2048x2048 + borda)
    "$ROOT/bin/rle2grid" -m 64 large/otcametapixel.rle large/otcametapixel.bin
fi
