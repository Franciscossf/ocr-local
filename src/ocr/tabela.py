"""
Monta tabelas a partir das posições (x, y) dos trechos de texto do OCR.

A detecção de tabelas do LiteParse se perde em documentos digitalizados
(colunas levemente desalinhadas, linhas quebradas). Aqui a reconstrução é
feita direto pela geometria:

1. agrupa os trechos em linhas pela coordenada y;
2. acha o cabeçalho (linha só com texto, seguida de linhas com números);
3. descobre as colunas pelas faixas de x ocupadas pela maioria das linhas;
4. distribui cada palavra na coluna correspondente.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

DIGITO = re.compile(r"\d")


@dataclass
class Palavra:
    texto: str
    x0: float
    x1: float

    @property
    def centro(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Trecho:
    texto: str
    x0: float
    x1: float
    y: float  # centro vertical
    altura: float

    def palavras(self) -> list[Palavra]:
        """Divide o trecho em palavras, estimando o x de cada uma pela largura média do caractere."""
        if not self.texto:
            return []
        cw = (self.x1 - self.x0) / len(self.texto)
        return [
            Palavra(m.group(), self.x0 + m.start() * cw, self.x0 + m.end() * cw)
            for m in re.finditer(r"\S+", self.texto)
        ]


Linha = list[Trecho]


# ---------- 1. linhas ----------

def agrupar_linhas(trechos: list[Trecho]) -> list[Linha]:
    if not trechos:
        return []
    tol = median(t.altura for t in trechos) * 0.5
    linhas: list[Linha] = []
    for t in sorted(trechos, key=lambda t: t.y):
        if linhas and abs(t.y - median(u.y for u in linhas[-1])) <= tol:
            linhas[-1].append(t)
        else:
            linhas.append([t])
    for linha in linhas:
        linha.sort(key=lambda t: t.x0)
    return linhas


def texto_linha(linha: Linha) -> str:
    return "  ".join(t.texto for t in linha)


def eh_dado(linha: Linha) -> bool:
    return len(linha) >= 3 and any(DIGITO.search(t.texto) for t in linha)


def eh_cabecalho(linha: Linha) -> bool:
    return len(linha) >= 2 and not any(DIGITO.search(t.texto) for t in linha)


# ---------- 3. colunas ----------

def detectar_colunas(linhas: list[Linha]) -> list[tuple[float, float]]:
    """Faixas de x ocupadas por pelo menos ~20% das linhas viram colunas."""
    if not linhas:
        return []
    inicio = int(min(t.x0 for l in linhas for t in l))
    fim = int(max(t.x1 for l in linhas for t in l)) + 1
    cobertura = [0] * (fim - inicio + 1)
    for linha in linhas:
        ocupado = set()
        for t in linha:
            ocupado.update(range(int(t.x0) - inicio, int(t.x1) - inicio + 1))
        for i in ocupado:
            cobertura[i] += 1

    minimo = max(1, round(len(linhas) * 0.2))
    faixas: list[list[float]] = []
    for i, c in enumerate(cobertura):
        if c >= minimo:
            x = i + inicio
            if faixas and x - faixas[-1][1] <= 3:  # buracos minúsculos não separam colunas
                faixas[-1][1] = x
            else:
                faixas.append([x, x])
    return [(a, b) for a, b in faixas]


def coluna_de(x: float, colunas: list[tuple[float, float]]) -> int:
    for i, (a, b) in enumerate(colunas):
        if a <= x <= b:
            return i
    return min(range(len(colunas)), key=lambda i: min(abs(x - colunas[i][0]), abs(x - colunas[i][1])))


def colunas_cobertas(t: Trecho, colunas: list[tuple[float, float]]) -> set[int]:
    """Colunas em que o trecho ocupa uma parte relevante."""
    out = set()
    for i, (a, b) in enumerate(colunas):
        sobra = min(t.x1, b) - max(t.x0, a)
        if sobra > 0 and sobra >= 0.3 * min(b - a, t.x1 - t.x0):
            out.add(i)
    return out


def distribuir(linha: Linha, colunas) -> list[str]:
    celulas: list[list[str]] = [[] for _ in colunas]
    for t in linha:
        for p in t.palavras():
            celulas[coluna_de(p.centro, colunas)].append(p.texto)
    return [" ".join(c) for c in celulas]


def nomear_colunas(cabecalho: list[Linha], colunas) -> list[str]:
    partes: list[list[str]] = [[] for _ in colunas]
    for n, linha in enumerate(cabecalho):
        ultima = n == len(cabecalho) - 1
        for t in linha:
            cobre = colunas_cobertas(t, colunas)
            col = coluna_de((t.x0 + t.x1) / 2, colunas)
            a, b = colunas[col]
            if len(cobre) <= 1 and (ultima or t.x1 - t.x0 <= 1.3 * (b - a) + 10):
                partes[col].append(t.texto)
            elif ultima:
                # Rótulo largo na linha principal: reparte palavra por palavra.
                for p in t.palavras():
                    partes[coluna_de(p.centro, colunas)].append(p.texto)
            # Rótulo largo nas linhas de cima (ex.: "Transações do período")
            # abrange várias colunas: é ignorado.

    nomes: list[str] = []
    for i, p in enumerate(partes):
        base = " ".join(p) or f"Coluna {i + 1}"
        nome, k = base, 2
        while nome in nomes:
            nome, k = f"{base} ({k})", k + 1
        nomes.append(nome)
    return nomes


# ---------- montagem ----------

@dataclass
class Tabela:
    colunas: list[str]
    linhas: list[list[str]]

    def registros(self) -> list[dict[str, str]]:
        return [dict(zip(self.colunas, l)) for l in self.linhas]


def extrair_pagina(trechos: list[Trecho]) -> tuple[list[str], list[Tabela]]:
    """Retorna (linhas de texto fora de tabelas, tabelas) de uma página."""
    linhas = agrupar_linhas(trechos)
    texto: list[str] = []
    tabelas: list[Tabela] = []

    i = 0
    while i < len(linhas):
        # Cabeçalho: até 2 linhas só de texto logo antes de uma linha de dados.
        j = i
        while j < len(linhas) and j - i < 2 and eh_cabecalho(linhas[j]):
            j += 1
        if j == i or j >= len(linhas) or not eh_dado(linhas[j]):
            texto.append(texto_linha(linhas[i]))
            i += 1
            continue

        cabecalho = linhas[i:j]
        k = j
        while k < len(linhas) and not (eh_cabecalho(linhas[k]) and k + 1 < len(linhas) and
                                       (eh_dado(linhas[k + 1]) or eh_cabecalho(linhas[k + 1]))):
            k += 1
        corpo = linhas[j:k]
        # Linhas com poucos trechos no fim são texto (título da próxima tabela, rodapé).
        sobra: list[Linha] = []
        while corpo and len(corpo[-1]) < 3:
            sobra.insert(0, corpo.pop())

        colunas = detectar_colunas([l for l in corpo if eh_dado(l)])
        if len(colunas) < 2:
            texto.append(texto_linha(linhas[i]))
            i += 1
            continue

        tabelas.append(Tabela(nomear_colunas(cabecalho, colunas), [distribuir(l, colunas) for l in corpo]))
        texto.extend(texto_linha(l) for l in sobra)
        i = k
    return texto, tabelas


def trechos_da_pagina(pagina) -> list[Trecho]:
    out = []
    for t in pagina.text_items:
        if t.text and t.text.strip() and not t.rotation:
            out.append(Trecho(t.text.strip(), t.x, t.x + t.width, t.y + t.height / 2, t.height))
    return out


def documento_para_dict(resultado) -> dict:
    """Junta texto e tabelas de todas as páginas. Tabelas com as mesmas colunas
    em páginas seguidas (continuação) viram uma só."""
    texto: list[str] = []
    tabelas: list[Tabela] = []
    for pagina in resultado.pages:
        t, tabs = extrair_pagina(trechos_da_pagina(pagina))
        texto.extend(t)
        for n, tab in enumerate(tabs):
            if n == 0 and tabelas and tabelas[-1].colunas == tab.colunas:
                tabelas[-1].linhas.extend(tab.linhas)
            else:
                tabelas.append(tab)
    return {"texto": texto, "tabelas": [t.registros() for t in tabelas]}
