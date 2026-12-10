"""
Roda o OCR numa versão escolhida do OCRia-nano.

O LiteParse lê a pasta dos modelos (LITEPARSE_MODEL_DIR) uma única vez por
processo, então cada versão roda no seu próprio processo, iniciado já com a
pasta certa. O processo fica vivo entre requisições para não recarregar o modelo.

Onde fica cada versão:
- 1.5.0: cache padrão do LiteParse (~/.cache/liteparse/models), baixado pela API.
- 1.0.0: ~/.cache/ocr/modelos/1.0.0. O LiteParse atual só baixa o 1.5.0; para
  instalar o 1.0.0 use o LiteParse antigo (ver README).
"""

import json
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

MODELO = "ocria-nano"
PADRAO = "1.5.0"

PASTA_LITEPARSE = Path.home() / ".cache" / "liteparse" / "models"
PASTA_EXTRAS = Path.home() / ".cache" / "ocr" / "modelos"

#: Versão -> pasta raiz dos modelos (a que contém a subpasta "ocria-nano").
VERSOES: dict[str, Path] = {
    "1.5.0": PASTA_LITEPARSE,
    "1.0.0": PASTA_EXTRAS / "1.0.0",
}


@dataclass
class Saida:
    texto: str
    correcoes: list[str]


def versao_instalada(raiz: Path) -> str | None:
    """Versão do OCRia-nano que está em `raiz`, segundo o manifest do pacote."""
    try:
        return json.loads((raiz / MODELO / "manifest.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return None


def instalada(versao: str) -> bool:
    return versao in VERSOES and versao_instalada(VERSOES[versao]) == versao


# ---------- Processo de cada versão ----------

def _iniciar(raiz: str) -> None:
    # Antes de qualquer uso do LiteParse neste processo.
    os.environ["LITEPARSE_MODEL_DIR"] = raiz


_parser = None


def _processar(caminho: str, tmp: str, endireitar: bool) -> Saida:
    global _parser
    from liteparse import LiteParse

    from ocr.orientacao import preparar
    from ocr.tabela import documento_para_dict

    if _parser is None:
        # O texto final é montado a partir das posições do OCR (ver tabela.py),
        # então o formato de saída do LiteParse não importa.
        _parser = LiteParse(ocr_backend=MODELO, output_format="text")

    destino, correcoes = Path(caminho), []
    if endireitar:
        try:
            preparado = preparar(destino, Path(tmp))
            destino, correcoes = preparado.caminho, [str(c) for c in preparado.correcoes]
        except Exception as e:  # sem correção, segue com o original
            correcoes = [f"não foi possível endireitar: {e}"]
    resultado = _parser.parse(str(destino))
    # As tabelas são remontadas pelas posições do OCR (ver tabela.py).
    return Saida(json.dumps(documento_para_dict(resultado), ensure_ascii=False), correcoes)


_pools: dict[str, ProcessPoolExecutor] = {}
_trava = threading.Lock()


def _pool(versao: str) -> ProcessPoolExecutor:
    with _trava:
        if versao not in _pools:
            _pools[versao] = ProcessPoolExecutor(
                max_workers=1,
                # "spawn": processo limpo, sem herdar um LiteParse já carregado.
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_iniciar,
                initargs=(str(VERSOES[versao]),),
            )
        return _pools[versao]


def processar(versao: str, caminho: Path, tmp: Path, endireitar: bool) -> Saida:
    """Faz o OCR de um arquivo com a versão pedida (que precisa estar instalada)."""
    pool = _pool(versao)
    try:
        return pool.submit(_processar, str(caminho), str(tmp), endireitar).result()
    except BrokenProcessPool:
        # O processo morreu (ex.: falta de memória): o próximo pedido cria outro.
        with _trava:
            if _pools.get(versao) is pool:
                del _pools[versao]
        raise RuntimeError("o processo do OCR foi encerrado inesperadamente; tente de novo")


def encerrar() -> None:
    with _trava:
        for pool in _pools.values():
            pool.shutdown(cancel_futures=True)
        _pools.clear()
