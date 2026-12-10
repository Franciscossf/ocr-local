"""
API HTTP para rodar o OCR (OCRia-nano via LiteParse) em arquivos enviados.

Rodar:
    uv run ocr
    (ou: uv run uvicorn ocr.api:app --reload)

Exemplo:
    curl -X POST http://localhost:8000/ocr \
         -F "arquivos=@documento.pdf" \
         -F "arquivos=@foto.jpg" \
         -F "versao=1.5.0"

`GET /modelos` lista as versões do OCRia-nano e quais estão instaladas.

Cada resultado traz em `texto` um JSON: {"texto": [linhas fora de tabelas],
"tabelas": [[{coluna: valor}, ...], ...]}.
"""

import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ocr import motor

EXTENSOES = {
    ".pdf",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
    ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".odt", ".odp", ".ods", ".rtf",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from liteparse import models

    # Baixa a versão padrão só se faltar (ou for outra): o pull sempre rebaixa
    # tudo e, com --reload, downloads interrompidos deixam a pasta incompleta.
    if not any(
        m.name == motor.MODELO and m.version == motor.PADRAO and m.complete for m in models.list()
    ):
        models.pull(f"{motor.MODELO}@{motor.PADRAO}")
    yield
    motor.encerrar()


app = FastAPI(title="OCR", lifespan=lifespan)

PAGINA = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def pagina():
    return FileResponse(PAGINA)


class Modelo(BaseModel):
    versao: str
    instalada: bool
    padrao: bool


@app.get("/modelos", response_model=list[Modelo])
def modelos():
    return [Modelo(versao=v, instalada=motor.instalada(v), padrao=v == motor.PADRAO) for v in motor.VERSOES]


class ResultadoArquivo(BaseModel):
    arquivo: str
    status: Literal["ok", "erro"]
    segundos: float
    texto: str | None = None
    erro: str | None = None
    #: Rotações aplicadas antes do OCR, ex.: ["pág. 1: -90.0°"].
    correcoes: list[str] = []


class OcrResponse(BaseModel):
    total: int
    ok: int
    erros: int
    segundos: float
    #: Versão do OCRia-nano usada.
    versao: str
    resultados: list[ResultadoArquivo]


# Endpoint síncrono (def): o FastAPI roda em threadpool, sem travar o event loop.
@app.post("/ocr", response_model=OcrResponse)
def ocr_arquivos(
    arquivos: Annotated[list[UploadFile], File(description="Um ou mais arquivos")],
    endireitar: Annotated[bool, Form(description="Corrige páginas digitalizadas de lado ou tortas")] = True,
    versao: Annotated[str, Form(description="Versão do OCRia-nano (ver GET /modelos)")] = motor.PADRAO,
):
    if versao not in motor.VERSOES:
        raise HTTPException(422, f"Versão desconhecida: {versao}. Disponíveis: {', '.join(motor.VERSOES)}")
    if not motor.instalada(versao):
        raise HTTPException(422, f"O OCRia-nano {versao} não está instalado (veja o README).")
    resultados: list[ResultadoArquivo] = []
    t_total = time.perf_counter()

    # Os arquivos enviados ficam numa pasta temporária, apagada ao final.
    with tempfile.TemporaryDirectory(prefix="ocr_") as tmp:
        for i, up in enumerate(arquivos):
            nome = up.filename or f"arquivo_{i + 1}"
            ext = Path(nome).suffix.lower()
            t0 = time.perf_counter()

            if ext not in EXTENSOES:
                resultados.append(
                    ResultadoArquivo(arquivo=nome, status="erro", segundos=0, erro=f"Tipo de arquivo não suportado: {ext or '(sem extensão)'}")
                )
                continue

            # Nome interno seguro (o nome original pode conter caminhos).
            destino = Path(tmp) / f"{i}{ext}"
            with destino.open("wb") as f:
                shutil.copyfileobj(up.file, f)

            try:
                saida = motor.processar(versao, destino, Path(tmp), endireitar)
                resultados.append(
                    ResultadoArquivo(
                        arquivo=nome, status="ok", segundos=round(time.perf_counter() - t0, 2),
                        texto=saida.texto, correcoes=saida.correcoes,
                    )
                )
            except Exception as e:
                resultados.append(
                    ResultadoArquivo(arquivo=nome, status="erro", segundos=round(time.perf_counter() - t0, 2), erro=str(e))
                )

    ok = sum(r.status == "ok" for r in resultados)
    return OcrResponse(
        total=len(resultados),
        ok=ok,
        erros=len(resultados) - ok,
        segundos=round(time.perf_counter() - t_total, 2),
        versao=versao,
        resultados=resultados,
    )


def main():
    import uvicorn

    uvicorn.run("ocr.api:app", host="127.0.0.1", port=8000)
