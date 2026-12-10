# OCR

API e página web para extrair texto de arquivos com o [LiteParse](https://github.com/run-llama/liteparse) (modelo OCRia-nano 1.5).

## Como rodar

```bash
uv run uvicorn ocr.api:app --reload
```

Depois abra http://localhost:8000.

## Versão do OCRia-nano

A página permite escolher a versão do modelo (a API recebe o campo `versao` em
`POST /ocr`; `GET /modelos` lista as versões e quais estão instaladas).

- **1.5.0** (padrão): baixada automaticamente na primeira vez que a API sobe.
- **1.0.0**: o LiteParse atual só baixa a 1.5.0, então a 1.0.0 é baixada com o
  LiteParse antigo, numa pasta à parte:

```bash
d=$(mktemp -d) && HOME=$d uv run --no-project --with liteparse==2.21.1 \
  python -c "from liteparse import models; models.pull('ocria-nano@1.0.0')" \
  && mkdir -p ~/.cache/ocr/modelos/1.0.0 \
  && mv $d/.cache/liteparse/models/ocria-nano ~/.cache/ocr/modelos/1.0.0/ \
  && rm -rf $d
```

Cada versão roda num processo próprio (o LiteParse só lê a pasta dos modelos
uma vez por processo), mantido aberto entre as requisições.
