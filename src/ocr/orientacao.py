"""
Endireita páginas digitalizadas antes do OCR.

- Imagens (.png, .jpg, ...) e páginas de PDF que são só uma imagem (scan) são
  rasterizadas e corrigidas; páginas com texto digital ficam como estão.
- Giro de 90°/180°/270°: decidido pela qualidade da leitura do OCR (página de
  lado sai como lixo). O OCR do LiteParse já desvira parte das páginas sozinho,
  então as outras posições só são testadas quando a leitura vier ruim.
- Inclinação fina (até ±10°): projeção horizontal. Com as linhas de texto
  retas, a soma de pixels escuros por linha da imagem alterna forte entre
  "texto" e "entrelinha" (variância alta).
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

EXT_IMAGEM = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DPI = 200
QUALIDADE_OK = 0.8  # leitura boa o bastante: não testa outras rotações


@dataclass
class Correcao:
    pagina: int
    angulo: float  # graus, sentido anti-horário, aplicado à página original

    def __str__(self) -> str:
        return f"pág. {self.pagina}: {self.angulo:+.1f}°"


@dataclass
class Preparado:
    caminho: Path
    correcoes: list[Correcao] = field(default_factory=list)


# ---------- geometria ----------

def _binaria(img: np.ndarray, lado_max: int = 1000) -> np.ndarray:
    """Imagem reduzida, texto branco sobre preto, sem linhas de grade longas."""
    cinza = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = lado_max / max(cinza.shape)
    if f < 1:
        cinza = cv2.resize(cinza, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    _, b = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Linhas de tabela dominariam a projeção: remove traços longos.
    h, w = b.shape
    for k in ((max(w // 15, 15), 1), (1, max(h // 15, 15))):
        linhas = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        b = cv2.subtract(b, linhas)
    return b


def _girar(img: np.ndarray, angulo: float, fundo: int | tuple = 0) -> np.ndarray:
    """Gira (anti-horário) expandindo a tela para não cortar os cantos."""
    if angulo % 360 == 0:
        return img
    if angulo % 90 == 0:
        return np.rot90(img, int(angulo // 90) % 4).copy()
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=fundo)


def _nota(b: np.ndarray) -> float:
    perfil = b.sum(axis=1, dtype=np.float64)
    return float(np.var(perfil) / (perfil.mean() ** 2 + 1e-9))


def _melhor_inclinacao(b: np.ndarray, centro: float, amplitude: float, passo: float) -> tuple[float, float]:
    angs = np.arange(centro - amplitude, centro + amplitude + 1e-9, passo)
    notas = [(_nota(_girar(b, a)), a) for a in angs]
    return max(notas)


def detectar_inclinacao(img: np.ndarray) -> float:
    """Inclinação fina (±10°, anti-horário) que deixa as linhas de texto retas."""
    b = _binaria(img)
    _, grosso = _melhor_inclinacao(b, 0, 10, 1)
    _, fino = _melhor_inclinacao(b, grosso, 1, 0.1)
    fino = round(fino, 1)
    return 0.0 if abs(fino) < 0.2 else fino


# ---------- 0° / 90° / 180° / 270° ----------

def qualidade(img: np.ndarray) -> float:
    """Confiança média do OCR × fração do texto que forma palavras/números plausíveis.

    Texto lido de lado sai como lixo ("8888888", "6°s/s"St8/"), com confiança
    menor e poucas palavras reconhecíveis.
    """
    from liteparse import LiteParse

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "p.png"
        reduz = 1600 / max(img.shape[:2])
        cv2.imwrite(str(f), cv2.resize(img, None, fx=reduz, fy=reduz, interpolation=cv2.INTER_AREA) if reduz < 1 else img)
        itens = LiteParse(ocr_backend="ocria-nano", output_format="text", quiet=True).parse(str(f)).pages[0].text_items
    textos = [t for t in itens if t.text.strip()]
    total = sum(len(t.text) for t in textos)
    if not total:
        return 0.0
    conf = sum((t.confidence or 0) * len(t.text) for t in textos) / total
    junto = " ".join(t.text for t in textos)
    plausivel = sum(map(len, re.findall(r"[A-Za-zÀ-ÿ]{3,}|\d[\d.,/-]{2,}", junto)))
    return conf * plausivel / len(junto.replace(" ", ""))


def escolher_quarto(img: np.ndarray) -> int:
    """Rotação (0/90/180/270, anti-horário) com a melhor leitura.

    O OCR do LiteParse já desvira parte das páginas sozinho, então só testa as
    outras posições quando a leitura como está vier ruim.
    """
    notas = {0: qualidade(img)}
    if notas[0] >= QUALIDADE_OK:
        return 0
    for ang in (90, 270, 180):
        notas[ang] = qualidade(_girar(img, ang))
        if notas[ang] >= QUALIDADE_OK:
            break
    return max(notas, key=notas.get)


def endireitar(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Imagem corrigida e o ângulo total aplicado (anti-horário, em -180..180)."""
    quarto = escolher_quarto(img)
    img = _girar(img, quarto)
    inclinacao = detectar_inclinacao(img)
    fundo = 255 if img.ndim == 2 else (255, 255, 255)
    img = _girar(img, inclinacao, fundo)
    angulo = (quarto + inclinacao + 180) % 360 - 180
    return img, round(angulo, 1)


# ---------- arquivos ----------

def _pagina_eh_scan(pagina) -> bool:
    import pypdfium2.raw as raw

    W, H = pagina.get_size()
    for o in pagina.get_objects():
        if o.type == raw.FPDF_PAGEOBJ_IMAGE:
            x0, y0, x1, y1 = o.get_bounds()
            if (x1 - x0) * (y1 - y0) >= 0.85 * W * H:
                return True
    return False


def preparar(caminho: Path, pasta: Path) -> Preparado:
    """Devolve o arquivo a mandar para o OCR (o original, se nada mudou)."""
    ext = caminho.suffix.lower()
    if ext in EXT_IMAGEM:
        img = cv2.imread(str(caminho), cv2.IMREAD_COLOR)
        if img is None:
            return Preparado(caminho)
        reta, ang = endireitar(img)
        if not ang:
            return Preparado(caminho)
        saida = pasta / f"{caminho.stem}_reta.png"
        cv2.imwrite(str(saida), reta)
        return Preparado(saida, [Correcao(1, ang)])

    if ext == ".pdf":
        return _preparar_pdf(caminho, pasta)
    return Preparado(caminho)


def _preparar_pdf(caminho: Path, pasta: Path) -> Preparado:
    import pypdfium2 as pdfium
    from PIL import Image

    doc = pdfium.PdfDocument(str(caminho))
    novas: dict[int, Path] = {}
    correcoes: list[Correcao] = []
    for i, pagina in enumerate(doc):
        if not _pagina_eh_scan(pagina):
            continue
        img = cv2.cvtColor(np.array(pagina.render(scale=DPI / 72).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
        reta, ang = endireitar(img)
        if not ang:
            continue
        f = pasta / f"{caminho.stem}_p{i + 1}.pdf"
        Image.fromarray(cv2.cvtColor(reta, cv2.COLOR_BGR2RGB)).save(f, resolution=DPI)
        novas[i] = f
        correcoes.append(Correcao(i + 1, ang))

    if not novas:
        return Preparado(caminho)

    # Remonta: páginas corrigidas no lugar das originais, o resto intacto.
    saida = pdfium.PdfDocument.new()
    for i in range(len(doc)):
        if i in novas:
            saida.import_pages(pdfium.PdfDocument(str(novas[i])))
        else:
            saida.import_pages(doc, [i])
    destino = pasta / f"{caminho.stem}_reto.pdf"
    saida.save(str(destino))
    return Preparado(destino, correcoes)
