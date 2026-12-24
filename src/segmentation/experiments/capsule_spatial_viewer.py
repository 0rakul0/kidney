"""Offline, native-pixel viewer for the exploratory G6h.3c spatial audit.

The producer owns the scientific measurements.  This module validates and
displays its arrays and tables; it does not aggregate seeds, select models,
alter predictions, or contact any service.  PNG assets are lossless, indexed,
and content-addressed so the same image or mask is stored only once.

The browser only draws PNGs.  It never reads pixels back from a canvas, which
also allows ordinary ``file://`` use without a local web server.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import numbers
import os
from pathlib import Path
import re
import tempfile
from typing import Mapping


SCHEMA = 1
TRANSITION_LEGEND = {
    0: 'Sem transição cortical classificada',
    1: 'Ganho cortical correto dentro da cápsula base',
    2: 'Acerto cortical perdido dentro da cápsula base',
    3: 'Novo erro cortical conhecido dentro da cápsula base',
    4: 'Erro cortical conhecido removido dentro da cápsula base',
    5: 'Córtex correto recuperado na faixa nova',
    6: 'Novo erro cortical conhecido na faixa nova',
    7: 'Mudança cortical em área desconhecida dentro da base',
    8: 'Córtex predito em área desconhecida da faixa nova',
    9: 'Córtex manual não recuperado na faixa nova',
}
TRANSITION_COLORS = {
    0: (0, 0, 0), 1: (0, 190, 110), 2: (225, 55, 65),
    3: (245, 125, 35), 4: (45, 175, 220), 5: (150, 235, 40),
    6: (225, 70, 195), 7: (180, 180, 180), 8: (155, 130, 220),
    9: (255, 220, 40),
}
LABEL_LEGEND = {0: 'Sem classe interna', 1: 'Córtex', 2: 'Medula', 3: 'CEC'}
LABEL_COLORS = {0: (0, 0, 0), 1: (45, 200, 225),
                2: (250, 165, 55), 3: (190, 105, 235)}
_ASSET_RE = re.compile(r'assets/[0-9a-f]{64}\.png\Z')
_ASSET_CACHE = {}


def _json_value(value):
    """Copy JSON-like values, preserving missingness and rejecting objects."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError('JSON metadata keys must be strings')
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    # NumPy bool_ is neither bool nor numbers.Integral.
    if type(value).__module__ == 'numpy' and hasattr(value, 'item'):
        return _json_value(value.item())
    raise TypeError('Viewer metadata must contain JSON values, not %s' % type(value).__name__)


def _json_script(value):
    encoded = json.dumps(_json_value(value), ensure_ascii=False,
                         allow_nan=False, separators=(',', ':'))
    return (encoded.replace('&', '\\u0026').replace('<', '\\u003c')
            .replace('>', '\\u003e').replace('\u2028', '\\u2028')
            .replace('\u2029', '\\u2029'))


def _metadata(metadata, case_id):
    result = _json_value(metadata)
    if not isinstance(result, dict):
        raise TypeError('metadata must be a mapping')
    for target, aliases in (
        ('exam_id', ('exam_id', 'exam')),
        ('model', ('inner_model', 'model')),
        ('candidate', ('candidate', 'capsule', 'capsule_model', 'arm')),
        ('reader', ('reader', 'reference')),
    ):
        result[target] = next((result[key] for key in aliases
                               if result.get(key) is not None), None)
    if isinstance(result['model'], str) and '__' in result['model']:
        inner, arm = result['model'].rsplit('__', 1)
        if arm in ('native04', 'prob_035', 'prob_030', 'band_only'):
            result['model'] = inner
            if result['candidate'] is None:
                result['candidate'] = arm
    result.setdefault('seed', None)
    result.setdefault('filename', case_id)
    return result


def _array(value, name, shape, maximum, *, binary=False):
    import numpy as np
    array = np.asarray(value)
    if array.ndim != 2 or tuple(array.shape) != tuple(shape):
        raise ValueError('%s must have the native image shape %r' % (name, shape))
    if array.dtype.kind not in ('b', 'u', 'i'):
        raise ValueError('%s must contain integer labels' % name)
    if array.size and (int(array.min()) < 0 or int(array.max()) > maximum):
        raise ValueError('%s labels must be between 0 and %d' % (name, maximum))
    return np.ascontiguousarray(array, dtype=np.bool_ if binary else np.uint8)


def _outline(mask):
    """Interior 4-neighbour boundary; no resizing or wrapping at borders."""
    import numpy as np
    current = np.asarray(mask, dtype=bool)
    interior = np.zeros_like(current)
    if min(current.shape) > 2:
        interior[1:-1, 1:-1] = (current[1:-1, 1:-1] & current[:-2, 1:-1]
                               & current[2:, 1:-1] & current[1:-1, :-2]
                               & current[1:-1, 2:])
    return (current & ~interior).astype(np.uint8)


def _expected_changes(base_pred, pred, base_cap, cap, ref, manual):
    """Validate the supplied code meanings without changing the producer map."""
    import numpy as np
    changes = np.zeros(pred.shape, dtype=np.uint8)
    old, new, correct = base_pred == 1, pred == 1, ref == 1
    unknown = manual & (ref == 0)
    known_other = ~manual | (ref == 2) | (ref == 3)
    gain, loss = base_cap & ~old & new, base_cap & old & ~new
    band = cap & ~base_cap
    for code, selected in (
        (1, gain & correct), (2, loss & correct), (3, gain & known_other),
        (4, loss & known_other), (5, band & new & correct),
        (6, band & new & known_other), (7, (gain | loss) & unknown),
        (8, band & new & unknown), (9, band & ~new & correct),
    ):
        changes[selected] = code
    return changes


def _palette(kind):
    if kind == 'labels':
        return LABEL_COLORS
    if kind == 'changes':
        return TRANSITION_COLORS
    if kind in ('sectors', 'sector_edges'):
        return {0: (0, 0, 0), 1: (65, 180, 240), 2: (255, 220, 40), 3: (235, 135, 190)}
    color = {'base_edge': (65, 205, 240), 'candidate_edge': (255, 255, 255),
             'manual_edge': (255, 255, 255), 'band': (255, 195, 50),
             'unknown': (175, 175, 175), 'mask': (255, 255, 255)}[kind]
    return {0: (0, 0, 0), 1: color}


def _write_asset(out, array, kind):
    import numpy as np
    from PIL import Image
    data = np.ascontiguousarray(array, dtype=np.uint8)
    specification = dict(schema=SCHEMA, kind=kind, shape=list(data.shape),
                         palette=None if kind == 'gray' else _palette(kind))
    digest = hashlib.sha256(json.dumps(specification, sort_keys=True).encode('utf-8')
                            + b'\0' + data.tobytes()).hexdigest()
    assets = Path(out) / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    if assets.is_symlink():
        raise ValueError('The assets directory must not be a symbolic link')
    destination = assets / (digest + '.png')
    if destination.is_symlink():
        raise ValueError('An asset must not be a symbolic link')
    cache_key = str(destination.resolve())
    if destination.exists():
        stat = destination.stat()
        marker = (stat.st_size, stat.st_mtime_ns)
        if _ASSET_CACHE.get(cache_key) != marker:
            with Image.open(destination) as existing:
                expected_mode = 'L' if kind == 'gray' else 'P'
                if existing.mode != expected_mode or not np.array_equal(np.asarray(existing), data):
                    raise ValueError('Existing content-addressed PNG is inconsistent')
                if kind != 'gray':
                    palette = existing.getpalette()
                    if existing.info.get('transparency') != 0 or any(
                        palette[3 * index:3 * index + 3] != list(color)
                        for index, color in _palette(kind).items()
                    ):
                        raise ValueError('Existing PNG palette is inconsistent')
            _ASSET_CACHE[cache_key] = marker
        return 'assets/' + destination.name
    image = Image.fromarray(data)
    if kind != 'gray':
        image = image.convert('P')
        palette = [0] * 768
        for index, color in _palette(kind).items():
            palette[index * 3:index * 3 + 3] = color
        image.putpalette(palette)
        image.info['transparency'] = 0
    handle = tempfile.NamedTemporaryFile(dir=assets, suffix='.tmp', delete=False)
    temporary = Path(handle.name)
    handle.close()
    try:
        image.save(temporary, format='PNG', optimize=True, compress_level=9)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    stat = destination.stat()
    _ASSET_CACHE[cache_key] = (stat.st_size, stat.st_mtime_ns)
    return 'assets/' + destination.name


def write_case(out, case_id, image, base_pred, pred, base_cap, cap, ref,
               manual, sectors, change_map, metadata):
    """Write deduplicated assets and return a JSON record for one comparison.

    All arrays retain the exact native H x W shape.  Anatomical labels are
    0/1/2/3 = no internal class/cortex/medulla/CEC.  ``ref``, ``manual`` and
    ``change_map`` must all be None for an absent reader.  The map otherwise
    follows TRANSITION_LEGEND exactly and is validated against the masks.

    Metadata accepts exam_id (or exam), model (or inner_model), candidate
    (or capsule), reader, seed, filename, metrics and availability annotations.
    Metadata is displayed as text and is never used to construct a path.
    """
    import numpy as np
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 2 or not all(image.shape):
        raise ValueError('image must be nonempty native grayscale uint8')
    if not isinstance(case_id, str):
        raise TypeError('case_id must be a string')
    shape = image.shape
    base_pred = _array(base_pred, 'base_pred', shape, 3)
    pred = _array(pred, 'pred', shape, 3)
    base_cap = _array(base_cap, 'base_cap', shape, 1, binary=True)
    cap = _array(cap, 'cap', shape, 1, binary=True)
    if np.any(base_cap & ~cap):
        raise ValueError('Candidate capsule must contain the baseline capsule')
    if np.any(base_pred[~base_cap]) or np.any(pred[~cap]):
        raise ValueError('Prediction outside its capsule')
    if any(value is None for value in (ref, manual, change_map)):
        if not all(value is None for value in (ref, manual, change_map)):
            raise ValueError('Absent reference requires ref, manual and change_map all None')
        reference_available = False
    else:
        reference_available = True
        ref = _array(ref, 'ref', shape, 3)
        manual = _array(manual, 'manual', shape, 1, binary=True)
        change_map = _array(change_map, 'change_map', shape, 9)
        if np.any(ref[~manual]):
            raise ValueError('Reference labels outside the manual capsule')
        if not np.array_equal(change_map, _expected_changes(base_pred, pred, base_cap, cap, ref, manual)):
            raise ValueError('change_map does not match transition label meanings')
    if sectors is None:
        sectors = np.zeros(shape, dtype=np.uint8)
    sectors = _array(sectors, 'sectors', shape, 3)
    sector_edges = np.zeros(shape, dtype=np.uint8)
    for sector in (1, 2, 3):
        sector_edges[_outline(sectors == sector).astype(bool)] = sector
    meta = _metadata(metadata, case_id)
    arrays = {
        'image': (image, 'gray'), 'base_pred': (base_pred, 'labels'),
        'pred': (pred, 'labels'), 'base_cap': (base_cap, 'mask'),
        'cap': (cap, 'mask'), 'base_outline': (_outline(base_cap), 'base_edge'),
        'candidate_outline': (_outline(cap), 'candidate_edge'),
        'band': (cap & ~base_cap, 'band'), 'sectors': (sectors, 'sectors'),
        'sector_outline': (sector_edges, 'sector_edges'),
    }
    if reference_available:
        arrays.update(ref=(ref, 'labels'), manual=(manual, 'mask'),
                      manual_outline=(_outline(manual), 'manual_edge'),
                      reference_unknown=(manual & (ref == 0), 'unknown'),
                      changes=(change_map, 'changes'))
    assets = {key: _write_asset(out, data, kind) for key, (data, kind) in arrays.items()}
    record = dict(case_id=case_id, metadata=meta, shape=list(shape), assets=assets,
                  reference_available=reference_available,
                  geometry_available=bool(np.any(sectors)),
                  transition_counts={str(code): int(np.count_nonzero(change_map == code))
                                     if reference_available else None for code in TRANSITION_LEGEND})
    identity = json.dumps(dict(case_id=case_id, metadata=meta, assets=assets),
                          sort_keys=True, ensure_ascii=False, allow_nan=False)
    record['record_id'] = hashlib.sha256(identity.encode('utf-8')).hexdigest()
    return record


def write_viewer(out, records, exam_rows, descriptor_rows, protocol):
    """Create viewer.html; records and supplied tables are displayed verbatim.

    Filters use the case dimensions.  Exam tables are explicitly distinguished
    from single-seed image comparisons: no client-side aggregation is done.
    Missing numeric values remain None / ``indisponível``.  Row schemas may be
    wide or long; keys are shown so a producer's units and denominators remain
    visible.  A local PNG asset whitelist prevents injected external URLs.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = _json_value(list(records))
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get('metadata'), dict):
            raise ValueError('Invalid case record')
        if not isinstance(record.get('assets'), dict):
            raise ValueError('Case assets must be a mapping')
        for relative in record['assets'].values():
            if not isinstance(relative, str) or not _ASSET_RE.fullmatch(relative):
                raise ValueError('Unsafe viewer asset path')
            asset = out / relative
            if asset.is_symlink() or not asset.is_file():
                raise ValueError('Missing or unsafe viewer asset: ' + relative)
    payload = dict(schema=SCHEMA, records=records, exam_rows=list(exam_rows),
                   descriptor_rows=list(descriptor_rows), protocol=protocol,
                   transition_legend={str(k): v for k, v in TRANSITION_LEGEND.items()},
                   transition_colors={str(k): v for k, v in TRANSITION_COLORS.items()},
                   label_legend={str(k): v for k, v in LABEL_LEGEND.items()},
                   label_colors={str(k): v for k, v in LABEL_COLORS.items()})
    document = (_HTML.replace('__TITLE__', html.escape('G6h.3c · Auditoria espacial por exame'))
                .replace('__PAYLOAD__', _json_script(payload)))
    destination = out / 'viewer.html'
    destination.write_text(document, encoding='utf-8')
    return None


_HTML = r'''<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file: data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>__TITLE__</title><style>
:root{color-scheme:light;--ink:#172b43;--muted:#52677c;--line:#d6e0e9;--accent:#126b88;--paper:#f2f6f9}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--paper);color:var(--ink)}
header{padding:24px clamp(16px,3vw,48px);background:#142d45;color:white}h1{margin:0 0 8px;font-size:clamp(23px,3vw,32px)}header p{margin:5px 0;max-width:1100px;color:#e1edf6}
main{padding:20px clamp(12px,2vw,32px)}h2{font-size:20px;margin:0 0 12px}h3{font-size:16px;margin:0 0 8px}.box{padding:16px;background:white;border:1px solid var(--line);border-radius:10px;margin:0 0 16px}
.filters{display:grid;grid-template-columns:repeat(5,minmax(120px,1fr)) 2fr;gap:12px}.control label{display:block;font-size:12px;text-transform:uppercase;font-weight:700;letter-spacing:.04em;color:var(--muted);margin-bottom:5px}
select,input,button{font:inherit}select,input[type=search]{width:100%;min-height:40px;padding:8px;border:1px solid #b9cad6;border-radius:5px;background:white;color:var(--ink)}
button{padding:8px 13px;border:1px solid #a6bbc9;border-radius:6px;background:white;color:var(--ink);cursor:pointer}button:hover,button.active{background:#dceff4;border-color:var(--accent)}button:disabled{opacity:.5;cursor:default}
.toolbar{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:12px}.toolbar select{width:auto}.muted{color:var(--muted)}.notice{padding:10px 13px;background:#fff6da;border-left:4px solid #c89212;border-radius:3px;margin:10px 0}
.workspace{display:grid;grid-template-columns:290px minmax(0,1fr);gap:16px}.cases{max-height:650px;overflow:auto;display:flex;flex-direction:column;gap:7px}.case{width:100%;text-align:left;overflow-wrap:anywhere;font-size:12px}.case strong{display:block;font-size:14px}.case small{display:block;color:var(--muted)}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.panel{margin:0;min-width:0;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:#08101b}.panel figcaption{background:#eaf1f6;color:var(--ink);padding:7px 10px;font-weight:650;font-size:13px}.canvas-wrap{min-height:100px;display:grid;place-items:center}.panel canvas{display:block;width:100%;height:auto;image-rendering:auto}.panel .unavailable{color:#e6e6e6;padding:30px 12px;text-align:center}
.legend{display:flex;flex-wrap:wrap;gap:8px 20px;margin:9px 0;font-size:12px}.legend span{display:inline-flex;align-items:center;gap:6px}.swatch{width:13px;height:13px;display:inline-block;border:1px solid #667;flex:none}.transition-legend{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px 16px}.transition-legend span{align-items:flex-start}.summary{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:13px}.summary span{padding:3px 0}
.table-wrap{overflow:auto;max-height:500px;border:1px solid var(--line)}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;vertical-align:top;padding:7px 10px;border-bottom:1px solid var(--line);max-width:420px;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e8f0f5;font-weight:650;white-space:nowrap}tbody tr:nth-child(even){background:#f7fafc}.num{font-variant-numeric:tabular-nums}.empty{padding:18px;color:var(--muted)}details summary{cursor:pointer;font-weight:650}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:360px;overflow:auto;font-size:12px}#status{font-size:13px}.hidden{display:none!important}.error{background:#ffe4e3;border-left-color:#bd3030}
@media(max-width:1100px){.filters{grid-template-columns:repeat(3,minmax(120px,1fr))}.panels{grid-template-columns:repeat(2,minmax(0,1fr))}.workspace{grid-template-columns:240px minmax(0,1fr)}}
@media(max-width:720px){.filters{grid-template-columns:repeat(2,minmax(100px,1fr))}.workspace{grid-template-columns:1fr}.cases{max-height:220px}.panels{grid-template-columns:1fr}.transition-legend{grid-template-columns:1fr}header{padding:20px 16px}}
</style></head><body>
<header><h1>G6h.3c · Auditoria espacial por exame</h1><p>Compare a cápsula base com cada candidata e localize ganhos, perdas e regiões sem anotação. Os modelos permanecem congelados.</p><p>Exames são as unidades independentes. Seeds representam repetições do mesmo modelo; imagens e leitores permanecem identificados. Perfil exploratório, sem diagnóstico de fibrose.</p></header>
<main><section class="box"><div class="filters" id="filters"></div><div class="toolbar"><label>Ordenação <select id="sort"><option value="identity">Exame e comparação</option><option value="gain">Ganho correto na base (exame)</option><option value="loss">Perda de acerto na base (exame)</option><option value="metric">Métrica por exame</option></select></label><label>Métrica <select id="metric"></select></label><label><input id="descending" type="checkbox" checked> Maior primeiro</label><button id="reset" type="button">Limpar filtros</button></div><p id="status" aria-live="polite"></p></section>
<div class="workspace"><aside class="box"><h2>Comparações</h2><div id="cases" class="cases"></div><div class="toolbar"><button id="previous" type="button">Anterior</button><button id="next" type="button">Próxima</button></div><p class="muted" id="case-page"></p></aside>
<section class="box"><h2 id="case-title">Selecione uma comparação</h2><div id="case-summary" class="summary"></div><div id="case-notice"></div><div class="toolbar"><label>Opacidade <input id="opacity" type="range" min="0" max="100" value="55"></label><label><input id="show-sectors" type="checkbox"> Setores fixos</label><label><input id="show-outlines" type="checkbox" checked> Contornos</label></div><p class="muted" id="geometry-note"></p><div class="panels" id="panels"></div><div id="anatomy-legend" class="legend"></div><details open><summary>Legenda das transições corticais</summary><div id="change-legend" class="legend transition-legend"></div></details><details><summary>Metadados da comparação</summary><pre id="case-metadata"></pre></details></section></div>
<section class="box"><h2>Efeitos por exame</h2><p class="muted">Linhas fornecidas pelo produtor, sem nova agregação no navegador. Quando a tabela integra seeds, trocar o seed da imagem não cria outro exame nem altera essa estimativa. Os denominadores e o tipo de agregação permanecem nas colunas.</p><div id="exam-table"></div></section>
<section class="box"><h2>Descritores e efeitos pareados</h2><p class="muted">Valores ausentes aparecem como “indisponível”; não são convertidos em zero. Nas linhas por imagem, delta_absolute_error é a variação do erro absoluto daquela comparação; nas linhas agregadas, ΔMAE é a variação do erro médio. Valores negativos favorecem a candidata. Este painel reúne os descritores selecionados pelo produtor; os CSVs conservam o conjunto completo de 41 medidas.</p><div class="toolbar"><label>Grupo <select id="descriptor-group"><option value="focus">Setor 2 e near_05</option><option value="all">Todos os descritores deste painel</option><option value="global">Globais</option><option value="sector_1">Setor 1</option><option value="sector_2">Setor 2</option><option value="sector_3">Setor 3</option><option value="near_05">near_05</option></select></label></div><div id="descriptor-table"></div></section>
<section class="box"><h2>Indisponibilidade e leitores</h2><p class="muted">Este quadro conserva valores ou referências ausentes e linhas fora da coorte comum. common_eligible=false pode ocorrer mesmo com medidas locais válidas, quando outra combinação não tem a medida. A ausência de A2 não é uma anotação negativa e não permite avaliar erro contra esse leitor.</p><div id="missing-table"></div></section>
<section class="box"><details><summary>Protocolo e definições</summary><pre id="protocol"></pre></details><p class="muted">Visualizador local: mantenha este HTML junto à pasta assets. Nenhum dado é enviado pela página. As matrizes são preservadas na resolução original; a escala de tela é responsiva.</p></section></main>
<script id="audit-data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('audit-data').textContent);
const $=id=>document.getElementById(id), ALL='__all__';
const missing=v=>v===null||v===undefined||v==='';
const textValue=v=>missing(v)?'indisponível':typeof v==='object'?JSON.stringify(v):typeof v==='number'?(Number.isFinite(v)?new Intl.NumberFormat('pt-BR',{maximumFractionDigits:6}).format(v):'indisponível'):String(v);
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
function canonical(row){let model=row.inner_model??row.model??null,candidate=row.candidate??row.capsule??row.capsule_model??row.arm??null;if(typeof model==='string'&&/__(?:native04|prob_035|prob_030|band_only)$/.test(model)){const p=model.lastIndexOf('__');candidate=candidate??model.slice(p+2);model=model.slice(0,p);}return {exam_id:row.exam_id??row.exam??null,model,candidate,reader:row.reader??row.reference??null,seed:row.seed??null,filename:row.filename??null};}
const dimensions=[['exam_id','Exame'],['model','Modelo interno'],['candidate','Cápsula candidata'],['reader','Leitor'],['seed','Seed']];
const selectors={};let filtered=[],selected=null,page=0,renderVersion=0;const PAGE_SIZE=120, assetCache=new Map();
function indexed(rows){const index=new Map();for(const row of rows){const key=canonical(row),exam=missing(key.exam_id)?'':String(key.exam_id);if(!index.has(exam))index.set(exam,[]);index.get(exam).push({row,key});}return index;}
const examRows=indexed(DATA.exam_rows), descriptorRows=indexed(DATA.descriptor_rows), metricCache=new Map();
function allowedDimension(a,b,dimension){if(missing(a))return true;if(dimension==='reader'&&String(a).startsWith(String(b)+'__'))return true;return String(a)===String(b);}
function matchingRows(index,record){if(!record)return [];const key=canonical(record.metadata),exam=missing(key.exam_id)?'':String(key.exam_id);const rows=(index.get(exam)||[]).concat(exam?(index.get('')||[]):[]);return rows.filter(item=>dimensions.every(([dimension])=>allowedDimension(item.key[dimension],key[dimension],dimension))&&allowedDimension(item.key.filename,key.filename,'filename')).map(item=>item.row);}
function metricValues(row){if(typeof row.metric==='string'&&typeof row.value==='number')return [[row.metric,row.value]];return Object.entries(row).filter(([k,v])=>typeof v==='number'&&!['seed','schema','sector','n_images','n_exams','n_seeds','n_valid_images','n_valid_exams'].includes(k));}
const metricNames=[...new Set(DATA.exam_rows.flatMap(r=>metricValues(r).map(x=>x[0])))].sort();
for(const name of metricNames){const option=el('option',name);option.value=name;$('metric').append(option);}
if(!metricNames.length){const option=el('option','Sem métrica por exame');option.value='';$('metric').append(option);}
const gainNames=['inside_true_positive_gain_px','correct_gain_px','correct_gain_inside_px','correct_cortex_gain_px','cortex_correct_gained_px','new_true_positive_px','new_cortex_cortex_px','new_cortex_recovered_fraction'];
const lossNames=['inside_true_positive_loss_px','correct_loss_px','correct_loss_inside_px','lost_correct_cortex_px','cortex_correct_lost_px','cortex_lost_inside_base_px'];
function metricFor(record,name){const key=record.record_id+'|'+name;if(metricCache.has(key))return metricCache.get(key);const rows=matchingRows(examRows,record).filter(row=>missing(row.sector)||Number(row.sector)===0);let value=null;for(const row of rows){if(row.metric===name&&typeof row.value==='number'){value=row.value;break;}if(typeof row[name]==='number'){value=row[name];break;}}metricCache.set(key,value);return value;}
function chosenMetric(kind){if(kind==='metric')return $('metric').value;const names=kind==='gain'?gainNames:lossNames;return names.find(name=>metricNames.includes(name))||'';}
function sortScore(record){return metricFor(record,chosenMetric($('sort').value));}
function identity(record){return dimensions.map(([k])=>textValue(record.metadata[k])).concat([record.case_id]).join('|');}
for(const [key,title]of dimensions){const control=el('div',undefined,'control'),label=el('label',title),select=el('select');select.id='filter-'+key;label.htmlFor=select.id;const all=el('option','Todos');all.value=ALL;select.append(all);const values=[...new Set(DATA.records.map(r=>missing(r.metadata[key])?'':String(r.metadata[key])))].sort((a,b)=>a.localeCompare(b,'pt-BR',{numeric:true}));for(const value of values){const option=el('option',value||'indisponível');option.value=value;select.append(option);}select.addEventListener('change',()=>{page=0;filterRecords();});selectors[key]=select;control.append(label,select);$('filters').append(control);}
const searchBox=el('div',undefined,'control'),searchLabel=el('label','Buscar exame, imagem ou anotação'),search=el('input');search.type='search';search.id='search';searchLabel.htmlFor='search';search.placeholder='Digite para filtrar';search.addEventListener('input',()=>{page=0;filterRecords();});searchBox.append(searchLabel,search);$('filters').append(searchBox);
function filterRecords(){const query=search.value.toLocaleLowerCase('pt-BR');filtered=DATA.records.filter(r=>dimensions.every(([k])=>selectors[k].value===ALL||(missing(r.metadata[k])?'':String(r.metadata[k]))===selectors[k].value)&&(!query||(r.case_id+' '+JSON.stringify(r.metadata)).toLocaleLowerCase('pt-BR').includes(query)));const kind=$('sort').value,sign=$('descending').checked?-1:1;filtered.sort((a,b)=>{if(kind!=='identity'){const va=sortScore(a),vb=sortScore(b);if(missing(va)!==missing(vb))return missing(va)?1:-1;if(!missing(va)&&va!==vb)return sign*(va-vb);}return identity(a).localeCompare(identity(b),'pt-BR',{numeric:true});});const exams=new Set(filtered.map(r=>r.metadata.exam_id).filter(v=>!missing(v)));$('status').textContent=filtered.length+' comparações visuais em '+exams.size+' exames identificados. '+(kind!=='identity'&&!chosenMetric(kind)?'A métrica de ordenação não está disponível; ordem por identificação.':'Ordenação de métricas usa as linhas por exame, sem somar seeds.');if(!filtered.includes(selected))selected=filtered[0]||null;page=Math.min(page,Math.max(0,Math.ceil(filtered.length/PAGE_SIZE)-1));renderCases();renderSelected();}
function renderCases(){const area=$('cases');area.replaceChildren();const shown=filtered.slice(page*PAGE_SIZE,(page+1)*PAGE_SIZE);for(const record of shown){const button=el('button',undefined,'case'+(record===selected?' active':''));button.type='button';button.append(el('strong','Exame '+textValue(record.metadata.exam_id)),el('span',record.case_id),el('small',[record.metadata.model,record.metadata.candidate,record.metadata.reader,'seed '+textValue(record.metadata.seed)].map(textValue).join(' · ')));if($('sort').value!=='identity')button.append(el('small',chosenMetric($('sort').value)+': '+textValue(sortScore(record))));button.addEventListener('click',()=>{selected=record;renderCases();renderSelected();});area.append(button);}if(!shown.length)area.append(el('p','Nenhuma comparação corresponde aos filtros.','empty'));$('previous').disabled=page===0;$('next').disabled=(page+1)*PAGE_SIZE>=filtered.length;$('case-page').textContent=filtered.length?'Página '+(page+1)+' de '+Math.ceil(filtered.length/PAGE_SIZE):'';}
function loadAsset(path){if(!/^assets\/[0-9a-f]{64}\.png$/.test(path))return Promise.reject(new Error('Caminho de imagem inválido'));if(assetCache.has(path))return assetCache.get(path);const pending=new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(new Error('Não foi possível abrir um PNG local. Mantenha a pasta assets junto ao HTML.'));img.src=path;});assetCache.set(path,pending);if(assetCache.size>90)assetCache.delete(assetCache.keys().next().value);return pending;}
async function drawPanel(canvas,record,layers,version){const context=canvas.getContext('2d');canvas.width=record.shape[1];canvas.height=record.shape[0];context.imageSmoothingEnabled=false;const original=await loadAsset(record.assets.image);if(version!==renderVersion)return;context.drawImage(original,0,0);for(const [name,alpha]of layers){if(!record.assets[name])continue;const img=await loadAsset(record.assets[name]);if(version!==renderVersion)return;context.globalAlpha=alpha;context.drawImage(img,0,0);}context.globalAlpha=1;}
function legendItem(color,label){const span=el('span'),swatch=el('i',undefined,'swatch');swatch.style.backgroundColor='rgb('+color.join(',')+')';span.append(swatch,document.createTextNode(label));return span;}
function renderLegends(record){$('anatomy-legend').replaceChildren();for(const code of ['1','2','3'])$('anatomy-legend').append(legendItem(DATA.label_colors[code],code+' · '+DATA.label_legend[code]));$('anatomy-legend').append(legendItem([175,175,175],'Cinza: região manual sem classe anotada'));$('anatomy-legend').append(legendItem([65,205,240],'Contorno azul: cápsula base'));$('anatomy-legend').append(legendItem([255,255,255],'Contorno branco: cápsula candidata ou manual'));$('change-legend').replaceChildren();for(const [code,label]of Object.entries(DATA.transition_legend)){const count=record?record.transition_counts[code]:null;$('change-legend').append(legendItem(DATA.transition_colors[code],code+' · '+label+' ('+textValue(count)+' px)'));}}
function table(target,rows){const container=$(target);container.replaceChildren();if(!rows.length){container.append(el('p','Nenhuma linha disponível para esta seleção.','empty'));return;}const preferred=['exam_id','exam','filename','model','inner_model','candidate','capsule','reader','reference','seed','feature','metric','unit','n_images','n_exams','n_valid_images','n_valid_exams','baseline','candidate_value','delta','delta_mae','value','reason','status'];const all=[...new Set(rows.flatMap(Object.keys))];const keys=preferred.filter(k=>all.includes(k)).concat(all.filter(k=>!preferred.includes(k)).sort());const wrap=el('div',undefined,'table-wrap'),tbl=el('table'),head=el('thead'),headrow=el('tr'),body=el('tbody');for(const key of keys)headrow.append(el('th',key));head.append(headrow);for(const row of rows.slice(0,500)){const tr=el('tr');for(const key of keys)tr.append(el('td',textValue(row[key]),typeof row[key]==='number'?'num':''));body.append(tr);}tbl.append(head,body);wrap.append(tbl);container.append(wrap);if(rows.length>500)container.append(el('p','Mostrando 500 de '+rows.length+' linhas. Refine os filtros; os arquivos CSV preservam todas as linhas.','muted'));}
function featureName(row){return String(row.feature??row.descriptor??row.metric??'');}
function renderTables(){const ex=matchingRows(examRows,selected),ds=matchingRows(descriptorRows,selected),group=$('descriptor-group').value;const visible=ds.filter(r=>{const f=featureName(r);if(group==='all')return true;if(group==='focus')return f.includes('sector_2')||f.includes('near_05');if(group==='global')return !f.includes('sector_')&&!f.includes('near_05');return f.includes(group);});table('exam-table',ex);table('descriptor-table',visible);const unavailable=ds.filter(r=>Object.values(r).some(v=>v===null)||r.available===false||r.reference_available===false||r.common_eligible===false||r.paired_eligible===false||['unavailable','missing','partial','invalid'].some(k=>String(r.status??r.availability??r.reason??'').toLowerCase().includes(k)));const notes=[];if(selected){if(!selected.reference_available)notes.push({exam_id:selected.metadata.exam_id,reader:selected.metadata.reader,status:'Leitor ausente',reason:'Sem referência: avaliação de erro indisponível'});if(!selected.geometry_available)notes.push({exam_id:selected.metadata.exam_id,status:'Geometria setorial indisponível'});const matching=DATA.records.filter(r=>r.metadata.exam_id===selected.metadata.exam_id&&r.metadata.filename===selected.metadata.filename);if(!matching.some(r=>r.metadata.reader==='A2'&&r.reference_available))notes.push({exam_id:selected.metadata.exam_id,filename:selected.metadata.filename,reader:'A2',status:'A2 ausente neste caso',reason:'Não há referência A2 entre os registros desta imagem'});if(selected.metadata.availability)notes.push({exam_id:selected.metadata.exam_id,status:'Disponibilidade informada',detail:selected.metadata.availability});}table('missing-table',notes.concat(unavailable));}
function renderSelected(){const record=selected;renderVersion++;const version=renderVersion;$('panels').replaceChildren();$('case-summary').replaceChildren();$('case-notice').replaceChildren();if(!record){$('case-title').textContent='Nenhuma comparação selecionada';$('geometry-note').textContent='';$('case-metadata').textContent='';renderLegends(null);renderTables();return;}$('case-title').textContent='Exame '+textValue(record.metadata.exam_id)+' · '+record.case_id;for(const [key,title]of dimensions)$('case-summary').append(el('span',title+': '+textValue(record.metadata[key])));$('case-metadata').textContent=JSON.stringify(record.metadata,null,2);if(!record.reference_available)$('case-notice').append(el('p','Referência '+textValue(record.metadata.reader)+' ausente. O painel manual e a avaliação de transições estão indisponíveis.','notice'));$('geometry-note').textContent=record.shape[1]+' × '+record.shape[0]+' pixels nativos. '+(record.geometry_available?'Setores fixados pela cápsula native04; setor 2 em amarelo.':'Geometria setorial indisponível.');const alpha=Number($('opacity').value)/100,outlines=$('show-outlines').checked,sectors=$('show-sectors').checked;const definitions=[['Imagem original',[]],['Referência manual',[['reference_unknown',alpha*.65],['ref',alpha],...(outlines?[['manual_outline',1]]:[])]],['Segmentação base · native04',[['base_pred',alpha],...(outlines?[['base_outline',1]]:[])]],['Segmentação candidata',[['pred',alpha],...(outlines?[['candidate_outline',1]]:[])]],['Faixa nova da cápsula',[['band',alpha],...(outlines?[['base_outline',1],['candidate_outline',1]]:[])]],['Transições corticais',[['changes',Math.max(alpha,.25)],...(outlines?[['base_outline',.8],['candidate_outline',.8]]:[])]]];for(let i=0;i<definitions.length;i++){const [title,layers]=definitions[i],figure=el('figure',undefined,'panel'),caption=el('figcaption',title),body=el('div',undefined,'canvas-wrap');figure.append(caption,body);$('panels').append(figure);if(!record.reference_available&&(i===1||i===5)){body.append(el('div','Indisponível: leitor sem anotação.','unavailable'));continue;}const canvas=el('canvas');canvas.setAttribute('aria-label',title);body.append(canvas);const composed=layers.concat(sectors&&record.geometry_available&&i!==0?[['sector_outline',1]]:[]);drawPanel(canvas,record,composed,version).catch(error=>{if(version!==renderVersion)return;body.replaceChildren(el('p',error.message,'unavailable'));});}renderLegends(record);renderTables();}
$('previous').addEventListener('click',()=>{page--;renderCases();});$('next').addEventListener('click',()=>{page++;renderCases();});for(const id of ['sort','metric','descending'])$(id).addEventListener('change',()=>{page=0;filterRecords();});for(const id of ['opacity','show-sectors','show-outlines'])$(id).addEventListener('input',renderSelected);$('descriptor-group').addEventListener('change',renderTables);$('reset').addEventListener('click',()=>{for(const select of Object.values(selectors))select.value=ALL;search.value='';$('sort').value='identity';page=0;filterRecords();});$('protocol').textContent=JSON.stringify(DATA.protocol,null,2);filterRecords();
</script></body></html>'''
