"""Batch extraction of structured fields from renal ultrasound reports.

The lexical path is deterministic and local. The local/cloud paths ask an LLM
for the same strict schema, but every result remains pending human review.
Original text and evidence snippets are always retained.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from .clinical_notes import (
    _is_negated,
    _is_uncertain,
    _local_laterality,
    _sentence_context,
    fold,
    normalize_note,
)
from .schemas import ExtractedField, ReportAIOutput, ReportExtraction


REPORT_SUFFIXES = {'.txt', '.md', '.json', '.csv'}


FIELD_PATTERNS = {
    'chronic_kidney_disease': (
        r'\b(?:doenca renal cronica|drc|chronic kidney disease|ckd|'
        r'insuficiencia renal cronica|insuficiencia renal)\b',
        'doenca renal cronica',
    ),
    'fibrosis_ifta': (
        r'\b(?:fibrose|fibrosis|ifta|atrofia tubular|atrofia tubulointersticial)\b',
        'fibrose/IFTA',
    ),
    'cortical_echogenicity': (
        r'(?:ecogenicidade\s+(?:cortical\s+)?(?:aumentad\w*|elevad\w*|'
        r'preservad\w*|reduzid\w*)|cortex\s+(?:mais\s+)?(?:claro|'
        r'hiperecogen\w*|ecogen\w*)|hiperecogenic\w*\s+(?:cortical|do\s+cortex))',
        'ecogenicidade cortical',
    ),
    'cortical_thickness': (
        r'(?:espessura|espessamento)\s+(?:cortical|do\s+parenchima|'
        r'parenquimat\w*)|(?:cortical|parenquimat\w*)\s+(?:adelgacad\w*|'
        r'afinad\w*|reduzid\w*|preservad\w*)',
        'espessura cortical/parênquima',
    ),
    'hydronephrosis': (
        r'\b(?:hidronefrose|hydronephrosis|dilatacao\s+(?:pielocalicial|'
        r'do\s+sistema\s+coletor)|ectasia\s+(?:pielocalicial|renal))\b',
        'hidronefrose',
    ),
    'calculus': (
        r'\b(?:calculo\w*|lit[ií]ase|urolit[ií]ase|stone\w*|'
        r'concre[cç][aã]o\w*)\b',
        'cálculo/litíase',
    ),
    'cyst': (r'\b(?:cisto\w*|cyst\w*)\b', 'cisto'),
    'mass': (
        r'\b(?:massa\w*|les[aã]o\s+expansiva|tumor\w*|mass\w*)\b',
        'massa/tumor',
    ),
    'obstruction': (
        r'\b(?:obstruc[aã]o\w*|estenose\w*|upj|ureteropelvic\w*|'
        r'refluxo\w*|reflux\w*)\b',
        'obstrução/estenose',
    ),
}


MEASUREMENT_PATTERNS = {
    'egfr': r'\b(?:egfr|tf\s*g|filtracao\s+glomerular)\s*[:=]?\s*'
            r'([<>]?\s*\d+(?:[,.]\d+)?)\s*'
            r'(m[lL]\s*/\s*min(?:\s*/\s*1[,.]73\s*m2)?|ml/min/1\.73m2)?',
    'creatinine': r'\b(?:creatinina|creatinine)\s*[:=]?\s*'
                  r'(\d+(?:[,.]\d+)?)\s*(mg\s*/\s*d[lL])?',
}


def _status(context: str, start: int, uncertain_value: bool = False) -> str:
    if _is_negated(context, start):
        return 'ausente'
    if uncertain_value or _is_uncertain(context):
        return 'suspeito'
    return 'presente'


def _fold_with_mapping(text: str) -> tuple[str, list[int]]:
    folded_chars: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(text):
        normalized = unicodedata.normalize('NFKD', char.lower())
        for item in normalized:
            if not unicodedata.combining(item):
                folded_chars.append(item)
                mapping.append(index)
    return ''.join(folded_chars), mapping


def _original_span(mapping: list[int], start: int, end: int, text_length: int) -> tuple[int, int]:
    if not mapping or start >= len(mapping):
        return 0, 0
    original_start = mapping[start]
    original_end = mapping[min(end - 1, len(mapping) - 1)] + 1
    return original_start, min(original_end, text_length)


def _field_from_pattern(text: str, pattern: str, label: str) -> ExtractedField:
    folded, mapping = _fold_with_mapping(text)
    matches = list(re.finditer(pattern, folded, flags=re.IGNORECASE))
    if not matches:
        return ExtractedField()

    snippets: list[str] = []
    statuses: list[str] = []
    lateralities: list[str | None] = []
    for match in matches:
        context = _sentence_context(folded, match.start(), match.end())
        local_start = context.find(match.group(0))
        local_start = 0 if local_start < 0 else local_start
        statuses.append(_status(context, local_start))
        lateralities.append(_local_laterality(context, folded, match.start()))
        original_start, original_end = _original_span(
            mapping, match.start(), match.end(), len(text)
        )
        snippets.append(text[original_start:original_end])

    if 'presente' in statuses:
        chosen = 'presente'
    elif 'suspeito' in statuses:
        chosen = 'suspeito'
    elif 'incerto' in statuses:
        chosen = 'incerto'
    else:
        chosen = 'ausente'
    evidence = ' | '.join(dict.fromkeys(snippets))
    laterality = next((item for item in lateralities if item), None)
    return ExtractedField(
        value=label,
        status=chosen,
        laterality=laterality,
        certainty='incerta' if chosen in {'suspeito', 'incerto'} else 'nao_especificada',
        evidence=evidence,
        confidence=0.85 if chosen == 'presente' else 0.75,
    )


def _measurements(text: str) -> dict[str, ExtractedField]:
    folded, mapping = _fold_with_mapping(text)
    output: dict[str, ExtractedField] = {}
    for name, pattern in MEASUREMENT_PATTERNS.items():
        match = re.search(pattern, folded, flags=re.IGNORECASE)
        if not match:
            continue
        original_start, original_end = _original_span(
            mapping, match.start(), match.end(), len(text)
        )
        raw = text[original_start:original_end].strip()
        context = _sentence_context(folded, match.start(), match.end())
        local_start = context.find(match.group(0))
        local_start = 0 if local_start < 0 else local_start
        output[name] = ExtractedField(
            value=raw,
            status=_status(context, local_start),
            evidence=raw,
            confidence=0.9,
        )
    return output


def extract_report_lexically(text: str, report_id: str, image_id: str = '') -> ReportAIOutput:
    """Extract explicit report statements without inferring a diagnosis."""
    if not text.strip():
        raise ValueError('O relatorio nao pode estar vazio')

    fields = {
        name: _field_from_pattern(text, pattern, label)
        for name, (pattern, label) in FIELD_PATTERNS.items()
    }
    folded, mapping = _fold_with_mapping(text)
    primary = re.search(
        r'(?:impress[aã]o|conclus[aã]o|diagn[oó]stico|diagnosis)\s*[:\-]?\s*'
        r'([^.;\n]+)', folded, flags=re.IGNORECASE,
    )
    if primary:
        original_start, original_end = _original_span(
            mapping, primary.start(1), primary.end(1), len(text)
        )
        fields['diagnosis_primary'] = ExtractedField(
            value=text[original_start:original_end].strip(),
            status='presente',
            evidence=text[original_start:original_end].strip(),
            confidence=0.8,
        )

    findings = normalize_note(text, image_id).get('findings', [])
    unmapped = []
    if not findings and not any(field.status != 'nao_mencionado' for field in fields.values()):
        unmapped = [text[:500].strip()]
    return ReportAIOutput(
        fields={**fields, 'measurements': _measurements(text)},
        findings=findings,
        unmapped_text=unmapped,
        warnings=['Extracao lexical; requer revisao humana.'],
    )


def extract_report_with_provider(
    text: str, provider: str, allow_external: bool = False
) -> ReportAIOutput:
    if provider == 'lexical':
        return extract_report_lexically(text, report_id='')
    if provider == 'local':
        from .local_vllm import extract_report
    elif provider == 'cloud':
        if not allow_external:
            raise PermissionError('Consentimento explicito obrigatorio para provider=cloud')
        from .luna import extract_report
    else:
        raise ValueError(f'Provedor desconhecido: {provider}')
    return ReportAIOutput.model_validate(extract_report(text))


def _read_report(path: Path) -> str:
    if path.suffix.lower() == '.json':
        value = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            for key in ('report', 'report_text', 'text', 'observation', 'observacao'):
                if isinstance(value.get(key), str):
                    return value[key]
        raise ValueError(f'JSON sem campo textual reconhecido: {path}')
    return path.read_text(encoding='utf-8', errors='replace')


def iter_report_files(input_dir: Path) -> Iterable[Path]:
    return sorted(
        path for path in input_dir.rglob('*')
        if path.is_file() and path.suffix.lower() in REPORT_SUFFIXES
    )


def process_report_directory(
    input_dir: Path,
    output_path: Path,
    provider: str = 'local',
    allow_external: bool = False,
) -> int:
    """Process every supported report file and write one JSON object per line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open('w', encoding='utf-8') as output:
        for path in iter_report_files(input_dir):
            text = _read_report(path)
            report_id = path.relative_to(input_dir).with_suffix('').as_posix()
            image_id = path.stem
            if provider == 'lexical':
                ai = extract_report_lexically(text, report_id, image_id)
            else:
                ai = extract_report_with_provider(text, provider, allow_external)
            record = ReportExtraction(
                report_id=report_id,
                image_id=image_id,
                source_path=str(path),
                original_text=text,
                **ai.model_dump(),
                extractor=provider,
                review_status='pendente',
            )
            output.write(record.model_dump_json(ensure_ascii=False) + '\n')
            count += 1
    return count
