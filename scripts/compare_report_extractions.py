"""Compare report extraction records with human-reviewed records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.kidney_assistant.schemas import ReportExtraction


FIELD_NAMES = (
    'diagnosis_primary', 'chronic_kidney_disease', 'fibrosis_ifta',
    'cortical_echogenicity', 'cortical_thickness', 'hydronephrosis',
    'calculus', 'cyst', 'mass', 'obstruction',
)


def _load(path: Path) -> dict[str, ReportExtraction]:
    records = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            record = ReportExtraction.model_validate_json(line)
            records[record.report_id] = record
    return records


def _field(record: ReportExtraction, name: str):
    return getattr(record.fields, name)


def compare(ai_path: Path, manual_path: Path) -> dict:
    ai = _load(ai_path)
    manual = _load(manual_path)
    common = sorted(set(ai) & set(manual))
    result = {
        'ai_records': len(ai),
        'manual_records': len(manual),
        'matched_records': len(common),
        'unmatched_ai': sorted(set(ai) - set(manual)),
        'unmatched_manual': sorted(set(manual) - set(ai)),
        'fields': {},
    }
    for name in FIELD_NAMES:
        status_matches = 0
        value_matches = 0
        for report_id in common:
            ai_field = _field(ai[report_id], name)
            manual_field = _field(manual[report_id], name)
            status_matches += ai_field.status == manual_field.status
            value_matches += (ai_field.value or '').strip().casefold() == (manual_field.value or '').strip().casefold()
        denominator = len(common)
        result['fields'][name] = {
            'status_matches': status_matches,
            'value_matches': value_matches,
            'status_agreement': status_matches / denominator if denominator else None,
            'value_agreement': value_matches / denominator if denominator else None,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='Compara IA com a revisao manual dos relatorios.')
    parser.add_argument('--ai', type=Path, required=True)
    parser.add_argument('--manual', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.ai, args.manual)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
