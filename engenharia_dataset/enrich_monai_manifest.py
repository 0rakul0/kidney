"""Join MONAI per-study clinical metadata onto an existing image manifest."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = {
    'metadata_patient_id': ('patient',),
    'age_at_exam': ('exam', 'AgeAtExam'),
    'sex': ('demo', 'Sex'),
    'ethnicity': ('demo', 'Ethnicity'),
    'race': ('demo', 'FirstRace'),
    'is_abnormal': ('exam', 'IsAbnormal'),
    'primary_diagnosis': ('exam', 'PrimaryDiagnosis'),
    'procedure_name': ('exam', 'ProcedureName'),
    'smoking_status': ('exam', 'SmokingStatus'),
    'subject_status': ('exam', 'Status'),
}


def _load_metadata(root: Path) -> dict[str, dict[str, str]]:
    result = {}
    for path in root.rglob('*-meta.json'):
        payload = json.loads(path.read_text(encoding='utf-8'))
        for patient, item in payload.items():
            if not isinstance(item, dict):
                continue
            row = {}
            for field, location in FIELDS.items():
                if field == 'metadata_patient_id':
                    row[field] = patient
                    continue
                current = item
                for key in location:
                    current = current.get(key, '') if isinstance(current, dict) else ''
                row[field] = '' if current is None else str(current)
            ref = str(item.get('_ref', ''))
            if ref:
                result[ref] = row
    return result


def enrich_manifest(input_path: Path, metadata_root: Path, output_path: Path) -> int:
    metadata = _load_metadata(metadata_root)
    with input_path.open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
        original_fields = list(rows[0].keys()) if rows else []
    fields = original_fields + [field for field in FIELDS if field not in original_fields]
    for row in rows:
        row.update(metadata.get(row.get('study_ref', ''), {}))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description='Enrique o manifesto PNG do MONAI com metadados clínicos.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--metadata-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    count = enrich_manifest(args.input, args.metadata_root, args.output)
    print(f'Linhas enriquecidas: {count}')
    print(f'Saida: {args.output}')


if __name__ == '__main__':
    main()
