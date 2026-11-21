import csv
import json

from engenharia_dataset.enrich_monai_manifest import enrich_manifest


def test_enrich_monai_manifest_joins_study_metadata(tmp_path):
    metadata_root = tmp_path / 'metadata' / 'STUDY_A'
    metadata_root.mkdir(parents=True)
    (metadata_root / 'A-meta.json').write_text(json.dumps({
        'A1': {
            '_ref': 'STUDY_A',
            'demo': {'Sex': 'Female'},
            'exam': {
                'AgeAtExam': '68',
                'IsAbnormal': 'No',
                'PrimaryDiagnosis': 'Chronic kidney disease, stage 3',
                'ProcedureName': 'US RETROPERITONEAL COMPLETE',
                'Status': 'Alive',
            },
        }
    }), encoding='utf-8')
    source = tmp_path / 'manifest.csv'
    with source.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['study_ref', 'output_path'])
        writer.writeheader()
        writer.writerow({'study_ref': 'STUDY_A', 'output_path': 'image.png'})
    target = tmp_path / 'manifest_enriched.csv'
    assert enrich_manifest(source, tmp_path / 'metadata', target) == 1
    with target.open(newline='', encoding='utf-8') as handle:
        row = next(csv.DictReader(handle))
    assert row['age_at_exam'] == '68'
    assert row['primary_diagnosis'] == 'Chronic kidney disease, stage 3'
