import json

from src.kidney_assistant.report_extraction import (
    extract_report_lexically,
    extract_report_with_provider,
    process_report_directory,
)
from src.kidney_assistant.schemas import ReportExtraction


def test_extracts_explicit_report_fields_and_preserves_negation(tmp_path):
    text = (
        'Rim direito com ecogenicidade cortical aumentada. '
        'Sem hidronefrose. Cisto simples no rim esquerdo. '
        'Impressao: achados compativeis com doenca renal cronica.'
    )
    result = extract_report_lexically(text, 'case-1', 'image-1')
    assert result.fields.cortical_echogenicity.status == 'presente'
    assert result.fields.hydronephrosis.status == 'ausente'
    assert result.fields.cyst.laterality == 'esquerda'
    assert result.fields.chronic_kidney_disease.status == 'presente'
    assert result.fields.diagnosis_primary.value.startswith('achados')
    assert result.fields.cortical_echogenicity.evidence


def test_batch_processes_all_supported_text_files(tmp_path):
    input_dir = tmp_path / 'reports'
    input_dir.mkdir()
    (input_dir / 'one.txt').write_text('Sem calculo renal.', encoding='utf-8')
    (input_dir / 'two.json').write_text(
        json.dumps({'report_text': 'Hidronefrose direita.'}), encoding='utf-8'
    )
    output = tmp_path / 'out' / 'extractions.jsonl'
    assert process_report_directory(input_dir, output, provider='lexical') == 2
    records = [ReportExtraction.model_validate_json(line) for line in output.read_text(encoding='utf-8').splitlines()]
    assert len(records) == 2
    assert all(record.review_status == 'pendente' for record in records)
    assert records[1].fields.hydronephrosis.laterality == 'direita'


def test_cloud_provider_requires_explicit_consent():
    try:
        extract_report_with_provider('Relatorio.', 'cloud')
    except PermissionError as exc:
        assert 'Consentimento' in str(exc)
    else:
        raise AssertionError('provider cloud deveria exigir consentimento')
