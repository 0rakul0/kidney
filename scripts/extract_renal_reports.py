"""Extract structured fields from every renal report in a directory."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.kidney_assistant.report_extraction import process_report_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Processa todos os relatorios e preserva evidencias para revisao humana.'
    )
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--provider', choices=('local', 'cloud', 'lexical'), default='local',
        help='local usa vLLM; cloud usa o provedor externo com consentimento; lexical e baseline local.',
    )
    parser.add_argument(
        '--consent-external-processing', action='store_true',
        help='Autoriza explicitamente o envio dos relatorios ao provedor externo.',
    )
    args = parser.parse_args()
    if args.provider == 'cloud' and not args.consent_external_processing:
        parser.error('--consent-external-processing e obrigatorio com --provider cloud')
    count = process_report_directory(
        args.input_dir,
        args.output,
        args.provider,
        allow_external=args.consent_external_processing,
    )
    print(f'Relatorios processados: {count}')
    print(f'Saida JSONL: {args.output}')


if __name__ == '__main__':
    main()
