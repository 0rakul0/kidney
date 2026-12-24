"""CUDA spatial execution of G6h.3c, preserving the sealed CPU implementation.

The original producer remains the authority for source preparation, file and
array identities, descriptor cohorts, and overlap replay. This module changes
only the spatial execution backend and writes a separate result directory.
No network inference, training or checkpoint loading takes place.
"""
from pathlib import Path
import math
import re

from . import capsule_spatial_audit as cpu


STAGE = cpu.STAGE
OUTPUT = Path('results/family_g_15_cuda')
CUDA_CODE_MODULES = (
    'capsule_spatial_torch.py', 'capsule_spatial_cuda_audit.py',
    'capsule_spatial_cuda_validation.py',
)
CODE_MODULES = (*cpu.runner.CODE_MODULES, *CUDA_CODE_MODULES)


def _verify_output(root, out=None, expected_protocol=None):
    # Keeping the runner import local avoids an import cycle and keeps the
    # source-reading helpers independent of CUDA runtime inspection.
    from .capsule_spatial_cuda_validation import verify_output
    return verify_output(root, out, expected_protocol)


def prepare(root, *, device='cuda', backend=None, image_reader=None):
    """Validate CUDA, parity and the original frozen sources before production.

Injected backends and image readers are for orchestration tests. Production
constructs TorchSpatialBackend and requires a CUDA device; it never changes
to CPU after an availability, parity or execution failure.
    """
    if not isinstance(device, str) or not re.fullmatch(r'cuda(?::[0-9]+)?', device):
        raise ValueError('The CUDA producer requires a cuda device')
    if backend is None:
        from .capsule_spatial_torch import TorchSpatialBackend
        backend = TorchSpatialBackend(device=device)
    runtime = dict(backend.metadata)
    if runtime.get('device_type') != 'cuda':
        raise ValueError('CUDA producer received a non-CUDA backend')
    parity = dict(backend.self_check())
    if parity.get('status') != 'passed':
        raise ValueError('CUDA spatial parity check did not pass')
    ctx = cpu.prepare(root, image_reader=image_reader)
    protocol = dict(ctx.protocol)
    code = dict(protocol['code_sha256'])
    for name in CUDA_CODE_MODULES:
        path = ctx.root / 'src/segmentation/experiments' / name
        cpu.common.no_link(path)
        code[name] = cpu.common.digest(path)
    protocol.update(
        execution='cuda', spatial_backend='torch_cuda',
        backend_runtime=runtime, backend_parity=parity,
        requested_device=device, code_sha256=code,
        output=OUTPUT.as_posix(), cpu_output_preserved=cpu.runner.OUTPUT.as_posix(),
        spatial_count_dtype='int64',
        spatial_ratio_arithmetic='Python division from exact integer counts',
        cuda_scope=['boolean mask operations', 'integer spatial reductions', 'transition maps'],
        cpu_scope=['file reading and hashing', 'fixed PCA geometry', 'descriptor aggregation',
                   'visual consistency checks', 'PNG/HTML/CSV encoding'],
        cuda_fallback=False,
    )
    ctx.protocol = protocol
    ctx.backend = backend
    return ctx


def _regions(result, geometry_ok):
    """Check the execution contract without recomputing GPU pixel reductions."""
    if not isinstance(result, dict) or set(result) != {'regions', 'transition_map'}:
        raise ValueError('Invalid CUDA spatial result schema')
    regions = result['regions']
    if not isinstance(regions, dict) or set(regions) != set(range(4)):
        raise ValueError('CUDA result must contain global and three sector measurements')
    fields = cpu.spatial.METRIC_FIELDS
    for sector, values in regions.items():
        if not isinstance(values, dict) or set(values) != set(fields):
            raise ValueError('Invalid CUDA spatial metric schema')
        if sector and not geometry_ok and any(value is not None for value in values.values()):
            raise ValueError('Unavailable geometry must remain unavailable in CUDA output')
        for value in values.values():
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value)):
                raise ValueError('Nonfinite or nonnumeric CUDA spatial metric')
    return regions


def produce_tables(ctx, tmp, *, backend=None, image_reader=None, sector_function=None,
                   case_writer=None, viewer_writer=None, expected_counts=None):
    """Read verified saved masks and evaluate four regions together on CUDA.

No global function is patched. Tests may inject a NumPy-backed adapter to
exercise I/O/orchestration explicitly; those tests are not CUDA validation.
    """
    if sector_function is None:
        from .cortical_next import sectors as sector_function
    backend = backend if backend is not None else getattr(ctx, 'backend', None)
    if backend is None:
        raise ValueError('Prepared CUDA backend is missing')
    reader = image_reader or ctx.image_reader
    case_writer = case_writer or cpu.viewer.write_case
    viewer_writer = viewer_writer or cpu.viewer.write_viewer
    expected_counts = cpu.runner.SOURCE_REPLAY_COUNTS if expected_counts is None else expected_counts
    spatial_rows, geometry_rows, records = [], [], []
    seen_overlap = set()
    image_count = manual_count = prediction_count = 0
    for case in ctx.cases:
        name, exam = case['filename'], case['exam']
        image, masks, references = cpu._read_case(ctx, case, reader)
        image_count += 1
        manual_count += len(references)
        base_cap = masks['native04']
        sectors, geometry = sector_function(base_cap)
        geometry_ok = geometry['status'] == 'ok'
        geometry_rows.append(dict(filename=name, exam=exam, **geometry))
        for inner in ctx.inner_models:
            for seed in ctx.seeds:
                baseline = cpu._prediction(ctx, case, inner, 'native04', seed, base_cap, reader)
                for capsule in ctx.capsules:
                    cap = masks[capsule]
                    prediction = baseline if capsule == 'native04' else cpu._prediction(
                        ctx, case, inner, capsule, seed, cap, reader)
                    prediction_count += 1
                    for annotator in cpu.READERS:
                        if annotator not in references:
                            if capsule != 'native04':
                                metadata = dict(filename=name, exam=exam, inner_model=inner, capsule=capsule,
                                    seed=seed, reader=annotator, paired=False, availability='missing_A2',
                                    **dict.fromkeys(cpu.spatial.METRIC_FIELDS))
                                records.append(case_writer(tmp, name, image, baseline, prediction, base_cap, cap,
                                    None, None, sectors, None, metadata))
                            continue
                        ref, manual = references[annotator]
                        evaluated = backend.evaluate(baseline, prediction, base_cap, cap, ref, manual,
                                                     sectors, geometry_ok)
                        regions = _regions(evaluated, geometry_ok)
                        for sector in range(4):
                            values = regions[sector]
                            key = (name, exam, inner + '__' + capsule, seed, annotator, sector)
                            if key not in ctx.overlap or key in seen_overlap:
                                raise ValueError('Unexpected spatial replay identity: ' + str(key))
                            for field, value in cpu._overlap_values(values).items():
                                cpu._same(value, ctx.overlap[key][field], 1e-12, str(key) + ' / ' + field)
                            seen_overlap.add(key)
                            if capsule != 'native04':
                                spatial_rows.append(dict(filename=name, exam=exam, inner_model=inner,
                                    capsule=capsule, seed=seed, reader=annotator, sector=sector,
                                    **{field: values[field] for field in cpu.spatial.METRIC_FIELDS}))
                        if capsule != 'native04':
                            metadata = dict(filename=name, exam=exam, inner_model=inner, capsule=capsule,
                                seed=seed, reader=annotator, paired=case['paired'], availability='reference_available',
                                **regions[0])
                            records.append(case_writer(tmp, name, image, baseline, prediction, base_cap, cap,
                                ref, manual, sectors, evaluated['transition_map'], metadata))
        print(STAGE + ' CUDA fontes e mapas: ' + str(image_count) + '/' + str(len(ctx.cases)), flush=True)
    if seen_overlap != set(ctx.overlap):
        raise ValueError('Incomplete regional-overlap replay')
    actual = dict(validation_images=image_count, paired_images=sum(case['paired'] for case in ctx.cases),
        prediction_masks=prediction_count, prediction_trace_matches=prediction_count,
        reader_profiles=sum(row['model'] in cpu.READERS for row in ctx.profile_rows),
        automatic_profiles=sum(row['model'] not in cpu.READERS for row in ctx.profile_rows),
        profile_rows=len(ctx.profile_rows), profile_schema_matches=len(ctx.profile_rows),
        image_matches=image_count, manual_matches=manual_count, new_inference=0,
        overlap_rows_matched=len(seen_overlap))
    if actual != expected_counts:
        raise ValueError('Incomplete spatial source audit: ' + str(actual))
    group_fields = ('inner_model', 'capsule', 'reader', 'sector')
    exams = cpu.spatial.aggregate_exams(spatial_rows, ctx.seeds, cpu.spatial.METRIC_FIELDS, group_fields)
    paired_names = {case['filename'] for case in ctx.cases if case['paired']}
    paired_rows = [row for row in spatial_rows if row['filename'] in paired_names]
    paired_exams = cpu.spatial.aggregate_exams(
        paired_rows, ctx.seeds, cpu.spatial.METRIC_FIELDS, group_fields) if paired_rows else []
    summary = cpu._audit_summary(exams, 'available_reader') + cpu._audit_summary(paired_exams, 'paired_A1_A2')
    focus = [dict(row, aggregation='image_seed_reader') for row in ctx.profile_tables['descriptor_cases']
             if row['feature'] in cpu.FOCUS_FEATURES]
    focus.extend(dict(row, aggregation='exam_common_cohort_both_readers', n_seeds=len(ctx.seeds))
                 for row in ctx.profile_tables['descriptor_exam_summary'] if row['feature'] in cpu.FOCUS_FEATURES)
    viewer_writer(tmp, records, exams, focus, ctx.protocol)
    return dict(ctx.profile_tables, spatial_metrics=spatial_rows, exam_summary=exams,
                paired_exam_summary=paired_exams, audit_summary=summary, source_replay=[actual],
                feature_dictionary=ctx.dictionary, geometry=geometry_rows)


def produce(ctx, out=None):
    """Publish a distinct CUDA result only after source and output verification."""
    out = ctx.root / OUTPUT if out is None else Path(out)
    if not out.is_absolute():
        out = ctx.root / out
    cpu.common.no_link(out)
    building = out.with_name(out.name + '.building')
    cpu.common.no_link(building)
    if building.exists():
        raise FileExistsError('Partial CUDA spatial audit preserved: ' + str(building))
    if out.exists():
        _verify_output(ctx.root, out, expected_protocol=ctx.protocol)
        return
    building.mkdir(parents=True, exist_ok=False)
    # This is the complete output tree, not a selected subset of the work
    # directory. Keeping it inside the .building guard allows the unchanged
    # complete-tree verifier to check its seal before atomic publication.
    temporary = building / 'payload'
    temporary.mkdir(exist_ok=False)
    tables = produce_tables(ctx, temporary)
    for name, rows in tables.items():
        cpu._write_csv(temporary / (name + '.csv'), rows)
    cpu.verify_inputs(ctx)
    cpu.common.write_json(temporary / 'protocol.json', ctx.protocol)
    seal = {path.relative_to(temporary).as_posix(): cpu.common.digest(path)
            for path in sorted(temporary.rglob('*')) if path.is_file()}
    cpu.common.write_json(temporary / 'complete.json', dict(sha256=seal))
    # A corrupt or incomplete result stays in .building; it is never presented
    # as a completed directory solely because all computation calls returned.
    _verify_output(ctx.root, temporary, expected_protocol=ctx.protocol)
    if out.exists():
        raise FileExistsError('A CUDA output appeared while the audit was running: ' + str(out))
    temporary.rename(out)
    building.rmdir()
    _verify_output(ctx.root, out, expected_protocol=ctx.protocol)
