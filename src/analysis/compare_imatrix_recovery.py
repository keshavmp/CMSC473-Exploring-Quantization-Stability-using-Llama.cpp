"""Publish normalized Llama, Qwen and Gemma recovery from saved sweep outputs.

Run: python -m src.analysis.compare_imatrix_recovery
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .report_imatrix_recovery import PRECISIONS, VARIANTS, TASKS, sha

ROOT = Path(__file__).resolve().parents[2]
SWEEPS = {
    'Llama': 'Imatrix_Recovery_Sweep_full_kl4',
    'Qwen': 'Qwen_Imatrix_Recovery_Sweep_full_kl4',
    'Gemma': 'Gemma_Imatrix_Recovery_Sweep_full_kl4',
}
COLORS = {'Llama': '#0072B2', 'Qwen': '#D55E00', 'Gemma': '#009E73'}
TYPES = ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']
TYPE_LABELS = ['Attention Q', 'Attention K', 'Attention V', 'Attention output',
               'FFN gate', 'FFN up', 'FFN down']


def recovery(error, control):
    """Percent of matched control error removed; undefined ratios stay missing."""
    error, control = np.asarray(error, dtype=float), np.asarray(control, dtype=float)
    if not np.isfinite(error).all() or not np.isfinite(control).all() or (error < 0).any() or (control < 0).any():
        raise ValueError('Errors must be finite and nonnegative')
    return 100 * (1 - np.divide(error, control, out=np.full_like(error, np.nan), where=control > 0))


def pool_local(frame, units):
    """Equal weight per domain and calibration, then ratio of summed errors.

    Average errors before taking ratios: tiny-error tensors cannot dominate.
    """
    keys = ['model', 'precision'] + units
    result = frame.groupby(keys, as_index=False)[['weighted_error', 'control_error']].sum()
    result['error_recovered'] = result.control_error - result.weighted_error
    result['recovery_pct'] = recovery(result.weighted_error, result.control_error)
    return result


def load_sweeps(results):
    local_frames, output_rows, benchmark_rows = [], [], []
    sources, models, protocols = {}, {}, {}

    def read_json(path):
        sources[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = sha(path)
        return json.loads(path.read_text(encoding='utf-8'))

    for model, name in SWEEPS.items():
        folder = results / name
        plan = read_json(folder / 'sweep_plan.json')
        status = read_json(folder / 'sweep_status.json')
        if set(status) != {p.lower() for p in PRECISIONS} or any(s['status'] != 'ok' for s in status.values()):
            raise ValueError('Incomplete sweep: ' + model)
        models[model] = {'source_model': plan['source_model'], 'source_sha256': plan['source_sha256'],
                         'recipes': plan['recipes'], 'calibration_coverage': plan['calibration_coverage']}
        block_count = None
        for precision in PRECISIONS:
            quant = read_json(folder / f'quantization_manifest_{precision.lower()}.json')
            kl_runs, scores = {}, {}
            for variant in ['control'] + VARIANTS:
                run = folder / f'mixed-{precision.lower()}-{variant}'
                completion = read_json(run / 'comparison_complete.json')
                inputs = completion['inputs']
                config = inputs['config']
                if (config['pure_quantization'] or config['kl_chunks'] != 4
                        or config['context_size'] != 2048 or config['request_workers'] != 4
                        or config['quantization_type'] != plan['recipes'][precision.lower()]):
                    raise ValueError('Unmatched quantization/evaluation configuration')
                if inputs['model_sha256'] != quant[variant]['model_sha256'] or quant[variant]['inputs']['source_sha256'] != plan['source_sha256']:
                    raise ValueError('Model/source provenance mismatch')
                if quant[variant]['tensor_layout'] != quant['control']['tensor_layout']:
                    raise ValueError('Unmatched tensor layouts')
                protocol = {k: inputs[k] for k in ['server_sha256', 'perplexity_sha256', 'text_sha256', 'pipeline_sha256']}
                protocols.setdefault(model, set()).add(json.dumps(protocol, sort_keys=True))
                # Verify the actual aggregate files used here against completion records.
                for filename in ['metrics.json', 'kl.json', 'metadata.json']:
                    path = run / filename
                    if sha(path) != completion['outputs'][filename]:
                        raise ValueError('Completed output changed: ' + str(path))
                meta = read_json(run / 'metadata.json')
                if meta['actual_unique_samples'] != {t: spec[2] for t, spec in TASKS.items()}:
                    raise ValueError('Mismatched benchmark coverage')
                if meta['selected_doc_ids'] != {t: list(range(spec[2])) for t, spec in TASKS.items()}:
                    raise ValueError('Mismatched benchmark document IDs')
                kl_runs[variant] = read_json(run / 'kl.json')
                if kl_runs[variant]['units'] != 'nats' or kl_runs[variant]['direction'] != 'BF16 || evaluated model':
                    raise ValueError('Unmatched KL units/direction')
                metrics = read_json(run / 'metrics.json')
                scores[variant] = {t: 100 * metrics[t][spec[0] + ',' + spec[1]] for t, spec in TASKS.items()}
            for variant in VARIANTS:
                for domain in VARIANTS:
                    item, base = kl_runs[variant]['domains'][domain], kl_runs['control']['domains'][domain]
                    if item['tokens'] != 1020 or base['tokens'] != 1020 or kl_runs[variant]['baseline'] != kl_runs['control']['baseline']:
                        raise ValueError('Unmatched KL references/coverage')
                    output_rows.append(dict(model=model, precision=precision, variant=variant, domain=domain,
                                            error=item['mean'], control_error=base['mean']))
                for task in TASKS:
                    score, base = scores[variant][task], scores['control'][task]
                    benchmark_rows.append(dict(model=model, precision=precision, variant=variant, task=task,
                                               score_pct=score, control_score_pct=base, gain_pp=score-base,
                                               gain_relative_pct=100*(score-base)/base if base > 0 else np.nan))
            path = folder / 'local_errors' / precision.lower() / 'local_errors.csv'
            provenance = read_json(path.with_name('local_errors_provenance.json'))
            if sha(path) != provenance['csv_sha256']:
                raise ValueError('Local error table changed: ' + str(path))
            sources[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = sha(path)
            if provenance['inputs']['model_sha256'] != {v: q['model_sha256'] for v, q in quant.items()}:
                raise ValueError('Local errors refer to different evaluated models')
            local = pd.read_csv(path)
            blocks = sorted(local.layer.unique())
            if blocks != list(range(len(blocks))) or (block_count is not None and block_count != len(blocks)):
                raise ValueError('Incomplete/inconsistent block indices')
            block_count = len(blocks)
            expected = pd.MultiIndex.from_product([['control'] + VARIANTS, VARIANTS, blocks, TYPES])
            actual = pd.MultiIndex.from_frame(local[['variant', 'domain', 'layer', 'tensor_type']])
            if actual.has_duplicates or len(actual) != len(expected) or len(expected.difference(actual)):
                raise ValueError('Incomplete local projection/domain/calibration coverage')
            controls = local[local.variant.eq('control')].set_index(['domain', 'tensor']).weighted_error
            matched = pd.MultiIndex.from_frame(local[['domain', 'tensor']]).map(controls)
            if not np.allclose(local.control_error, matched) or not np.allclose(local.relative_error_pct, 100*local.weighted_error/local.reference_energy):
                raise ValueError('Invalid local control or reference normalization')
            local = local[local.variant.ne('control')].copy()
            local['model'], local['precision'] = model, precision
            local['depth_pct'] = 100 * local.layer / max(1, block_count - 1)
            local_frames.append(local)
        models[model]['blocks'] = block_count
        print(f'Verified {model}: 24 runs, {block_count} blocks, six local-error tables', flush=True)
    if any(len(p) != 1 for p in protocols.values()):
        raise ValueError('Evaluation protocol changes within a model sweep')
    # Compare families only when they use the same evaluation protocol.
    if len(set.union(*protocols.values())) != 1:
        raise ValueError('Evaluation binaries, pipeline or text differ between model sweeps')
    if any(info['recipes'] != models['Llama']['recipes'] for info in models.values()):
        raise ValueError('Quantization recipes differ between model sweeps')
    local = pd.concat(local_frames, ignore_index=True)
    local['error_recovered'] = local.control_error - local.weighted_error
    local['recovery_pct'] = recovery(local.weighted_error, local.control_error)
    output = pd.DataFrame(output_rows)
    output['error_recovered'] = output.control_error - output.error
    output['recovery_pct'] = recovery(output.error, output.control_error)
    tables = {'local_tensor_detail': local, 'output_by_domain': output,
              'benchmark_by_task': pd.DataFrame(benchmark_rows)}
    for name, units in [('precision', []), ('block', ['layer', 'depth_pct']), ('layer_type', ['tensor_type'])]:
        tables[name + '_recovery'] = pool_local(local, units)
        tables[name + '_by_calibration'] = pool_local(local, ['variant'] + units)
    pooled = output.groupby(['model', 'precision'], as_index=False)[['error', 'control_error']].sum()
    pooled['error_recovered'] = pooled.control_error - pooled.error
    pooled['recovery_pct'] = recovery(pooled.error, pooled.control_error)
    tables['output_recovery'] = pooled
    return tables, {'models': models, 'input_hashes': sources,
                    'protocols': {m: [json.loads(p) for p in ps] for m, ps in protocols.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/importance_matrix')
    parser.add_argument('--output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--table-output', type=Path, default=ROOT / 'results/imatrix recovery/imatrix_recovery_tables',
                        help='Destination for the compact recovery CSVs and manifest')
    parser.add_argument('--tables-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    tables, manifest = load_sweeps(args.results.resolve())
    data = args.table_output
    data.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(data / (name + '.csv'), index=False, lineterminator='\n')
    manifest['normalization'] = {
        'local_and_kl': '100 * (1 - sum(calibrated error) / sum(matched no-imatrix control error))',
        'error_recovered': 'control_error - weighted_error (local), or control_error - error (KL); pooled rows use sums, not means.',
        'pooling': 'Equal representation of three domains and three calibrations; sum errors before ratio. Within a domain, tensors are weighted by control error.',
        'benchmark': '100 * (calibrated score - control score) / control score, then arithmetic mean across calibrations; not percent of source-score gap recovered.',
        'depth': '100 * block_index / (number_of_blocks - 1); native positions, no interpolation',
        'undefined': 'Zero control denominators yield missing values, never clipped; negative recovery is retained.'}
    manifest['limitations'] = [
        'Local diagonal activation-weighted reconstruction is a proxy, not a measured block intervention or downstream sensitivity.',
        'Llama/Gemma use BF16 sources; Qwen uses F16. Model sizes, architectures and tokenizers differ. KL ratios compare within-model improvement, not absolute model quality.',
        'KL uses 1020 scored tokens/domain, with different tokenizers; normalized results do not establish statistical significance.',
        'Q8 is a negative control and can ignore imatrix. Small output/benchmark changes at unchanged weights can reflect execution variation.',
        'This report verifies saved aggregate hashes, local CSV provenance, layouts and selected IDs; it does not rerun inference, revalidate individual sample scores or reopen model payloads.']
    manifest['tables'] = {n: {'rows': len(f), 'sha256': sha(data / (n+'.csv'))} for n, f in tables.items()}
    manifest['script_sha256'] = sha(Path(__file__))
    (data / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Saved normalized comparisons to ' + str(data), flush=True)


if __name__ == '__main__':
    main()
