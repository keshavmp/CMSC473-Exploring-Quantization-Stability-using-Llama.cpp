# Run python -m src.importance_matrix.chat_evaluation.analyze_imatrix_results --results results
"""Consolidate existing Metal benchmarks; no inference or external dependencies."""
import csv, json, math, random, argparse
from pathlib import Path
from itertools import product


def write_csv(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analyze_results(root: Path) -> None:
    """Read benchmark scores and samples under root, then write comparison CSVs."""
    experiments={'imatrix-bf16-metal-n100':['bf16'],'imatrix-q4-metal-n100':['uniform-q4','chat-q4','math-q4','code-q4'],'imatrix-mixed-metal-n100':['uniform-q6','mixed-chat','mixed-math','mixed-code']}
    tasks={'gsm8k':'gsm8k_flexible','ifeval':'ifeval_strict','mmlu_college_computer_science_generative':'mmlu_generative'}
    rows={}; samples={}
    for exp,models in experiments.items():
        folder=root/exp
        with (folder/'benchmark_scores.csv').open() as f:
            found={r['model']:r for r in csv.DictReader(f)}
        for model in models:
            rows[model]=found[model]
            raw=json.loads((folder/model/'samples.json').read_text())
            for task,metric in tasks.items():
                vals={}
                for r in raw[task]:
                    if task=='gsm8k' and r.get('filter')!='flexible-extract': continue
                    key={'gsm8k':'exact_match','ifeval':'prompt_level_strict_acc','mmlu_college_computer_science_generative':'letter_correct'}[task]
                    if key not in r: raise ValueError(f'{model}/{task}: missing {key}; available keys: {list(r)}')
                    value=r[key]
                    if value not in (0,1): raise ValueError(f'{model}/{task}: nonbinary value {value}')
                    # Each question should contribute one score to the paired comparison.
                    ident=r['doc_id']
                    if ident in vals: raise ValueError(f'{model}/{task}: duplicate ID {ident}')
                    vals[ident]=(r['doc_hash'],int(value))
                if len(vals)!=100: raise ValueError(f'{model}/{task}: expected 100, found {len(vals)}')
                actual=100*sum(v for _,v in vals.values())/len(vals)
                if not math.isclose(actual,float(rows[model][metric]),abs_tol=1e-6): raise ValueError(f'{model}/{task}: sample score {actual} != CSV score {rows[model][metric]}')
                samples[model,task]=vals

    out=root/'imatrix-final-analysis'; out.mkdir(exist_ok=True)
    base=rows['bf16']; q4=rows['uniform-q4']; summary=[]
    for model,r in rows.items():
        s={'model':model,'size_mib':float(r['size_mib']),'size_reduction_pct':100*(1-float(r['size_mib'])/float(base['size_mib']))}
        for metric in tasks.values():
            v,b,q=map(float,(r[metric],base[metric],q4[metric]))
            s[metric]=v; s[metric+'_delta_vs_bf16_pp']=v-b
            s[metric+'_retention_pct']=100*v/b if b else ''
            s[metric+'_recovery_pct']=100*(v-q)/(b-q) if b>q else ''
        s['ifeval_instruction_strict']=float(r['ifeval_instruction_strict'])
        s['mean_accuracy']=sum(s[m] for m in tasks.values())/3
        summary.append(s)
    write_csv(out/'consolidated_scores.csv',summary)
    # All planned comparisons, adjusted together using Holm's method.
    pairs=[(m,'bf16') for m in rows if m!='bf16']+[(m,'uniform-q4') for m in ('chat-q4','math-q4','code-q4','mixed-chat','mixed-math','mixed-code','uniform-q6')]+[(m,'uniform-q6') for m in ('mixed-chat','mixed-math','mixed-code')]+[(f'mixed-{d}',f'{d}-q4') for d in ('chat','math','code')]
    rng=random.Random(42); tests=[]
    for (model,baseline),task in product(pairs,tasks):
        x,y=samples[model,task],samples[baseline,task]
        if x.keys()!=y.keys() or any(x[i][0]!=y[i][0] for i in x): raise ValueError(f'Unaligned documents: {model}/{baseline}/{task}')
        diffs=[x[i][1]-y[i][1] for i in sorted(x)]
        n=len(diffs); wins=diffs.count(1); losses=diffs.count(-1); discord=wins+losses
        pv=min(1.,2*sum(math.comb(discord,k) for k in range(min(wins,losses)+1))/2**discord) if discord else 1.
        boot=sorted(100*sum(rng.choices(diffs,k=n))/n for _ in range(10000))
        tests.append({'model':model,'baseline':baseline,'task':task,'n':n,'model_only_correct':wins,'baseline_only_correct':losses,'delta_pp':100*sum(diffs)/n,'ci95_low_pp':boot[249],'ci95_high_pp':boot[9749],'mcnemar_p':pv})
    last=0.
    for rank,t in enumerate(sorted(tests,key=lambda t:t['mcnemar_p'])):
        last=max(last,min(1.,(len(tests)-rank)*t['mcnemar_p'])); t['holm_p']=last; t['significant_holm_05']=last<.05
    write_csv(out/'paired_tests.csv',tests)
    print(f'Validated {len(rows)} models, {len(samples)} model/task sample sets, {len(tests)} paired tests.')
    for t in tests:
        if (t['model'],t['baseline']) in [('math-q4','uniform-q4'),('mixed-math','uniform-q6'),('mixed-code','uniform-q4')]:
            print(f"{t['model']} vs {t['baseline']} | {t['task']} | {t['delta_pp']:+.1f} pp | 95% CI [{t['ci95_low_pp']:.1f}, {t['ci95_high_pp']:.1f}] | p={t['mcnemar_p']:.4f} | Holm p={t['holm_p']:.4f}")
    print('Saved:',out/'consolidated_scores.csv',out/'paired_tests.csv')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[3] / 'results')
    analyze_results(parser.parse_args().results)


if __name__ == "__main__":
    main()
