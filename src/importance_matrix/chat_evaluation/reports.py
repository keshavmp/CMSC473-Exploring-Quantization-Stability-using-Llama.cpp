# Call build_reports(scores, output_dir) with the saved score rows.
"""Create actual-score CSVs with controlled BF16 deltas."""
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import PRIMARY

def build_reports(data:pd.DataFrame,out:Path):
    data=data.copy()
    # A smoke run can omit BF16, so only calculate retention when it is present.
    if 'bf16' in set(data.model):
        base=data[data.model=='bf16'].iloc[0]
        for col in PRIMARY:
            data[col+'_drop_pp']=base[col]-data[col]
            data[col+'_retained_pct']=np.where(base[col]>0,100*data[col]/base[col],np.nan)
        data['compression_ratio']=base.size_mib/data.size_mib
    data['mean_primary_accuracy']=data[list(PRIMARY)].mean(axis=1)
    data.to_csv(out/'accuracy_retention.csv',index=False)
    lines=['# Imatrix benchmark comparison','','Measured scores only. No synthetic accuracies or forced-token probabilities.','',
        '## Evaluation','','- GSM8K strict exact match (flexible extraction also saved)',
        '- IFEval prompt-level strict accuracy (loose/instruction-level also saved)',
        '- MMLU College CS **generative** exact match; NOT standard multiple-choice likelihood accuracy',
        '- Scores are percentages; identical task sample indices and seed across models',
        '- A short generation cap can truncate answers; smoke-test accuracy is not a research claim',
        '- Model size is GGUF file bytes, not peak RAM or inference throughput','',
        '## Results','', '```text',data.round(3).to_string(index=False),'```','']
    if 'bf16' not in set(data.model):lines.append('BF16 baseline not yet measured; no accuracy-loss or recovery conclusion is possible.')
    else:lines.append('Accuracy drop and retention relative to BF16 are in accuracy_retention.csv.')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
