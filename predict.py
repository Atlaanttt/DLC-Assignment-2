"""Score a CSV of URL strings or HDFS event lists using the saved thresholds."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common import LogGRU, URLCNN, encode, parse_events, score


def predict(input_csv, output_csv, models_dir):
    # Keep original strings, including IDs such as 001 and literal NA.
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    if ('url' in df) == ('events' in df):
        raise ValueError('Use exactly one input column named url or events.')
    column = 'url' if 'url' in df else 'events'
    if df[column].str.strip().eq('').any():
        raise ValueError(f'Empty {column} value. Please check the input CSV.')
    if 'score' in df or 'alert' in df:
        raise ValueError('Use the original CSV without score or alert columns.')

    name = 'url_cnn' if column == 'url' else 'hdfs_gru'
    meta = json.loads((models_dir / f'{name}_metadata.json').read_text(encoding='utf-8'))
    vocab = meta['vocab']
    if column == 'url':
        model = URLCNN(len(vocab) + 2, meta['kernel_size'])
        rows = df.url
    else:
        model = LogGRU(len(vocab) + 2)
        rows = df.events.map(parse_events)

    weights = torch.load(models_dir / f'{name}.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(weights)
    x = encode(rows, vocab, meta['max_length'])
    df['score'] = score(model, x).astype(float) if len(df) else pd.Series(dtype=float)
    df['alert'] = (df.score >= meta['threshold']).astype(int)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"{name}   rows={len(df)}   threshold={meta['threshold']:.8f}   alerts={df.alert.sum()}")
    key = 'BlockId' if column == 'events' and 'BlockId' in df else column
    print(df[[key, 'score', 'alert']].head().to_string(index=False, max_colwidth=62))
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--models-dir', type=Path, default=Path(__file__).parent/'artifacts')
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Choose a separate file for the output.')
    torch.set_num_threads(4)
    predict(args.input, args.output, args.models_dir)
