import csv
from pathlib import Path

from backend.app.demo_fusion_training_data import build_demo_fusion_dataset

root = Path(__file__).resolve().parent
out_file = root / 'synthetic_fusion_dataset.csv'
dataset = build_demo_fusion_dataset()
rows = []

for event in dataset['events']:
    row = {
        'event_id': event['event_id'],
        'capture_id': event['capture_id'],
        'subject': event['subject'],
        'label': event['label'],
        'source': event['source'],
        'review_status': event['review_status'],
    }
    for signal in event['module_signals']:
        row[f"{signal['module']}_score"] = signal['score']
        row[f"{signal['module']}_confidence"] = signal['confidence']
        row[f"{signal['module']}_is_derived"] = int(bool(signal.get('is_derived', False)))
    rows.append(row)

fieldnames = list(rows[0].keys()) if rows else ['event_id', 'subject', 'label']
with out_file.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f'Wrote {len(rows)} rows to {out_file}')
