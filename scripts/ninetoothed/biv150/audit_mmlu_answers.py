"""Re-extract and count every saved answer with the official MMLU parser."""
import argparse
import ast
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

parser = argparse.ArgumentParser()
if not __debug__:
    raise RuntimeError('Answer audit requires Python assertions enabled')
parser.add_argument('directory', type=Path)
parser.add_argument('--evaluator', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--baseline', type=Path, help='Align predictions and gold labels with a completed baseline')
args = parser.parse_args()
source = args.evaluator.read_text(encoding='utf-8')
function = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == 'extract_answer_mmlu')
namespace = {'re': re}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(args.evaluator), 'exec'), namespace)
extract = namespace['extract_answer_mmlu']
assert int((args.directory / 'exit-code.txt').read_text()) == 0
rows = []
gained = lost = changed = 0
for path in sorted(args.directory.glob('*.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or 'answers_list' not in data:
        continue
    answers = data['answers_list']
    assert len(answers) == data['total']
    assert [answer['id'] for answer in answers] == list(range(data['total']))
    if args.baseline:
        reference = json.loads((args.baseline / path.name).read_text(encoding='utf-8'))['answers_list']
        for base, candidate in zip(reference, answers, strict=True):
            assert all(base[k] == candidate[k] for k in ('subject', 'id', 'answer'))
            old = extract(base['output_content'])
            new = extract(candidate['output_content'])
            changed += old != new
            gained += new == candidate['answer'] and old != new
            lost += old == base['answer'] and old != new
    for answer in answers:
        assert answer['subject'] == data['subject']
        assert isinstance(answer['output_content'], str)
        assert extract(answer['output_content']) == answer['predicted'], (path, answer['id'])
    correct = sum(answer['predicted'] is not None and answer['predicted'] == answer['answer']
                  for answer in answers)
    assert correct == data['correct']
    rows.append({'subject': data['subject'], 'total': len(answers), 'correct': correct,
                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
assert len(rows) == 57 and sum(row['total'] for row in rows) == 14042
correct = sum(row['correct'] for row in rows)
accuracy = json.loads((args.directory / 'accuracy.json').read_text())
assert accuracy['full_test_set'] and accuracy['subjects'] == 57
assert accuracy['total'] == 14042 and accuracy['correct'] == correct
with (args.directory / 'accuracy.csv').open(newline='', encoding='utf-8') as handle:
    csv_data = list(csv.DictReader(handle))
    csv_rows = {row['Subject']: row for row in csv_data}
assert len(csv_rows) == len(csv_data) == 58
assert int(csv_rows['Overall']['Correct']) == correct and int(csv_rows['Overall']['Total']) == 14042
for row in rows:
    assert int(csv_rows[row['subject']]['Correct']) == row['correct']
    assert int(csv_rows[row['subject']]['Total']) == row['total']
result = {'subjects': 57, 'total': 14042, 'correct': correct,
          'accuracy_exact_fraction': f'{correct}/14042',
          'accuracy_decimal': str(Decimal(correct) / Decimal(14042)),
          'official_parser_recheck': 'PASS', 'csv_count_recheck': 'PASS',
          'evaluator_sha256': hashlib.sha256(args.evaluator.read_bytes()).hexdigest(),
          'stdout_bytes': (args.directory / 'run.log').stat().st_size,
          'subject_records': rows}
if args.baseline:
    base = json.loads((args.baseline / 'accuracy.json').read_text(encoding='utf-8'))
    assert int((args.baseline / 'exit-code.txt').read_text()) == 0
    assert base['full_test_set'] and base['total'] == 14042 and base['subjects'] == 57
    assert correct - base['correct'] == gained - lost
    result['paired_answers'] = dict(baseline_correct=base['correct'], changed_predictions=changed,
                                    wrong_to_right=gained, right_to_wrong=lost)
args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({key: value for key, value in result.items() if key != 'subject_records'}, indent=2))
