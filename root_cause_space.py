"""The shared D-Bot / DBPA / RCAEval vocabulary; no case labels are read here."""
from __future__ import annotations

import json
from pathlib import Path

from .errors import ConfigurationError


def definition():
    return json.loads(Path(__file__).with_name('threebench20.json').read_text(encoding='utf-8'))


def get_root_cause_space():
    """Return fresh JSON-compatible definitions of all 20 labels, in stable order."""
    return [{k: row[k] for k in ('id', 'name', 'type', 'description')}
            for row in definition()['classes']]


def get_label_mapping(dataset):
    """Dataset-scoped mapping for external evaluation; never used to read gold."""
    try:
        return dict(definition()['native_mapping'][dataset.lower()])
    except KeyError as exc:
        raise ConfigurationError('Supported datasets: dbot, dbpa, rcaeval') from exc


def answer_space():
    obj = definition()
    rows = get_root_cause_space()
    return {'version': obj['version'], 'exact_ids': True, 'max_candidates': 4,
            'category': {c['id']: c['type'] for c in rows},
            'names': {c['id']: c['name'] for c in rows},
            'descriptions': {c['id']: c['description'] for c in rows},
            'prompt': '\n'.join(c['id'] + ': ' + c['description'] for c in rows)
                      + '\nReturn 1 to 4 distinct exact IDs, ranked by likelihood; do not pad answers. '
                        'Do not enforce distinct categories. The true number of causes is unknown.',
            'tool_mapping': {'old30': obj['legacy_mechanism_mapping'],
                             'native_overrides': obj['native_mapping']['dbot']}}


def log_evidence(roots, log):
    """Materialize ONLY method-supplied T# line references from the actual input.

    Metric references, model prose and unresolvable references are not log evidence.
    A root that supplied no such references contributes nothing.
    """
    if log is None:
        return []
    wanted = {}
    for rank, root in enumerate(roots, 1):
        refs = root.get('evidence_lines') or {}
        if not isinstance(refs, dict):
            continue
        for ref, numbers in refs.items():
            if not str(ref).startswith('T') or not isinstance(numbers, (list, tuple)):
                continue
            for number in numbers:
                if isinstance(number, int) and not isinstance(number, bool) and number > 0:
                    wanted.setdefault(number, []).append((rank, str(ref)))
    if not wanted:
        return []
    evidence = []
    with Path(log).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            for rank, ref in dict.fromkeys(wanted.get(number, [])):
                evidence.append({'candidate_rank': rank, 'ref': ref, 'line_number': number,
                                 'text': line.rstrip('\r\n'), 'source': 'log', 'verified': True})
            if number >= max(wanted):
                break
    return sorted(evidence, key=lambda x: (x['candidate_rank'], x['line_number'], x['ref']))
