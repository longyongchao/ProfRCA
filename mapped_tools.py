"""Opt-in full-probability projection into an explicitly supplied answer space.

Legacy classifiers and their serialized bytes stay unchanged. This projection
is applied before probability thresholds, ranking and candidate truncation.
"""
from __future__ import annotations

import numpy as np

from .metric_classifier import (MIN_COVERAGE, MIN_PROB, MetricClassifier,
                                MetricEnsemble, ServiceFaultClassifier,
                                case_context, service_table)


def _ids(tool, space):
    from .mechanisms import NATIVE
    mapping = space['tool_mapping']
    projected = []
    for native in tool.labels:
        original = (tool.label_info.get(native) or {}).get('mechanism_id') or NATIVE.get(native)
        gid = mapping.get('native_overrides', {}).get(native) or mapping['old30'].get(original)
        if gid not in space['category']:
            raise ValueError(f'Tool label has no answer-space mapping: {native}')
        projected.append(gid)
    return projected


def _aggregate(labels, probs):
    if len(labels)!=len(probs) or not np.isfinite(probs).all() or np.any(np.asarray(probs)<0):
        raise ValueError('Expected one finite nonnegative probability for every native class')
    out = {}
    for gid, prob in zip(labels, probs):
        out[gid] = out.get(gid, 0.) + float(prob)
    return out


def diagnose_mapped_tool(tool, wide, space, time_col='time'):
    cov = tool.coverage(wide, time_col)
    if cov < MIN_COVERAGE:
        return None
    projected = _ids(tool, space)
    evidence = {}
    locations = {}
    if isinstance(tool, ServiceFaultClassifier):
        table = service_table(wide, tool.kinds, time_col)
        if not table:
            return None
        ranked = tool.rank(table)
        total = sum(float(p) for _, p in ranked)
        if not np.isfinite(total) or total <= 0:
            return None
        ctx = case_context(table, tool.kinds)
        scores = {}
        strongest = {}
        # The location posterior is not a calibrated categorical distribution.
        # Normalize it as mixture weights; include ALL entities and fault classes.
        for ent, ps in ranked:
            local = _aggregate(projected, tool.fault_proba(table, ent, ctx))
            for gid, pf in local.items():
                contribution = float(ps) / total * pf
                scores[gid] = scores.get(gid, 0.) + contribution
                if contribution > strongest.get(gid, -1.):
                    strongest[gid], locations[gid] = contribution, ent
        rule = 'all_entity_normalized_localization_weighted_full_fault_mixture'
    elif isinstance(tool, (MetricClassifier, MetricEnsemble)):
        members = tool.members if isinstance(tool, MetricEnsemble) else [tool]
        preds = [m.predict(wide, time_col) for m in members]
        probs = np.mean([p for p, _ in preds], axis=0)
        scores = _aggregate(projected, probs)
        for i, gid in enumerate(projected):
            evidence.setdefault(gid, [])
            for _, ev in preds:
                evidence[gid].extend(ev[i])
        rule = 'full_native_probabilities_sum_by_target_after_equal_member_average'
    else:
        raise TypeError('Explicit answer-space projection does not support this tool class')
    supported=set(scores)
    scores={gid:scores.get(gid,0.) for gid in space['category']}
    assert all(np.isfinite(v) and v >= 0 for v in scores.values())
    order = sorted(scores, key=lambda gid: (-scores[gid], gid))
    order = [gid for gid in order if scores[gid] >= MIN_PROB][:space.get('max_candidates', 4)] or order[:1]
    roots = []
    for gid in order:
        roots.append({'mechanism_id': gid, 'type': space['category'][gid],
                      'headline': space.get('names', {}).get(gid, gid),
                      'description': space['descriptions'][gid],
                      'label': gid, 'native_labels': [n for n, target in zip(tool.labels, projected) if target==gid],
                      'probability': round(scores[gid], 8), 'location': locations.get(gid),
                      'metric_evidence': list(dict.fromkeys(evidence.get(gid, []))),
                      'evidence_templates': [], 'evidence_refs': []})
    return {'root_causes': roots, 'coverage': round(cov, 3),
            'projection': {'version': space['version'], 'rule': rule,
                           'scores_are_calibrated_probabilities': False,
                           'full_target_scores': scores,
                           'unsupported_target_ids':sorted(set(scores)-supported)}}
