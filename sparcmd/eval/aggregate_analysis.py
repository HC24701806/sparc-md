# Copyright (c) 2024 Bowen Jing, Bonnie Berger, Tommi Jaakkola

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import warnings
import numpy as np
import pandas as pd
import scipy.stats


def correlations(a, b, prefix=''):
    return {
        prefix + 'pearson': scipy.stats.pearsonr(a, b)[0],
        prefix + 'spearman': scipy.stats.spearmanr(a, b)[0],
        prefix + 'kendall': scipy.stats.kendalltau(a, b)[0],
    }


def analyze_data(data):
    if not data:
        raise ValueError("No systems scored successfully in full evaluation")
    df = []
    for name, out in data.items():
        item = {
            'name': name,
            'md_pairwise': out['ref_mean_pairwise_rmsd'],
            'af_pairwise': out['af_mean_pairwise_rmsd'],
            'cosine_sim': abs(out['cosine_sim']),
            'emd_mean': np.square(out['emd_mean']).mean() ** 0.5,
            'emd_var': np.square(out['emd_var']).mean() ** 0.5,
        } | correlations(out['af_rmsf'], out['ref_rmsf'], prefix='rmsf_')
        if 'EMD,ref' not in out:
            out['EMD,ref'] = out['EMD-2,ref']
            out['EMD,af2'] = out['EMD-2,af2']
            out['EMD,joint'] = out['EMD-2,joint']
        for emd_dict, emd_key in [
            (out['EMD,ref'], 'ref'),
            (out['EMD,joint'], 'joint')
        ]:
            item.update({
                emd_key + 'emd': emd_dict['ref|af'],
                emd_key + 'emd_tr': emd_dict['ref mean|af mean'],
                emd_key + 'emd_int': (emd_dict['ref|af']**2 - emd_dict['ref mean|af mean']**2)**0.5,
            })
    
        try:
            crystal_contact_mask = out['crystal_distmat'] < 0.8
            ref_transient_mask = (~crystal_contact_mask) & (out['ref_contact_prob'] > 0.1)
            af_transient_mask = (~crystal_contact_mask) & (out['af_contact_prob'] > 0.1)
            ref_weak_mask = crystal_contact_mask & (out['ref_contact_prob'] < 0.9)
            af_weak_mask = crystal_contact_mask & (out['af_contact_prob'] < 0.9)
            item.update({
                'weak_contacts_iou': (ref_weak_mask & af_weak_mask).sum() / (ref_weak_mask | af_weak_mask).sum(),
                'transient_contacts_iou': (ref_transient_mask & af_transient_mask).sum() / (ref_transient_mask | af_transient_mask).sum() 
            })
        except:
            item.update({
                'weak_contacts_iou': np.nan,
                'transient_contacts_iou': np.nan, 
            })
        sasa_thresh = 0.02
        buried_mask = out['crystal_sasa'][0] < sasa_thresh
        ref_sa_mask = (out['ref_sa_prob'] > 0.1) & buried_mask
        af_sa_mask = (out['af_sa_prob'] > 0.1) & buried_mask
    
        item.update({
            'num_sasa': ref_sa_mask.sum(),
            'sasa_iou': (ref_sa_mask & af_sa_mask).sum() / (ref_sa_mask | af_sa_mask).sum(),
        })
        item.update(correlations(out['ref_mi_mat'].flatten(), out['af_mi_mat'].flatten(), prefix='exposon_mi_'))
        df.append(item)
    df = pd.DataFrame(df).set_index('name')#.join(val_df)
    all_ref_rmsf = np.concatenate([data[name]['ref_rmsf'] for name in df.index])
    all_af_rmsf = np.concatenate([data[name]['af_rmsf'] for name in df.index])
    return all_ref_rmsf, all_af_rmsf, df, data


def _pearson(a, b):
    """Pearson r, or nan when there are too few points (e.g. a single system)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.size < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return scipy.stats.pearsonr(a, b)[0]


def _safe_ratio(numerator, denominator):
    """Return numerator / denominator, or nan for a missing/zero denominator."""
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return float("nan")
    return numerator / denominator


def aggregate_distribution_metrics(data):
    """Aggregate only the distribution metrics used for train-set evaluation."""
    if not data:
        raise ValueError("No systems scored successfully in distribution evaluation")
    rows = []
    for out in data.values():
        ref_emd = out.get('EMD,ref', out.get('EMD-2,ref'))
        joint_emd = out.get('EMD,joint', out.get('EMD-2,joint'))
        rows.append({
            'emd_mean': np.square(out['emd_mean']).mean() ** 0.5,
            'emd_var': np.square(out['emd_var']).mean() ** 0.5,
            'refemd': ref_emd['ref|af'],
            'jointemd': joint_emd['ref|af'],
        })

    df = pd.DataFrame(rows)
    metrics = {
        'RMWD': np.sqrt(df.emd_mean**2 + df.emd_var**2).median(),
        'RMWD trans': df.emd_mean.median(),
        'RMWD var': df.emd_var.median(),
        'MD PCA W2': df.refemd.median(),
        'Joint PCA W2': df.jointemd.median(),
    }
    return pd.DataFrame.from_dict(metrics, orient='index', columns=['value'])


def aggregate_temporal_metrics(data):
    """Summarize temporal scores and correlate run and lag means across systems."""
    rows = []
    for out in data.values():
        row = {}
        for key, label in (('acf', 'ACF'), ('vamp2', 'VAMP-2')):
            reference = out[f'ref_{key}'].mean(0)
            generated = out[f'af_{key}']
            row[f'MD {label}'] = reference.mean()
            row[label] = generated.mean()
            row[f'{label} dev'] = np.abs(generated - reference).mean()
        rows.append(row)
    metrics = pd.DataFrame(rows).median().to_dict()
    for key, label in (('acf_pc', 'ACF PC r'), ('vamp2_pc', 'VAMP-2 PC r')):
        reference = [out[f'ref_{key}'].mean() for out in data.values()]
        generated = [out[f'af_{key}'].mean() for out in data.values()]
        metrics[label] = _pearson(reference, generated)
    return metrics


def aggregate(data):
    """Aggregate per-system analysis dictionaries into one row per metric.

    Args:
        data: {system_name: out_dict} as produced by
            ``analyze_ensemble.run_analysis`` (fed in memory, never from disk).

    Returns:
        A DataFrame indexed by metric name with a single value column.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_rmsf, af_rmsf, df, _ = analyze_data(data)

    md_pairwise = df.md_pairwise.median()
    generated_pairwise = df.af_pairwise.median()
    md_rmsf = np.median(ref_rmsf)
    generated_rmsf = np.median(af_rmsf)
    data = {
        'count': len(df),
        'MD pairwise RMSD': md_pairwise,
        'Pairwise RMSD': generated_pairwise,
        'Pairwise RMSD ratio': _safe_ratio(generated_pairwise, md_pairwise),
        'Pairwise RMSD r': _pearson(df.md_pairwise, df.af_pairwise),
        'MD RMSF': md_rmsf,
        'RMSF': generated_rmsf,
        'RMSF ratio': _safe_ratio(generated_rmsf, md_rmsf),
        'Global RMSF r': _pearson(ref_rmsf, af_rmsf),
        'Per target RMSF r': df.rmsf_pearson.median(),
        'RMWD': np.sqrt(df.emd_mean**2 + df.emd_var**2).median(),
        'RMWD trans': df.emd_mean.median(),
        'RMWD var': df.emd_var.median(),
        'MD PCA W2': df.refemd.median(),
        'Joint PCA W2': df.jointemd.median(),
        'PC sim > 0.5 %': (df.cosine_sim > 0.5).mean() * 100,
        'Weak contacts J': df.weak_contacts_iou.median(),
        'Transient contacts J': df.transient_contacts_iou.median(),
        'Exposed residue J': df.sasa_iou.median(),
        'Exposed MI matrix rho': df.exposon_mi_spearman.median(),
        **aggregate_temporal_metrics(data),
    }
    return pd.DataFrame.from_dict(data, orient='index', columns=['value'])
