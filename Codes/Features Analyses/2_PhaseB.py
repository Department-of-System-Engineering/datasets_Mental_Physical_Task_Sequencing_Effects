#!/usr/bin/env python3
"""PHASE B — Bootstrap cluster stability and correlation-threshold sensitivity.

Uses the D matrices exported by Phase A, so the D definitions, baseline
correction and the eligible features are unchanged. No re-estimation of LMM
models is performed here; Phase B diagnoses FEATURE-REDUCTION ROBUSTNESS.

Run in Spyder or a terminal:
  python PhaseB_D_Bootstrap_Threshold_Sensitivity.py \
      --phasea ALLFEATURES_PhaseA_Hierarchical_Medoid.xlsx \
      --output ALLFEATURES_PhaseB_Stability_Sensitivity.xlsx

Dependencies: numpy, pandas, scipy, openpyxl (the same packages used for
Excel I/O and clustering in the Phase A script).

Methods:
- 1000 participants-with-replacement bootstrap samples, 26 draws per sample;
  an entire participant D vector is resampled as one unit.
- Primary absolute Spearman threshold 0.80; hierarchical complete linkage;
  correlation medoid = highest mean abs Spearman rho to other cluster members.
- Repeat the clustering/medoid selection on the SAME original D matrices at
  thresholds 0.70, 0.80, and 0.90 (no researcher degrees of freedom based on p).
- Report feature-specific selection probabilities, cluster co-assignment,
  original-cluster pair retention, and the number of clusters over resamples.

WARNING: This does NOT correct the selected-feature LMM p-values for selection
on D. It does not yield independent validation or prove physiological effects.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

# pandas is used for compatible Excel I/O in a standard Spyder/Phase A environment
import pandas as pd

PRIMARY_THRESHOLD = 0.80
THRESHOLDS = (0.70, 0.80, 0.90)
BOOTSTRAPS = 1000
SEED = 20261030
MIN_PAIRWISE_N = 10


def spearman_abs(X: np.ndarray, min_pairs=MIN_PAIRWISE_N):
    """Abs Spearman pairwise matrix with undefined pairs assigned similarity 0.

    Fast exactly equivalent rank-correlation path for complete D matrices;
    pairwise-complete correlations for incomplete matrices as in Phase A.
    """
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    if np.isfinite(X).all():
        ranks = rankdata(X, axis=0, method='average')
        with np.errstate(invalid='ignore', divide='ignore'):
            C = np.corrcoef(ranks, rowvar=False)
        C = np.atleast_2d(C)
    else:
        C = np.zeros((p, p), dtype=float)
        for j in range(p):
            for k in range(j+1, p):
                good = np.isfinite(X[:,j]) & np.isfinite(X[:,k])
                if good.sum() >= min_pairs:
                    with np.errstate(invalid='ignore'):
                        r = spearmanr(X[good,j], X[good,k]).statistic
                    C[j,k] = C[k,j] = float(r) if np.isfinite(r) else 0.
    C = np.abs(np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0))
    C = np.clip((C+C.T)/2, 0, 1)
    np.fill_diagonal(C, 1.0)
    return C


def cluster_medoid(C: np.ndarray, names: list[str], threshold: float, completeness=None):
    """Same algorithm as Phase A: complete linkage on d=1-|Spearman rho|.

    Input names MUST be in sorted order for reproducible tie handling.
    """
    n = len(names)
    if completeness is None:
        completeness = np.ones(n)
    if n == 1:
        group_labels = np.ones(1, dtype=int)
    else:
        dist = np.clip(1-C, 0, 1)
        np.fill_diagonal(dist, 0.0)
        tree = linkage(squareform(dist, checks=True), method='complete', optimal_ordering=False)
        group_labels = fcluster(tree, t=1-threshold, criterion='distance')
    clusters = {}
    for idx, label in enumerate(group_labels):
        clusters.setdefault(int(label), []).append(idx)
    ordered = sorted((sorted(v) for v in clusters.values()), key=lambda inds: names[inds[0]])
    label_by_feature = np.zeros(n, dtype=int)
    medoid_idx = []
    cluster_rows = []
    for cluster_id, idxs in enumerate(ordered, 1):
        label_by_feature[idxs] = cluster_id
        if len(idxs)==1:
            rep_idx = idxs[0]
            mean_corr = np.nan
            min_corr = np.nan
        else:
            means = []
            for idx in idxs:
                others = [j for j in idxs if j != idx]
                means.append((float(C[idx,others].mean()), idx))
            rep_idx = sorted(means, key=lambda z:(-z[0], -completeness[z[1]], names[z[1]]))[0][1]
            others = [j for j in idxs if j != rep_idx]
            mean_corr = float(C[rep_idx,others].mean())
            min_corr = float(C[rep_idx,others].min())
        medoid_idx.append(rep_idx)
        cluster_rows.append({
            'ClusterID': cluster_id, 'ClusterSize':len(idxs),
            'Representative':names[rep_idx], 'Medoid_MeanAbsRho':mean_corr,
            'Medoid_MinAbsRho':min_corr,
            'Members':', '.join(names[j] for j in idxs)})
    return label_by_feature, medoid_idx, cluster_rows


def analyze(D: np.ndarray, features: list[str], participants: list[str], task: str,
            boots=BOOTSTRAPS, seed=SEED):
    if len(participants)<5:
        raise ValueError('Too few participants for stability analysis')
    if len(features)<2:
        raise ValueError('Need at least two features')
    X=np.asarray(D, dtype=float)
    if X.shape != (len(participants), len(features)):
        raise ValueError(f'{task}: D shape inconsistent with features/participants')
    if len(set(participants))!=len(participants) or len(set(features))!=len(features):
        raise ValueError(f'{task}: duplicated participants or feature names')
    if sorted(features)!=features:
        raise ValueError('Features must be sorted lexicographically')
    coverage=np.isfinite(X).mean(axis=0)
    C=spearman_abs(X)
    reference_labels, reference_medoids, reference_clusters=cluster_medoid(
        C,features,PRIMARY_THRESHOLD,coverage)
    reference_reps=set(reference_medoids)
    threshold_summaries=[]; threshold_clusters=[]; threshold_features=[]
    memberships={}
    for threshold in THRESHOLDS:
        labels,medoids,clusters=cluster_medoid(C,features,threshold,coverage)
        memberships[threshold]=(labels,medoids)
        repset=set(medoids)
        reference_intersection=len(reference_reps & repset)
        n_singleton=sum(c['ClusterSize']==1 for c in clusters)
        threshold_summaries.append({
            'Task':task,'Threshold':threshold,'N_participants':len(participants),
            'N_eligible_features':len(features),'N_clusters':len(clusters),
            'N_singletons':n_singleton,'N_multifeature_clusters':len(clusters)-n_singleton,
            'N_medoids':len(medoids),'Medoids_shared_with_0.80':reference_intersection,
            'Medoid_Jaccard_vs_0.80':reference_intersection / len(reference_reps|repset),
            'Medoid_overlap_fraction_of_primary':reference_intersection / len(reference_reps)})
        for c in clusters:
            threshold_clusters.append({'Task':task,'Threshold':threshold,**c})
        medoidset=set(medoids)
        for idx,f in enumerate(features):
            threshold_features.append({'Task':task,'Threshold':threshold,
                                       'Feature':f,'ClusterID':int(labels[idx]),
                                       'Selected_as_medoid':int(idx in medoidset)})
    rng=np.random.default_rng(seed)
    p=len(features); n=len(participants)
    medoid_counts=np.zeros(p, dtype=np.int32)
    singleton_counts=np.zeros(p, dtype=np.int32)
    coassign=np.zeros((p,p), dtype=np.int32)
    boot_summary=[]
    for b in range(boots):
        sample=rng.integers(0,n,size=n)
        x_b=X[sample]
        cb=spearman_abs(x_b)
        labels_b, medoids_b, clusters_b = cluster_medoid(cb,features,PRIMARY_THRESHOLD,
                                                       np.isfinite(x_b).mean(axis=0))
        medoid_counts[medoids_b]+=1
        coassign += (labels_b[:,None]==labels_b[None,:]).astype(np.int32)
        singleton_counts += np.bincount(labels_b, minlength=max(labels_b)+1)[labels_b]==1
        mb=set(medoids_b)
        overlap=len(mb & reference_reps)
        boot_summary.append({
            'Task':task,'Iteration':b+1,'N_unique_participants':len(np.unique(sample)),
            'N_clusters':len(clusters_b),
            'N_singleton_clusters':sum(c['ClusterSize']==1 for c in clusters_b),
            'N_representatives_shared_with_original':overlap,
            'Medoid_Jaccard_vs_original':overlap/len(mb|reference_reps)})
        if (b+1)%200==0 or b+1==boots:
            print(f'  {task}: bootstrap {b+1}/{boots}',flush=True)
    coclust=coassign/boots
    orig_cluster_ids={f:int(reference_labels[j]) for j,f in enumerate(features)}
    original_medoid_names={c['ClusterID']:c['Representative'] for c in reference_clusters}
    feature_rows=[]
    for j,f in enumerate(features):
        members=np.flatnonzero(reference_labels==reference_labels[j]); other=members[members!=j]
        freq_original_with_others=float(coclust[j,other].mean()) if len(other) else np.nan
        feature_rows.append({
            'Task':task,'Feature':f,'OriginalClusterID':int(reference_labels[j]),
            'OriginalClusterSize':len(members),
            'OriginalClusterMedoid':original_medoid_names[int(reference_labels[j])],
            'IsOriginalMedoid':int(j in reference_reps),
            'MedoidSelectionCount':int(medoid_counts[j]),
            'MedoidSelectionFrequency':float(medoid_counts[j]/boots),
            'SingletonCount':int(singleton_counts[j]),
            'SingletonFrequency':float(singleton_counts[j]/boots),
            'MeanCoClusterWithOtherOriginalMembers':freq_original_with_others})
    cluster_stability=[]
    for c in reference_clusters:
        members=np.flatnonzero(reference_labels==c['ClusterID'])
        if len(members)>1:
            v=coclust[np.ix_(members,members)]
            pair=v[np.triu_indices(len(members),1)]
            mean_pair=float(pair.mean());min_pair=float(pair.min())
            exact_group=float(np.mean([0.0])) # not reported: exact recovery requires replicate partitions
            singleton_frequency=np.nan
        else:
            mean_pair=np.nan;min_pair=np.nan
            singleton_frequency=float(singleton_counts[members[0]]/boots)
        cluster_stability.append({'Task':task,'ClusterID':c['ClusterID'],
             'ClusterSize':c['ClusterSize'],'OriginalMedoid':c['Representative'],
             'OriginalMedoidSelectionFrequency':float(medoid_counts[members[0]]/boots)
                if len(members)==1 else float(medoid_counts[features.index(c['Representative'])]/boots),
             'MeanOriginalPairCoClusterFrequency':mean_pair,
             'MinOriginalPairCoClusterFrequency':min_pair,
             'OriginalSingletonRemainsSingletonFrequency':singleton_frequency})
    coclust_rows=[]
    for i,f in enumerate(features):
        coclust_rows.append([f]+[float(z) for z in coclust[i]])
    summary=[
        {'Task':task,'Metric':'N_participants','Value':n},
        {'Task':task,'Metric':'N_features','Value':p},
        {'Task':task,'Metric':'N_bootstraps','Value':boots},
        {'Task':task,'Metric':'Bootstrap_seed','Value':seed},
        {'Task':task,'Metric':'Primary_threshold','Value':PRIMARY_THRESHOLD},
        {'Task':task,'Metric':'Original_clusters','Value':len(reference_clusters)},
        {'Task':task,'Metric':'Original_singleton_clusters','Value':sum(c['ClusterSize']==1 for c in reference_clusters)},
        {'Task':task,'Metric':'Bootstrap_mean_clusters','Value':float(np.mean([x['N_clusters'] for x in boot_summary]))},
        {'Task':task,'Metric':'Bootstrap_SD_clusters','Value':float(np.std([x['N_clusters'] for x in boot_summary],ddof=1))},
        {'Task':task,'Metric':'Bootstrap_clusters_2.5pct','Value':float(np.percentile([x['N_clusters'] for x in boot_summary],2.5))},
        {'Task':task,'Metric':'Bootstrap_clusters_97.5pct','Value':float(np.percentile([x['N_clusters'] for x in boot_summary],97.5))},
        {'Task':task,'Metric':'Bootstrap_mean_medoid_Jaccard','Value':float(np.mean([x['Medoid_Jaccard_vs_original'] for x in boot_summary]))},
    ]
    return {'summary':summary,'threshold_summaries':threshold_summaries,
            'threshold_clusters':threshold_clusters,'threshold_features':threshold_features,
            'feature_rows':feature_rows,'cluster_stability':cluster_stability,
            'bootstrap_runs':boot_summary,
            'coassign_rows':coclust_rows,'coassign_header':['Feature']+features}


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phasea',type=Path,default=here/'ALLFEATURES_PhaseA_Hierarchical_Medoid.xlsx')
    parser.add_argument('--output',type=Path,default=here/'ALLFEATURES_PhaseB_Stability_Sensitivity.xlsx')
    parser.add_argument('--bootstraps',type=int,default=BOOTSTRAPS)
    parser.add_argument('--seed',type=int,default=SEED)
    args,_=parser.parse_known_args() # Spyder may supply its own args
    if args.bootstraps<1: raise ValueError('--bootstraps must be positive')
    if not args.phasea.is_file(): raise FileNotFoundError(args.phasea)
    if args.phasea.resolve()==args.output.resolve():
        raise ValueError('Do not overwrite the Phase A workbook')
    results=[]
    for task, sheet in [('Mental','D_Mental_Wide'),('Physical','D_Physical_Wide')]:
        df=pd.read_excel(args.phasea,sheet_name=sheet)
        if df.columns[0]!='Participant': raise ValueError(f'{sheet} first column must be Participant')
        features=sorted(df.columns[1:].tolist())
        participants=df['Participant'].astype(str).tolist()
        D=df[features].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
        print(f'{task}: {len(participants)} participants, {len(features)} D features',flush=True)
        result=analyze(D,features,participants,task,boots=args.bootstraps,
                       seed=args.seed+(0 if task=='Mental' else 1))
        results.append(result)
    content={
        'Overview':[x for r in results for x in r['summary']],
        'Threshold_Summary':[x for r in results for x in r['threshold_summaries']],
        'Threshold_Clusters':[x for r in results for x in r['threshold_clusters']],
        'Threshold_Features':[x for r in results for x in r['threshold_features']],
        'Bootstrap_FeatureFreq':[x for r in results for x in r['feature_rows']],
        'Bootstrap_ClusterStab':[x for r in results for x in r['cluster_stability']],
        'Bootstrap_Runs':[x for r in results for x in r['bootstrap_runs']],
        'CoCluster_Mental':pd.DataFrame(results[0]['coassign_rows'],columns=results[0]['coassign_header']),
        'CoCluster_Physical':pd.DataFrame(results[1]['coassign_rows'],columns=results[1]['coassign_header'])}
    with pd.ExcelWriter(args.output,engine='openpyxl') as writer:
        for name,rows in content.items():
            frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
            frame.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name]
            ws.freeze_panes='B2' if name.startswith('CoCluster_') else 'A2'
            ws.auto_filter.ref=ws.dimensions
    print(f'Saved: {args.output}',flush=True)
    print('NOTE: Phase B assesses selection robustness only, not LMM post-selection validity.',flush=True)

if __name__=='__main__':
    main()
