"""Threshold-specific LMM sensitivity review (Spyder-compatible, corrected flag parsing).

Place this script and the following files in the SAME folder:
  1. ALL_FEATURES.xlsx              (or ALL_FEATURES(1).xlsx)
  2. ALLFEATURES_PhaseA_Hierarchical_Medoid.xlsx
  3. Either:
     - ALLFEATURES_PhaseB_Stability_Sensitivity.xlsx (full Phase B output), OR
     - PhaseB_Complete_Audit_CSV.zip                 (full Phase B CSV archive)

IMPORTANT: ALLFEATURES_PhaseB_Stability_Sensitivity_SUMMARY.xlsx does NOT
contain Threshold_Features and is insufficient by itself.

Runs existing Phase A fits for medoids retained at 0.80, estimates additional
models for medoids at 0.70/0.90, then reapplies BH-FDR for each threshold and
predefined comparison family. The results are exploratory, not selective-inference
corrected.  Dependencies: numpy, pandas, scipy, statsmodels, openpyxl.

Generated outputs:
  ALLFEATURES_Threshold_Specific_LMM_Review.xlsx
  Threshold_Specific_LMM_Full_Audit.zip
"""
import csv,io,zipfile,math,warnings
import pandas as pd
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests
P=Path(__file__).parent
TH=(.7,.8,.9)
SEGS={'Mental':['CM1','CM2','AM1','AM2'],'Physical':['CP1','CP2','AP1','AP2']}
SEGS['CrossTask']=SEGS['Mental']+SEGS['Physical']
PAIRS={'Mental':[('CM2_vs_CM1',{'CM2':1,'CM1':-1}),('AM2_vs_AM1',{'AM2':1,'AM1':-1}),('CM1_vs_AM1',{'CM1':1,'AM1':-1}),('CM2_vs_AM2',{'CM2':1,'AM2':-1})],
'Physical':[('CP2_vs_CP1',{'CP2':1,'CP1':-1}),('AP2_vs_AP1',{'AP2':1,'AP1':-1}),('CP1_vs_AP1',{'CP1':1,'AP1':-1}),('CP2_vs_AP2',{'CP2':1,'AP2':-1})],
'CrossTask':[('CM2_vs_CP1',{'CM2':1,'CP1':-1}),('AM1_vs_AP1',{'AM1':1,'AP1':-1}),('AM2_vs_AP2',{'AM2':1,'AP2':-1}),
('Mean(CP1,CP2)_minus_Mean(CM1,CM2)',{'CP1':.5,'CP2':.5,'CM1':-.5,'CM2':-.5}),
('Mean(AP1,AP2)_minus_Mean(AM1,AM2)',{'AP1':.5,'AP2':.5,'AM1':-.5,'AM2':-.5}),
('Mean(CM1,CM2)_minus_Mean(AM1,AM2)',{'CM1':.5,'CM2':.5,'AM1':-.5,'AM2':-.5})]}
DID={'Mental':('DID_(CM2-CM1)-(AM2-AM1)',{'CM2':1,'CM1':-1,'AM2':-1,'AM1':1}),
'Physical':('DID_(CP2-CP1)-(AP2-AP1)',{'CP2':1,'CP1':-1,'AP2':-1,'AP1':1})}
def table(path, name):
    frame = pd.read_excel(path, sheet_name=name)
    # NaN missing values are not truthy strings in the following dictionaries.
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient='records')

PHASE_A = P/'ALLFEATURES_PhaseA_Hierarchical_Medoid.xlsx'
PHASE_B = P/'ALLFEATURES_PhaseB_Stability_Sensitivity.xlsx'
PHASE_B_ZIP = P/'PhaseB_Complete_Audit_CSV.zip'
FEATURES = P/'ALL_FEATURES.xlsx'
if not FEATURES.exists():
    FEATURES = P/'ALL_FEATURES(1).xlsx'

for path in [PHASE_A, FEATURES]:
    if not path.is_file():
        raise FileNotFoundError(f'Required input not found: {path}')
if not PHASE_B.is_file() and not PHASE_B_ZIP.is_file():
    raise FileNotFoundError(
        'Need Phase B full Excel (ALLFEATURES_PhaseB_Stability_Sensitivity.xlsx) '
        'or PhaseB_Complete_Audit_CSV.zip alongside this script. '
        'The SUMMARY workbook alone does not contain all feature selections.')

print('Reading Phase A...',flush=True)
raw={};log={};ref={}
for task,suf,logname,repname,col in [('Mental','Mental','FitLog_Mental','Reps_Mental','Representative'),('Physical','Physical','FitLog_Physical','Reps_Physical','Representative'),('CrossTask','CrossTask','FitLog_CrossTask','Shared_Reps','SharedRepresentative')]:
 for sheet in [f'LMM_{suf}_Contrasts']+([f'DID_{suf}_Contrast'] if task!='CrossTask' else []):
  for r in table(PHASE_A,sheet):raw[(task,r['Feature'],r['Contrast'])]=r
 for r in table(PHASE_A,logname):log[(task,r['Feature'])]=r
 ref[task]={r[col] for r in table(PHASE_A,repname)}
print('Reading Phase B selections...',flush=True)
if PHASE_B.is_file():
    try:
        rows = table(PHASE_B, 'Threshold_Features')
        print('Using Phase B full Excel workbook:', PHASE_B.name,flush=True)
    except ValueError as exc:
        if not PHASE_B_ZIP.is_file():
            raise ValueError('Full Phase B workbook must have Threshold_Features sheet') from exc
        with zipfile.ZipFile(PHASE_B_ZIP) as z:
            rows=list(csv.DictReader(io.TextIOWrapper(z.open('Threshold_Features.csv'))))
        print('Using Phase B CSV archive instead',flush=True)
else:
    with zipfile.ZipFile(PHASE_B_ZIP) as z:
        rows=list(csv.DictReader(io.TextIOWrapper(z.open('Threshold_Features.csv'))))
    print('Using Phase B CSV archive:',PHASE_B_ZIP.name,flush=True)
def is_selected(value):
    """Accept Excel numeric/bool flags and CSV text flags without ambiguity."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        return np.isfinite(float(value)) and float(value) == 1.0
    except (TypeError, ValueError):
        return str(value).strip().lower() in {'true', 'yes'}

selected={}
for task in ('Mental','Physical'):
    for t in TH:
        selected[task,t]={
            str(r['Feature']).strip() for r in rows
            if str(r['Task']).strip().lower()==task.lower()
            and abs(float(r['Threshold'])-t)<1e-7
            and is_selected(r.get('Selected_as_medoid'))
        }
for t in TH:
    selected['CrossTask',t]=selected['Mental',t]&selected['Physical',t]
for task in SEGS:
    observed=selected[task,.8]
    expected=ref[task]
    if observed!=expected:
        missing=sorted(expected-observed)
        extra=sorted(observed-expected)
        raise ValueError(
            f'Phase B 0.80 selections do not match Phase A for {task}: '
            f'PhaseA={len(expected)} medoids, PhaseB={len(observed)} medoids; '
            f'missing from PhaseB={missing[:12]}, extra in PhaseB={extra[:12]}. '
            'Please verify Phase A and Phase B were generated from the same input.'
        )
print('Selections at 0.80 reproduce Phase A exactly',flush=True)
need={task:sorted(set.union(*(selected[task,t] for t in TH))-ref[task]) for task in SEGS}
print('New LMM fits',{task:len(f) for task,f in need.items()},flush=True)
print('Reading original raw feature workbook...',flush=True)
df=pd.read_excel(FEATURES)
df.columns=[str(c).strip() for c in df.columns]
for req in ('Participant','Segment'):
    if req not in df.columns: raise ValueError(f'Missing {req} in {FEATURES.name}')
df['Participant']=df['Participant'].astype(str).str.strip()
df['Segment']=df['Segment'].astype(str).str.strip()
if df.duplicated(['Participant','Segment']).any():
    raise ValueError('Expected one row per participant and segment')
orig={(str(r['Participant']),str(r['Segment'])):r for r in df.to_dict('records')}
pids=sorted({x[0] for x in orig})
print(f'Original input: {FEATURES.name}, participants={len(pids)}, rows={len(df)}',flush=True)
for pid in pids:
    if (pid,'baseline') not in orig:
        raise ValueError(f'Participant {pid} has no baseline')

def fit(task,feat):
 segs=SEGS[task];y=[];X=[];g=[]
 for i,p in enumerate(pids):
  b=orig[(p,'baseline')].get(feat)
  if not isinstance(b,(int,float)) or not np.isfinite(b):continue
  for j,s in enumerate(segs):
   o=orig.get((p,s));val=o.get(feat) if o else None
   if not isinstance(val,(int,float)) or not np.isfinite(val):continue
   y.append(float(val)-float(b));X.append([1.]+[float(j==k) for k in range(1,len(segs))]);g.append(i)
 y=np.array(y);X=np.array(X);g=np.array(g)
 lg={'Feature':feat,'N_rows':len(y),'N_participants':len(set(g)),'Converged':False,'Optimizer':'','Warnings':'','Status':''}
 if np.linalg.matrix_rank(X)<len(segs):lg['Status']='rank_error';return {},lg
 result=None;notes=[]
 for method in ['lbfgs','powell','nm']:
  try:
   with warnings.catch_warnings(record=True) as cs:
    warnings.simplefilter('always');res=MixedLM(y,X,groups=g,exog_re=np.ones((len(y),1))).fit(reml=False,method=method,maxiter=2000,disp=False)
   if res.converged:
    result=res;lg.update(Converged=True,Optimizer=method,Status='ok',Warnings=' | '.join(sorted(set(str(x.message) for x in cs)))[:1500]);break
   notes.append(f'{method} nonconverged')
  except Exception as exc:notes.append(f'{method}: {str(exc)[:90]}')
 if result is None:lg.update(Status='model_failure',Warnings=' | '.join(notes));return {},lg
 beta=np.asarray(result.fe_params,float);cov=np.asarray(result.cov_params(),float)[:len(segs),:len(segs)]
 results={}
 for name,weights in PAIRS[task]+([DID[task]] if task!='CrossTask' else []):
  L=np.array([sum(weights.values())]+[weights.get(s,0) for s in segs[1:]])
  est=float(L@beta);var=float(L@cov@L);se=math.sqrt(var) if np.isfinite(var) and var>0 else float('nan')
  z=est/se if se>0 else float('nan');p=float(2*stats.norm.sf(abs(z))) if np.isfinite(z) else float('nan')
  results[name]={'Contrast':name,'Estimate':est,'SE':se,'z':z,'p':p,'CI95_Lower_unadjusted':est-1.959963984540054*se,'CI95_Upper_unadjusted':est+1.959963984540054*se}
 return results,lg

count=0;tot=sum(len(v) for v in need.values())
for task in SEGS:
 for f in need[task]:
  out,lg=fit(task,f);log[task,f]=lg
  for c,r in out.items():raw[task,f,c]=r
  count+=1
  if count%10==0:print('Fitted',count,'/',tot,flush=True)
print('All required models completed',flush=True)

allrows=[];fits=[];summ=[]
for task in SEGS:
 for t in TH:
  fs=sorted(selected[task,t]);types=[('Planned',PAIRS[task])]+([('DID',[DID[task]])] if task!='CrossTask' else [])
  for f in fs:
   l=log.get((task,f),{})
   fits.append({'Task':task,'Threshold':t,'Feature':f,'IsOriginalPhaseAMedoid':int(f in ref[task]),'ReusedPhaseAFit':int(f in ref[task]),**{k:l.get(k) for k in ['Status','Converged','Optimizer','Warnings','N_rows','N_participants']}})
  for fam,defs in types:
   current=[]
   for f in fs:
    for name,_ in defs:
     r=raw.get((task,f,name),{});l=log.get((task,f),{})
     current.append({'Task':task,'Threshold':t,'Family':fam,'Feature':f,'Contrast':name,
      'Estimate':r.get('Estimate'),'SE':r.get('SE'),'z':r.get('z'),'p_raw':r.get('p'),
      'CI95_Lower_unadjusted':r.get('CI95_Lower_unadjusted'),'CI95_Upper_unadjusted':r.get('CI95_Upper_unadjusted'),
      'FitConverged':int(bool(l.get('Converged'))),'FitWarnings':str(l.get('Warnings') or ''),'ReusedPhaseAFit':int(f in ref[task])})
   pvalues=[float(r['p_raw']) if r['p_raw'] is not None and np.isfinite(r['p_raw']) else 1. for r in current]
   adj=multipletests(pvalues,method='fdr_bh')[1]
   for r,ap in zip(current,adj):r['p_FDR']=float(ap);r['FDR_sig']=int(r['p_raw'] is not None and np.isfinite(r['p_raw']) and ap<.05)
   allrows+=current;sig=[r for r in current if r['FDR_sig']]
   summ.append({'Task':task,'Threshold':t,'Family':fam,'N_features':len(fs),'N_tests':len(current),
    'N_significant_comparisons':len(sig),'N_significant_features':len({r['Feature'] for r in sig}),
    'N_model_warnings':sum(bool(log.get((task,f),{}).get('Warnings')) for f in fs),
    'N_failed_models':sum(not bool(log.get((task,f),{}).get('Converged')) for f in fs),
    'Significant_comparisons_with_fit_warnings':sum(bool(r['FitWarnings']) for r in sig)})
  print('Checked',task,t,len(fs),'features',flush=True)
bykey=defaultdict(dict)
for r in allrows:bykey[(r['Task'],r['Family'],r['Feature'],r['Contrast'])][r['Threshold']]=r
comparison=[]
for (task,fam,feat,contrast),entries in sorted(bykey.items()):
 row={'Task':task,'Family':fam,'Feature':feat,'Contrast':contrast}
 for t in TH:
  s=str(t).replace('.','p');r=entries.get(t)
  row['Selected_'+s]=int(r is not None);row['FDR_'+s]=r['p_FDR'] if r else None
  row['Significant_'+s]=r['FDR_sig'] if r else None
 row['Selected_all_three']=int(len(entries)==3)
 row['Significant_all_three']=int(len(entries)==3 and all(x['FDR_sig'] for x in entries.values()))
 row['Significant_any']=int(any(x['FDR_sig'] for x in entries.values()))
 row['Main_0p80_significant']=int(.8 in entries and entries[.8]['FDR_sig'])
 row['Any_fit_warning']=int(bool(log.get((task,feat),{}).get('Warnings')))
 comparison.append(row)
important=[x for x in comparison if x['Significant_any']]
rob=[]
for task in SEGS:
 for fam in (['Planned','DID'] if task!='CrossTask' else ['Planned']):
  a=[x for x in comparison if x['Task']==task and x['Family']==fam]
  rob.append({'Task':task,'Family':fam,'N_distinct_feature_contrasts':len(a),
    'Main0p80_sig':sum(x['Main_0p80_significant'] for x in a),
    'Main0p80_sig_and_sig_all_three':sum(x['Main_0p80_significant'] and x['Significant_all_three'] for x in a),
    'Main0p80_sig_but_not_selected_all_three':sum(x['Main_0p80_significant'] and not x['Selected_all_three'] for x in a),
    'Main0p80_sig_selected_all_three_not_sig_all':sum(x['Main_0p80_significant'] and x['Selected_all_three'] and not x['Significant_all_three'] for x in a),
    'Sig_any_threshold':sum(x['Significant_any'] for x in a),
    'Sig_all_three':sum(x['Significant_all_three'] for x in a)})
print('RESULTS:',flush=True)
for r in summ:print(r,flush=True)
print('ROBUSTNESS:',flush=True)
for r in rob:print(r,flush=True)

READ=[['THRESHOLD-SPECIFIC LMM & FDR AUDIT',''],['Inputs','Original ALL_FEATURES; Phase A; Phase B threshold selections'],
 ['Task-specific families','Mental 4 contrasts; physical 4; cross-task 6; plus mental/physical DID in separate families'],
 ['Method','Segment categorical fixed effect; random participant intercept; ML'],
 ['Fit consistency','Reuse Phase A raw contrasts where available; fit previously untested medoids only'],
 ['BH correction','Applied separately per task × threshold × contrast family (planned versus DID)'],
 ['Raw p values','A given feature/contrast uses the same data and model at all thresholds'],
 ['Meaning of unselected','Not tested at that threshold, NOT a nonsignificant finding'],
 ['Model warnings','Do not equate optimizer convergence with reliable standard errors'],
 ['Inference','Exploratory: D-based feature selection uses same observed schedule changes'],
 ['Intervals','Unadjusted 95% Wald confidence intervals'],
 ['Model fitting environments','Statsmodels MixedLM 1 random intercept, L-BFGS/Powell/Nelder Mead'],
 ['Source Phase A','ALLFEATURES_PhaseA_Hierarchical_Medoid.xlsx'],
 ['Source Phase B','ALLFEATURES_PhaseB_Stability_Sensitivity.xlsx or PhaseB_Complete_Audit_CSV.zip']]
full={'Threshold_Summary':summ,'Robustness_Summary':rob,'Significant_Comparisons':important,
      'All_Comparison_Robustness':comparison,'All_Threshold_Contrasts':allrows,'Model_Diagnostics':fits}
ZIP=P/'Threshold_Specific_LMM_Full_Audit.zip'
with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED) as arch:
 for name,rows in full.items():
  sio=io.StringIO();wr=csv.DictWriter(sio,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
  arch.writestr(name+'.csv',sio.getvalue())
print('EXPORTED',ZIP,flush=True)
# XLSX: compact decision-support tables; full 3,486 test rows are in the ZIP.
interesting_warning_fits=[x for x in fits if x['Warnings'] and x['Threshold']==.8]
tables={'Readme':READ,'Threshold_Summary':summ,'Robustness_Summary':rob,
        'Significant_Comparisons':important,'Model_Warnings_0p80':interesting_warning_fits}
OUT=P/'ALLFEATURES_Threshold_Specific_LMM_Review.xlsx'
with pd.ExcelWriter(OUT,engine='openpyxl') as writer:
    for name, rows in tables.items():
        frame = (pd.DataFrame(rows,columns=['Item','Details']) if name=='Readme'
                 else pd.DataFrame(rows))
        frame.to_excel(writer,sheet_name=name,index=False)
        ws=writer.sheets[name]
        ws.freeze_panes='A2'
        ws.auto_filter.ref=ws.dimensions
        ws.row_dimensions[1].height=27
        from openpyxl.styles import Font, PatternFill, Alignment
        for cell in ws[1]:
            cell.fill=PatternFill('solid',fgColor='17324D')
            cell.font=Font(color='FFFFFF',bold=True)
            cell.alignment=Alignment(vertical='center')
        for idx, column_cells in enumerate(ws.columns,1):
            letter=column_cells[0].column_letter
            observed=max(len(str(c.value)) for c in list(column_cells)[:250] if c.value is not None)
            ws.column_dimensions[letter].width=min(max(14,observed+3),58)
        if name=='Readme':
            ws.column_dimensions['A'].width=34
            ws.column_dimensions['B'].width=90
        print('Created',name,'rows',len(frame),flush=True)
print('EXPORTED',OUT,flush=True)
print('COMPLETE — primary threshold 0.80 uses the Phase A fits; '
      '0.70 and 0.90 include additional threshold-specific medoids.',flush=True)
