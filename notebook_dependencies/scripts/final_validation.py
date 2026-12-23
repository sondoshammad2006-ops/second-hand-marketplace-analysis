"""Independent final-data, notebook and artifact checks."""
import base64
import hashlib
import json
from pathlib import Path
import pandas as pd
from phase1_io import project_path

def verify_categories(root):
    root=Path(root)
    expected=json.loads((root/'config/approved_expectations.json').read_text(encoding='utf8'))
    policy=json.loads((root/'config/category_decisions.json').read_text(encoding='utf8'))
    before=pd.read_csv(root/'config/baseline_cleaned.csv',dtype='string',keep_default_na=False)
    after=pd.read_csv(project_path(root,'marketplace_cleaned.csv'),dtype='string',keep_default_na=False)
    pairs=list(map(tuple,after[['record_id','category']].to_numpy().tolist()))
    fingerprint=hashlib.sha256(json.dumps(pairs,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    other=[c for c in before if c!='category']
    checks={
        'all_observations_retained':len(after)==len(before)==expected['records'],
        'all_students_retained':after.source_student_id.nunique()==expected['students'],
        'same_order_and_unique_record_ids':after.record_id.equals(before.record_id) and after.record_id.is_unique,
        'every_record_matches_reviewed_projection':fingerprint==expected['assignment_sha256'],
        'all_final_frequencies_match':after.category.value_counts().to_dict()==expected['category_frequencies'],
        'category_count_matches':after.category.nunique()==expected['final_categories'],
        'overlapping_care_scope_consolidated':after.category.eq('Health and personal care').sum()==9 and not after.category.eq('Personal care').any(),
        'changed_count_matches':int(after.category.ne(before.category).sum())==expected['changed_records'],
        'all_unrelated_cleaned_cells_unchanged':after[other].equals(before[other]),
        'previous_categories_preserved':after.previous_cleaned_category.equals(before.category),
        'raw_bytes_unchanged':hashlib.sha256((project_path(root,'marketplace_raw.csv')).read_bytes()).hexdigest()==policy['raw_sha256'],
        'no_missing_numeric_imputation':all(int(after[c].eq('').sum())==n for c,n in [('age',385),('price',33),('condition',21)]),
    }
    ledger=pd.read_csv(root/'category_allocation.csv',dtype='string',keep_default_na=False)
    checks['allocation_audit_covers_every_record']=ledger.record_id.equals(after.record_id) and ledger.final_category.equals(after.category)
    if not all(checks.values()):raise AssertionError({k:v for k,v in checks.items() if not v})
    result=dict(status='PASS',records=len(after),students=int(after.source_student_id.nunique()),
                original_categories=int(before.category.nunique()),final_categories=int(after.category.nunique()),
                changed_records=int(after.category.ne(before.category).sum()),assignment_sha256=fingerprint,
                tests={k:'PASS' if v else 'FAIL' for k,v in checks.items()})
    (root/'validation').mkdir(exist_ok=True)
    (root/'validation/category_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result

def protect_inputs(root, output):
    root=Path(root);output=Path(output);output.mkdir(exist_ok=True)
    names=['../marketplace_raw.csv','../marketplace_cleaned.csv','integration_validation.json','phase1_verification.json',
           'student_reconciliation.csv','PHASE_1.md','phase1_verification.md','phase2_quality.json','phase2_changes.csv',
           'phase2_review.csv','PHASE_2.md','category_allocation.csv']
    names += [p.relative_to(root).as_posix() for folder in ['scripts','config'] for p in (root/folder).glob('*') if p.is_file()]
    manifest={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sorted(names)}
    (output/'protected_inputs.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')

def verify_notebook(root):
    root=Path(root)
    notebook=json.loads((project_path(root,'assignment2_analysis.ipynb')).read_text(encoding='utf8'))
    executed=[];figures=[];attachments=0
    for c in notebook['cells']:
        if c['cell_type']=='code':
            if c['execution_count'] is None:raise AssertionError('Unexecuted cell')
            executed.append(c['execution_count'])
            for out in c.get('outputs',[]):
                if out['output_type']=='error':raise AssertionError('Notebook error output')
                if 'image/png' in out.get('data',{}):
                    image=base64.b64decode(out['data']['image/png'])
                    if not image.startswith(b'\x89PNG'):raise AssertionError('Invalid embedded figure')
                    meta=out.get('metadata',{}).get('marketplace',{})
                    if meta.get('kind')=='figure':figures.append(meta['number'])
        for item in c.get('attachments',{}).values():
            for mime,payload in item.items():
                if mime=='image/png':
                    if not base64.b64decode(payload).startswith(b'\x89PNG'):raise AssertionError('Invalid attachment')
                    attachments+=1
    if executed!=list(range(1,len(executed)+1)):raise AssertionError('Execution counts are not sequential')
    phase3_figures=[];insight_figures={}
    for index,cell in enumerate(notebook['cells']):
        numbers=[out.get('metadata',{}).get('marketplace',{}).get('number')
                 for out in cell.get('outputs',[])
                 if out.get('metadata',{}).get('marketplace',{}).get('kind')=='figure']
        if index<57:phase3_figures.extend(numbers)
        elif numbers:insight_figures[index]=numbers
    if sorted(phase3_figures)!=list(range(1,21)):
        raise AssertionError('Expected all 20 original EDA figures in Phase 3')
    if insight_figures!={59:[3,5,6],61:[7],63:[4],65:[9,12],67:[18]}:
        raise AssertionError('Missing or incorrect direct Insight Discovery support figures')
    markdown=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='markdown']
    headings=[t.splitlines()[0] for t in markdown if t.startswith('### Insight ')]
    if len(headings)!=5 or [int(t.split(':',1)[0].split()[-1]) for t in headings]!=[1,2,3,4,5]:
        raise AssertionError('Expected exactly five correctly numbered final insights')
    if 'Older Reported Items Tend to Receive Lower Condition Ratings' not in headings[4]:
        raise AssertionError('Incorrect fifth insight')
    if attachments or any('attachment:' in t for t in markdown):
        raise AssertionError('Stale or redundant insight images')
    cover=markdown[0]
    for text in ['Sondos Hammad','1230521','Dana Obaid','1232048','Dr. Yazan abu Farha',
                 '<strong>Prepared by:</strong>','<strong>Instructor:</strong>']:
        if text not in cover:raise AssertionError('Missing cover information: '+text)
    if not any(marker in cover for marker in ('text-align:center','align="center"',"align='center'")):
        raise AssertionError("Cover information must be centered")
    phase5=next(t for t in markdown if t.startswith('## Phase 5:'))
    if phase5.count('**Reflection.**')!=1:raise AssertionError('Expected one reflection paragraph')
    result=dict(status='PASS',code_cells_executed=len(executed),embedded_eda_figures=len(phase3_figures),embedded_insight_figures=sum(map(len,insight_figures.values())),markdown_images=attachments,
                final_insights=len(headings),cover_information_verified=True,reflection_paragraphs=1,
                fresh_kernel=True,errors=0)
    (root/'validation/notebook_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result



def verify_insight_statistics(frame, tables):
    """Check approved numerical evidence independently of narrative formatting."""
    import numpy as np
    ils=frame.loc[(frame.currency=='ILS') & frame.price.notna()]
    ages=frame.age.dropna().astype(float)
    cp=frame.loc[frame.currency=='ILS',['condition','price']].dropna().astype(float)
    ap=frame[['age','condition']].dropna().astype(float)
    counts=frame.condition.value_counts()
    checks={
        'price_n_and_summary':len(ils)==1211 and np.isclose(ils.price.mean(),3917.0514781172583) and ils.price.median()==100 and ils.price.max()==800000,
        'age_n_and_summary':len(ages)==1416 and np.isclose(ages.mean(),8.323060946327685) and ages.median()==3 and ages.max()==216,
        'condition_price_association':len(cp)==1192 and np.isclose(cp.condition.rank().corr(cp.price.rank()),0.122004077550),
        'condition_representation':all(int(counts.get(k,0))==v for k,v in {1:41,2:144,3:451,4:754,5:390}.items()) and int(frame.condition.isna().sum())==21,
        'age_condition_association':len(ap)==1412 and np.isclose(ap.age.rank().corr(ap.condition.rank()),-0.428941499846),
    }
    expected_ages={1:(35,10),2:(123,7),3:(368,5),4:(594,2.4),5:(292,1)}
    checks['ordered_condition_age_medians']=all(
        len(values:=frame.loc[frame.condition.eq(k),'age'].dropna())==n and np.isclose(values.median(),median)
        for k,(n,median) in expected_ages.items())
    for category,n,median in [('Electronics',297,400),('Furniture',123,300),('Books',99,20)]:
        values=ils.loc[ils.category==category,'price']
        checks[category+'_ILS_price']=len(values)==n and values.median()==median
    for category,n,coefficient in [('Electronics',327,-0.450312601759),('Furniture',150,-0.512570187216)]:
        values=frame.loc[frame.category==category,['age','condition']].dropna().astype(float)
        checks[category+'_age_condition']=len(values)==n and np.isclose(values.age.rank().corr(values.condition.rank()),coefficient)
    if not all(checks.values()):raise AssertionError({k:v for k,v in checks.items() if not v})
    return dict(status='PASS',findings=5,checks={k:'PASS' for k in checks})
