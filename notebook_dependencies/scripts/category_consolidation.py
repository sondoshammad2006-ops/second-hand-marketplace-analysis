"""Apply the approved category-level policy and two documented record splits."""
import csv
import hashlib
import json
from pathlib import Path
import pandas as pd
from category_grouping import suggest_category
from phase1_io import project_path, write_text_if_changed

def apply_approved_categories(frame, directory, change):
    root=Path(directory)
    policy=json.loads((root/'config/category_decisions.json').read_text(encoding='utf8'))
    rules=json.loads((root/'config/category_rules.json').read_text(encoding='utf8'))
    baseline_path=root/'config/baseline_cleaned.csv'
    if hashlib.sha256(baseline_path.read_bytes()).hexdigest()!=policy['baseline_sha256']:
        raise ValueError('Approved category baseline fingerprint mismatch')
    if hashlib.sha256((project_path(root,'marketplace_raw.csv')).read_bytes()).hexdigest()!=policy['raw_sha256']:
        raise ValueError('Category policy belongs to different raw data')
    baseline=pd.read_csv(baseline_path,dtype='string',keep_default_na=False)
    if not frame[list(baseline.columns)].astype('string').fillna('').equals(baseline):
        raise ValueError('Pre-consolidation cleaning differs from approved baseline')
    decisions={d['original_category']:d for d in policy['decisions']}
    counts=frame.category.value_counts().to_dict()
    if counts!={k:d['original_count'] for k,d in decisions.items()}:
        raise ValueError('Source category populations differ from the reviewed input')
    evidence={}
    for source,d in decisions.items():
        if d['origin']=='Rule-Based Proposal':
            candidate=suggest_category(source,counts,rules)
            if candidate['disposition']!='PROPOSED' or candidate['destination']!=d['destination']:
                raise ValueError('Rule evidence differs from the approved decision: '+source)
            evidence[source]=candidate
    frame['previous_cleaned_category']=frame['category'].copy()
    events=[];allocation=[]
    for index,row in frame.iterrows():
        source=row['category'];decision=decisions[source];reason=decision['reason']
        if decision['action']=='Split':
            matches=[r for r in decision['record_decisions'] if r['record_id']==row['record_id']]
            if len(matches)!=1:raise ValueError('Mixed-category observation lacks one documented split decision')
            record=matches[0]
            for field in ['title','source_student_id','source_row']:
                if row[field]!=record[field]:raise ValueError('Historical split identity guard failed')
            target=record['destination'];reason=record['reason']
            rule='documented_record_split'
        else:
            target=decision['destination'];rule=decision.get('rule','documented_category_decision')
        if target not in policy['canonical_destinations']:raise ValueError('Unrecognized final destination')
        if target!=source:
            change(index,'category',target,'approved_category_consolidation',reason,
                   'approved_category_mapping',policy['version']+'; origin='+decision['origin']+'; rule='+rule)
            events.append(dict(record_id=row['record_id'],source_student_id=row['source_student_id'],
                               source_file=row['source_file'],source_row=row['source_row'],title=row['title'],before=source,after=target,
                               rule=rule,reason=reason,origin=decision['origin']))
        allocation.append(dict(record_id=row['record_id'],source_student_id=row['source_student_id'],
             source_row=row['source_row'],title=row['title'],original_category=row['original_category'],
             previous_cleaned_category=source,final_category=target,action=decision['action'],
             decision_source=decision['origin'],reason=reason))
    other=[c for c in baseline if c!='category']
    if not frame[other].astype('string').fillna('').equals(baseline[other]):
        raise AssertionError('Category policy altered unrelated data')
    write_text_if_changed(root/'category_allocation.csv',pd.DataFrame(allocation).to_csv(
        index=False,quoting=csv.QUOTE_ALL,lineterminator='\n'))
    changed=int(frame.category.ne(frame.previous_cleaned_category).sum())
    return dict(version=policy['version'],baseline_cleaned_sha256=policy['baseline_sha256'],
         previous_category_count=int(baseline.category.nunique()),final_category_count=int(frame.category.nunique()),
         changed_records=changed,changed_percent=100*changed/len(frame),unrelated_values_preserved=True,
         outlier_and_duplicate_screening_basis='previous_cleaned_category; original approved flags retained',
         changes=events,rule_source_categories=len(evidence),manual_source_categories=sum(
             d['origin']=='Historical Manual Review' for d in decisions.values()),
         canonical_destinations=policy['canonical_destinations'])

