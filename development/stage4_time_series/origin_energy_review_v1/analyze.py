"""Descriptive origin stability and energy application review of saved summaries only."""
from pathlib import Path
import csv,json,hashlib,math,statistics,datetime
H=Path(__file__).resolve().parent;TS=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
sources=[];pins={};seen={};daily={};duplicates=0
for folder,validation in [('lstm_fusion_v1','report_validation.json'),('hurdle_three_expert_v1','review_validation.json')]:
    root=TS/folder/'gate_scoring_v1';v=read(root/validation)
    for filename in ['per_origin.csv','daily_metrics.csv','comparison.csv']:
        path=root/filename;sources.append(path);pins[str(path)]=sha(path)
        expected=v['source_pins'].get(str(path))
        if expected:assert expected==sha(path)
    sources.append(root/validation)
    for r in rows(root/'per_origin.csv'):
        k=(r['dataset'],r['origin'],r['arm'])
        if k in seen:
            for c in ['rows','rmsle','macro_stream_rmsle']:assert math.isclose(float(r[c]),float(seen[k][c]),rel_tol=1e-12,abs_tol=1e-12)
            duplicates+=1
        else:seen[k]=r
    for r in rows(root/'daily_metrics.csv'):
        k=(r['origin'],r['arm'])
        if k in daily:
            for c in r:
                if c not in ['origin','arm']:assert math.isclose(float(r[c]),float(daily[k][c]),rel_tol=1e-12,abs_tol=1e-12)
        else:daily[k]=r
    for r in rows(root/'comparison.csv'):
        vals=[float(x['rmsle']) for k,x in seen.items() if k[0]==r['dataset'] and k[2]==r['arm']]
        assert math.isclose(statistics.mean(vals),float(r['rmsle']),abs_tol=1e-12)

arms=['equal3_chronos','equal4','half_hurdle_equal4','equal5_lstm','generic3','conditional3']
origins={'main':['2016-06-01','2016-07-01','2016-08-01'],'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}
wide=[];coverage=[]
for dataset,dates in origins.items():
    for date in dates:
        rr={a:seen[dataset,date,a] for a in arms}
        counts={int(x['rows']) for x in rr.values()};assert len(counts)==1
        wide.append({'dataset':dataset,'origin':date,'observed_rows':counts.pop(),**{a:float(rr[a]['rmsle']) for a in arms}})
for date in origins['external']:
    fields=['observed_stream_days','complete_stream_days','incomplete_observed_stream_days','streams']
    record={'origin':date}
    for f in fields:
        x={int(daily[date,a][f]) for a in arms};assert len(x)==1;record[f]=x.pop()
    assert record['complete_stream_days']+record['incomplete_observed_stream_days']==record['observed_stream_days']
    record['complete_fraction_of_observed_stream_days']=record['complete_stream_days']/record['observed_stream_days']
    coverage.append(record)
contrasts=[];per_origin=[];leave_one=[]
for dataset,dates in origins.items():
    for candidate,reference in [('half_hurdle_equal4','equal4'),('equal4','equal3_chronos'),('equal5_lstm','equal4'),('conditional3','generic3'),('half_hurdle_equal4','equal3_chronos')]:
        ref=[float(seen[dataset,o,reference]['rmsle']) for o in dates]
        cand=[float(seen[dataset,o,candidate]['rmsle']) for o in dates]
        gains=[100*(a-b)/a for a,b in zip(ref,cand)]
        dropped=[]
        for j,o in enumerate(dates):
            r=statistics.mean(v for i,v in enumerate(ref) if i!=j);c=statistics.mean(v for i,v in enumerate(cand) if i!=j)
            gain=100*(r-c)/r;dropped.append(gain)
            leave_one.append(dict(dataset=dataset,candidate=candidate,reference=reference,omitted_origin=o,relative_improvement_pct=gain))
            per_origin.append(dict(dataset=dataset,origin=o,candidate=candidate,reference=reference,reference_rmsle=ref[j],candidate_rmsle=cand[j],relative_improvement_pct=gains[j]))
        contrasts.append(dict(dataset=dataset,candidate=candidate,reference=reference,origins=len(dates),origins_improved=sum(x>0 for x in gains),mean_origin_rmsle_improvement_pct=100*(statistics.mean(ref)-statistics.mean(cand))/statistics.mean(ref),min_origin_improvement_pct=min(gains),max_origin_improvement_pct=max(gains),min_omission_improvement_pct=min(dropped),max_omission_improvement_pct=max(dropped)))
metrics=['daily_energy_mae_kwh','daily_energy_bias_pct','daily_peak_mae_kw','daily_peak_bias_pct']
application=[]
for a in arms:
    application.append({'arm':a,**{f:statistics.mean(float(daily[o,a][f]) for o in origins['external']) for f in metrics}})
lookup={r['arm']:r for r in application};appcontrasts=[]
for cand,ref in [('half_hurdle_equal4','equal4'),('equal4','equal3_chronos'),('conditional3','generic3')]:
    for f in ['daily_energy_mae_kwh','daily_peak_mae_kw']:
        gains=[100*(float(daily[o,ref][f])-float(daily[o,cand][f]))/float(daily[o,ref][f]) for o in origins['external']]
        appcontrasts.append(dict(candidate=cand,reference=ref,metric=f,reference_equal_origin_mean=lookup[ref][f],candidate_equal_origin_mean=lookup[cand][f],relative_improvement_pct=100*(lookup[ref][f]-lookup[cand][f])/lookup[ref][f],origins_improved=sum(g>0 for g in gains),origins=4))
def savecsv(name,data):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for name,data in [('origin_rmsle.csv',wide),('origin_contrasts.csv',per_origin),('origin_omission_sensitivity.csv',leave_one),('contrast_summary.csv',contrasts),('energy_application_summary.csv',application),('energy_application_contrasts.csv',appcontrasts),('complete_day_coverage.csv',coverage)]:savecsv(name,data)
sources += [TS/'fixed_history_blends_v1.py',TS.parent/'external_candidates/cu_bems/energy_application_diagnostics.py',Path(__file__)]
result=dict(status='COMPLETE_SAVED_SUMMARY_ORIGIN_AND_ENERGY_REVIEW',created=datetime.datetime.now().astimezone().isoformat(),source_pins={str(p):sha(p) for p in sources},previous_duplicate_score_cells_replayed=duplicates*3,origin_rows=wide,primary_contrasts=contrasts,energy_means=application,energy_contrasts=appcontrasts,coverage=coverage,new_fits=0,new_target_reads=False,independent_test=False,interpretation='Descriptive adaptive development. Omitting an origin is a sensitivity analysis without refitting, not cross-validation or a new independent test. Application means equally weight four origin-wise summaries; biases are means of origin-wise percentages, not pooled biases. Peaks are per-submeter, not coincident whole-building peaks. No new uncertainty interval is estimated.')
(H/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'contrasts':contrasts,'energy':application,'energy_contrasts':appcontrasts,'coverage':coverage},ensure_ascii=False,indent=2))
