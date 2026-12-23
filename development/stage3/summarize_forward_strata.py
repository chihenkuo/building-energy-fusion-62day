"""Arithmetic interpretation of an immutable completed forward scoring receipt."""
from pathlib import Path
import argparse,csv,hashlib,json,math

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def summarize(path,expected,out):
    path=Path(path);out=Path(out)
    assert sha(path)==expected
    r=json.loads(path.read_text(encoding='utf-8-sig'))
    assert r['status']=='PASS_SCIENTIFIC_SCORING' and r['complete'] and all(r['checks'].values())
    primary,reference=r['primary'],r['reference']
    data={(x['origin'],x['system'],x['stratum']):x for x in r['strata']}
    assert len(data)==len(r['strata'])
    rows=[];descriptive={}
    for origin in r['origins']:
        names=sorted(k[2] for k in data if k[:2]==(origin,reference))
        assert names==sorted(k[2] for k in data if k[:2]==(origin,primary))
        total_gain=data[origin,reference,'all']['squared_log_error_sum']-data[origin,primary,'all']['squared_log_error_sum']
        for name in names:
            b,c=data[origin,reference,name],data[origin,primary,name]
            assert (b['rows'],b['zero_rows'],b['positive_rows'])==(c['rows'],c['zero_rows'],c['positive_rows'])
            n=b['rows'];assert n==b['zero_rows']+b['positive_rows']
            for x in (b,c):
                if n:assert math.isclose(x['rmsle'],math.sqrt(x['squared_log_error_sum']/n),abs_tol=1e-12)
                else:assert x['rmsle'] is None and x['squared_log_error_sum']==0
            gain=b['squared_log_error_sum']-c['squared_log_error_sum']
            rows.append({'origin':origin,'stratum':name,'rows':n,'baseline_rmsle':b['rmsle'],'candidate_rmsle':c['rmsle'],
                'relative_improvement_pct':100*(1-c['rmsle']/b['rmsle']) if n and b['rmsle'] else None,
                'baseline_sse':b['squared_log_error_sum'],'candidate_sse':c['squared_log_error_sum'],
                'signed_sse_reduction':gain,'signed_fraction_of_total_reduction':gain/total_gain if total_gain else None})
        partitions=[['zero','positive'],['known_pair','cold_pair'],['horizon_1_7','horizon_8_30','horizon_31_62'],[f'meter_{m}' for m in range(4)], [x for x in names if x.startswith('month_')]]
        weather=['air_temperature','dew_temperature','air_temperature_mean24','air_temperature_mean72']
        for v in weather:partitions.append([f'weather/{v}/{state}' for state in ['missing','unassessable','below','above','within']])
        for partition in partitions:
            assert partition
            for system in (reference,primary):
                terms=[data[origin,system,name] for name in partition];total=data[origin,system,'all']
                assert sum(x['rows'] for x in terms)==total['rows']
                assert math.isclose(sum(x['squared_log_error_sum'] for x in terms),total['squared_log_error_sum'],rel_tol=1e-10,abs_tol=1e-6)
        descriptive[origin]={'candidate_zero_sse_fraction':data[origin,primary,'zero']['squared_log_error_sum']/data[origin,primary,'all']['squared_log_error_sum'],
            'baseline_zero_sse_fraction':data[origin,reference,'zero']['squared_log_error_sum']/data[origin,reference,'all']['squared_log_error_sum'],
            'cold_pair_row_fraction':data[origin,reference,'cold_pair']['rows']/data[origin,reference,'all']['rows'],
            'partition_sums_checked':len(partitions)}
    assert sha(path)==expected
    out.mkdir(exist_ok=False)
    with (out/'comparisons.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'status':'PASS_COMPLETED_FORWARD_STRATA_ARITHMETIC','source_receipt':str(path.resolve()),'source_sha256':expected,
        'script_sha256':sha(Path(__file__)),'stage':r['stage'],'primary':primary,'reference':reference,'descriptive':descriptive,
        'scientific_gate':r['scientific_gate'],'limitations':['Only existing predeclared strata were summarized. No new model selection or target reads.',
        'Signed SSE changes are additive within a partition, not across overlapping partitions; they are not causal attribution.',
        'A weather value above prior observed site-meter bounds is covariate extrapolation, not a controlled stress experiment.',
        'Cold building-meter pairs include legacy-cleaned/excluded histories and are not necessarily genuinely new buildings.',
        'Single-origin horizon bands also differ in calendar dates and load composition, so their differences do not identify a causal lead-time effect.',
        'Previously inspected development data remain development evidence, not sealed-test or literature-wide superiority.'],
        'model_fits':0,'raw_targets_read':False,'prediction_files_read':False}
    (out/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({'status':report['status'],'descriptive':descriptive,'selected_summary':[x for x in rows if x['stratum'] in ['all','zero','positive','known_pair','cold_pair','horizon_1_7','horizon_8_30','horizon_31_62'] or x['stratum'].endswith('/above')]},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipt',required=True);p.add_argument('--sha256',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    summarize(a.receipt,a.sha256,a.output)
