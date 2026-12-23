"""Fixed 2x2 hurdle/LSTM combination; consumes saved forecasts only."""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
sys.path.insert(0,str(TS))
from panel import *
CONTROLS=['equal4','equal5_lstm','half_hurdle_equal4']
ARMS=CONTROLS+['half_hurdle_equal5_lstm']
ORIGINS={'main':['2016-06-01','2016-07-01','2016-08-01'],'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}
OLD=TS/'lstm_fusion_v1';HURDLE=TS/'hurdle_three_expert_v1'

def roster():
    old=read(OLD/'prediction_completion.json');h=read(HURDLE/'prediction_completion.json')
    need(old['release_sha256']=='0341c146266c934dc31378495166c69bb2165c39f31372b00f64d2f7aaac65ca','Wrong LSTM source')
    need(h['release_sha256']=='52768d2d91c9401231a5276370930165c18710f98c7c588727b92d7f93be5b32','Wrong hurdle source')
    items=[x for x in old['predictions'] if x['arm'] in CONTROLS]+[x for x in h['predictions'] if x['arm']=='hurdle']
    pins={x['path']:(old if x['arm'] in CONTROLS else h)['pins'][x['path']] for x in items}
    need(len(items)==28 and len(pins)==28,'Incomplete inputs');verify(pins)
    return items,pins

def assemble(items,ds,origin):
    key='original_row_id' if ds=='main' else 'row_id';frames={}
    for arm in CONTROLS+['hurdle']:
        item=next(x for x in items if (x['dataset'],x['origin'],x['arm'])==(ds,origin,arm))
        f=pd.read_parquet(item['path']);need(f[key].is_unique,'Duplicate row IDs')
        if frames:np.testing.assert_array_equal(f[key],frames['equal4'][key])
        need(np.isfinite(f.prediction_log).all() and f.prediction_log.ge(0).all(),'Invalid forecasts');frames[arm]=f
    # Exact same hurdle component as the existing strong comparator.
    np.testing.assert_allclose((frames['hurdle'].prediction_log+frames['equal4'].prediction_log)/2,frames['half_hurdle_equal4'].prediction_log,rtol=1e-12,atol=1e-12)
    result=frames['equal5_lstm'].copy()
    result['prediction_log']=(frames['hurdle'].prediction_log+result.prediction_log)/2
    # Algebraic check: adding LSTM changes the hurdle blend by half its base change.
    np.testing.assert_allclose(result.prediction_log-frames['half_hurdle_equal4'].prediction_log,
        .5*(frames['equal5_lstm'].prediction_log-frames['equal4'].prediction_log),rtol=1e-10,atol=1e-12)
    return result

def freeze():
    items,pins=roster()
    # Forecast-only actual checks, no labels, all seven origins.
    checks=[]
    for ds,origins in ORIGINS.items():
        for origin in origins:
            f=assemble(items,ds,origin);checks.append(dict(dataset=ds,origin=origin,rows=len(f)))
    write(ROOT/'checks.json',dict(status='PASS7_ALIGNED_FORECAST_ASSEMBLIES_AND_HURDLE_REPLAY',checks=checks,targets_decoded=False))
    old=pd.read_csv(OLD/'gate_scoring_v1/per_origin.csv');old.loc[old.arm.isin(CONTROLS)].to_csv(ROOT/'control_replay.csv',index=False)
    for path in [OLD/'release.json',OLD/'prediction_completion.json',OLD/'gate_scoring_v1/per_origin.csv',HURDLE/'release.json',HURDLE/'prediction_completion.json']:
        pins[str(path)]=sha(path)
    # Pin the unchanged scoring dependencies without inheriting unrelated training data.
    for p,h in read(OLD/'release.json')['pins'].items():
        if p.endswith('.py'):pins[p]=h
    for path in list(ROOT.glob('*.py'))+[ROOT/'checks.json',ROOT/'control_replay.csv',ROOT/'scorer_derivation.json']:pins[str(path)]=sha(path)
    verify(pins)
    write(ROOT/'release.json',dict(status='FROZEN_FIXED_HURDLE_LSTM_INTERACTION',pins=pins,origins=ORIGINS,arms=ARMS,inputs=items,
        new_fits=0,new_forecasts=7,control_forecasts=21,
        formula='half_hurdle_equal5_lstm = 0.5*hurdle + 0.5*equal5_lstm, in log1p space; no weight search.',
        fallback='Within each hurdle stratum the LSTM/no-LSTM arms share fallback. With hurdle: half hurdle plus half direct LGB; without hurdle: direct LGB.',
        limitations=['Adaptive development follow-up after inspecting previous experiments, not an untouched confirmation.',
          'Ordinary fixed averaging is not a novel architecture.',
          '2x2 algorithm comparison has different fallback between hurdle strata, matched within each stratum.',
          'All seven new forecasts are saved before fresh scoring; sealed test is not used.',
          'Interaction on squared log errors is descriptive, not causal; LSTM influence is halved in hurdle arms by construction.',
          'Historical foundation pretraining overlap cannot be excluded from local evidence.']))
    print('FROZEN',sha(ROOT/'release.json'),flush=True)

def generate(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    dest=ROOT/'predictions';dest.mkdir(exist_ok=False)
    items=[x for x in r['inputs'] if x['arm'] in CONTROLS];pins={x['path']:r['pins'][x['path']] for x in items}
    for ds,origins in ORIGINS.items():
        for origin in origins:
            f=assemble(r['inputs'],ds,origin);path=dest/f'{ds}_{origin}_half_hurdle_equal5_lstm.parquet';f.to_parquet(path,index=False)
            pins[str(path)]=sha(path);items.append(dict(dataset=ds,origin=origin,arm=ARMS[-1],path=str(path),rows=len(f)))
            print('GENERATED',ds,origin,len(f),flush=True)
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE28_FIXED_INTERACTION_FORECASTS',release_sha256=digest,predictions=items,pins=pins,historical_expert_pins={},new_fits=0,outer_targets_read=False,final_test_read=False))

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:generate(sys.argv[2])
