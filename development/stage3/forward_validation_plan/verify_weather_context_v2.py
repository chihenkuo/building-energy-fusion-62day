"""Weather-only parity check; deliberately has no energy-cache or model access."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='2'
import argparse
import hashlib
import json
import pandas as pd
from weather_context_v2 import make_weather_context, check_synthetic

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent.parent
PROJECT=RESEARCH.parent
OFFSETS=[-5,0,-7,-5,-8,0,-5,-5,-5,-6,-7,-5,0,-6,-5,-5]
EXPECTED_WEATHER='81022191f16dacc21494c15dac7975611cb39922fc7332e419a857cbb00cc125'
EXPECTED_CONTEXT='0ea77a3999d4d5fd17673f8d4738998b263ddf0e24b0116d6165c7745b90f105'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--observed-weather-parity',action='store_true')
    p.add_argument('--tag',required=True)
    args=p.parse_args()
    assert Path(args.tag).name==args.tag and args.tag not in ('.','..')
    dest=HERE/args.tag
    assert not dest.exists(),'Preserve old checks'
    result=check_synthetic()
    pins={str(path):sha(path) for path in (Path(__file__),HERE/'weather_context_v2.py')}
    if args.observed_weather_parity:
        source=PROJECT/'weather_train.csv'
        context=HERE.parent/'full_data_v1/standard_clock_context.parquet'
        assert sha(source)==EXPECTED_WEATHER and sha(context)==EXPECTED_CONTEXT
        pins.update({str(source):EXPECTED_WEATHER,str(context):EXPECTED_CONTEXT})
        weather=pd.read_csv(source,parse_dates=['timestamp'],usecols=['timestamp','site_id','air_temperature','dew_temperature'])
        assert weather.site_id.isin(range(16)).all()
        weather.timestamp=weather.timestamp+pd.to_timedelta(weather.site_id.map(dict(enumerate(OFFSETS))),unit='h')
        august=make_weather_context(weather,grid_start='2016-01-01',grid_end_exclusive='2016-09-01')
        saved=pd.read_parquet(context)
        pd.testing.assert_frame_equal(august,saved,check_exact=True)
        year=make_weather_context(weather,grid_start='2016-01-01',grid_end_exclusive='2017-01-01')
        pd.testing.assert_frame_equal(year.loc[year.timestamp<'2016-09-01'].reset_index(drop=True),saved,check_exact=True)
        assert len(august)==93696 and len(year)==140544
        assert year.timestamp.max()==pd.Timestamp('2016-12-31 23:00')
        assert not year.duplicated(['site_id','timestamp']).any()
        result.update(status='PASS_OBSERVED_WEATHER_PARITY_ONLY',
                      january_august_rows=len(august),full_year_grid_rows=len(year),
                      original_saved_clock_context_exact=True,full_year_prefix_exact=True,
                      full_year_last_hour=str(year.timestamp.max()),
                      scope='Reads observed weather and saved weather context only; no energy labels, predictions, model fits or forward-evaluation authorization.')
    for path,expected in pins.items(): assert sha(path)==expected,path
    result['source_sha256']=pins
    dest.mkdir()
    (dest/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
