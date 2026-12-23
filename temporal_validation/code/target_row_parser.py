"""Pure byte-row parsers, not authorization or a real-data file reader.

A future orchestrator must verify frozen model/source/prediction manifests before
passing real rows. Only selected timestamp windows reach numeric target decoding.
"""
import math
from datetime import datetime,timedelta
from calendar_policy import permits_timestamp

def native_value(token,scale=1.):
    token=token.strip()
    if token.lower() in {b'',b'nan'}:
        return float('nan'),False
    # Only this selected numeric field is decoded; other payload bytes need not
    # be UTF8 and may not be inspected by the numeric parser.
    value=float(token.decode('ascii'))
    if not math.isfinite(value) or value<0:
        raise ValueError('Invalid observed target; no silent exclusion')
    result=value*scale
    if not math.isfinite(result):raise ValueError('Unit conversion overflow')
    return result,True

def _permitted(dataset,origin,timestamp,role):
    if role not in {'history','forecast_truth'}:
        raise ValueError('Only explicitly bounded target roles are supported')
    return permits_timestamp(dataset,origin,timestamp,role)

def bdg2017(raw,*,origin,role):
    fields=raw.rstrip(b'\r\n').split(b',',4)
    if len(fields)!=5:raise ValueError('Expected exact five-field Kaggle layout')
    row_id,building_id,meter=map(int,fields[:3])
    timestamp=datetime.fromisoformat(fields[3].decode('ascii'))
    if timestamp.year!=2017 or not (0<=row_id<(1<<48)) or building_id<0 or meter not in range(4):
        raise ValueError('Invalid reserved source metadata')
    if not _permitted('bdg2017',origin,timestamp,role):return None
    value,observed=native_value(fields[4])
    return dict(row_id=row_id,building_id=building_id,meter=meter,timestamp=timestamp,
                target_native=value,target_observed=observed)

def cofactor(raw,*,origin,role,target_index,column_count,source_unit):
    if source_unit!='Wh' or not (1<=target_index<column_count):
        raise ValueError('Header-bound ElImp index and Wh source unit required')
    head,separator,_=raw.partition(b';')
    if not separator:raise ValueError('Missing timestamp delimiter')
    timestamp=datetime.fromisoformat(head.decode('ascii'))
    if timestamp.utcoffset()!=timedelta(hours=1):
        raise ValueError('Expected fixed UTC+1 source clock')
    timestamp=timestamp.replace(tzinfo=None)
    if not _permitted('cofactor2021',origin,timestamp,role):return None
    fields=raw.rstrip(b'\r\n').split(b';')
    if len(fields)!=column_count:raise ValueError('Selected row differs from bound header width')
    value,observed=native_value(fields[target_index],scale=.001)
    return dict(timestamp=timestamp,target_native=value,target_observed=observed,
                target_unit='kWh_per_hour_interval')
