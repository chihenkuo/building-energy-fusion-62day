"""Recheck reserved-year timestamp coverage, without decoding any payload field."""
import csv
import hashlib
import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from calendar_policy import schedule

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'external_candidates/cofactor_drammen'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp_only(line):
    head, separator, _ = line.partition(b';')
    if not separator:
        raise ValueError('Missing timestamp delimiter')
    time = datetime.fromisoformat(head.decode('ascii').strip())
    if time.utcoffset() != timedelta(hours=1):
        raise ValueError('Expected the existing fixed UTC+1 source clock')
    if time.minute or time.second or time.microsecond:
        raise ValueError('Nonhourly timestamp')
    return time.replace(tzinfo=None)


def main():
    # A deliberately non-UTF8 body must never be passed to a text/numeric parser.
    assert timestamp_only(b'2021-01-01T00:00:00+0100;\xff\xfe;SEALED') == datetime(2021,1,1)
    receipt_path = SOURCE/'download_receipt_v1.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    archive = SOURCE/receipt['filename']
    assert sha(archive) == receipt['sha256']
    old_path = SOURCE/'profile_v2/buildings.csv'
    with old_path.open(encoding='utf-8-sig',newline='') as f:
        old = {r['file']:r for r in csv.DictReader(f)}
    windows = [w for w in schedule() if w['dataset']=='cofactor2021']
    results = []
    buildings = []
    with zipfile.ZipFile(archive) as z:
        names = sorted(i.filename for i in z.infolist() if not i.is_dir())
        assert len(names)==45 and set(names)==set(old)
        for name in names:
            first = last = previous = None
            total = year2021 = 0
            count = {w['origin']:0 for w in windows}
            context = {w['origin']:0 for w in windows}
            with z.open(name) as f:
                key, _, value = f.readline().removeprefix(b'\xef\xbb\xbf').partition(b';')
                assert key==b'Header_line'
                # Some source headers carry UTF8 BOM and trailing empty cells.
                number, _, padding = value.partition(b';')
                assert not padding.strip(b';\r\n \t')
                header_lines = int(number.strip())
                for _ in range(header_lines-1):
                    f.readline()  # Header bytes are not needed for this grid check.
                for line in f:
                    if not line.strip():
                        continue
                    t = timestamp_only(line)
                    if previous is not None:
                        assert t-previous==timedelta(hours=1), ('Noncontiguous or duplicate timestamp',name)
                    else:
                        first=t
                    previous=last=t
                    total+=1
                    year2021+=int(t.year==2021)
                    for w in windows:
                        origin=w['origin']
                        count[origin]+=int(origin <= t < w['end_exclusive'])
                        context[origin]+=int(w['context_start'] <= t < origin)
            assert total==int(old[name]['all_timestamp_rows'])
            assert first is not None and (last-first).total_seconds()/3600+1==total
            assert year2021==8760
            bid=int(old[name]['building_id'])
            buildings.append(dict(building_id=bid,metadata_rows=total,
                                  first_source_clock=first,last_source_clock=last,
                                  year2021_rows=year2021))
            for w in windows:
                origin=w['origin']
                assert count[origin]==1488 and context[origin]==672
                results.append(dict(building_id=bid,origin=origin,
                                    end_exclusive=w['end_exclusive'],
                                    forecast_grid_rows=count[origin],context_grid_rows=context[origin]))
    assert len(results)==180
    report=dict(
        status='PASS_45_BUILDINGS_FOUR_RESERVED_YEAR_TIMESTAMP_WINDOWS_NO_TARGET_DECODE',
        checked_at=datetime.now().astimezone().isoformat(),
        buildings=45,year2021_metadata_rows=sum(b['year2021_rows'] for b in buildings),
        forecast_windows=180,forecast_grid_rows_per_origin=45*1488,
        forecast_grid_rows_all_origins=sum(r['forecast_grid_rows'] for r in results),
        context_grid_rows_per_origin=45*672,
        all_source_steps_exactly_one_hour=True,source_timezone='fixed UTC+1',
        invalid_utf8_payload_gate_test_passed=True,
        input_pins={str(p):sha(p) for p in [archive,receipt_path,old_path,Path(__file__),ROOT/'calendar_policy.py']},
        building_metadata=buildings,window_metadata=results,
        raw_payload_bytes_traversed=True,target_payload_decoded=False,
        numeric_target_availability_examined=False,weather_payload_decoded=False,
        models_fitted=False,accuracy_scored=False,final_protocol_frozen=False,
        limitations=['A complete timestamp grid can contain missing or invalid targets.',
                     'Context grid coverage does not prove 168 observed readings or sequence eligibility.',
                     'Published source cleaning and fixed UTC+1 clock remain unchanged.'],
    )
    with (ROOT/'cofactor_metadata_checks.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,default=str)
    with (ROOT/'COFACTOR保留年度格點核對.txt').open('x',encoding='utf-8') as f:
        f.write('COFACTOR 2021 保留年度格點核對\n\n'
                '重新掃描 45 個來源檔案的時間戳，未解析任何能耗或氣象數值。\n'
                '45 棟建築均涵蓋 2021 全年 8760 小時，共 394200 個 metadata 格點。\n'
                '1、4、7、10 月四個起點，各棟均具完整 1488 小時預測格點與前 672 小時歷史格點。\n'
                '每起點 66960 個預測格點，四起點共 267840 個；所有來源時間間隔均為一小時，無重複。\n'
                '維持固定 UTC+1，不改為含夏令時間的 Europe/Oslo。\n\n'
                '這些數字不是有效觀測數，也不證明每棟滿足序列模型的 168 筆歷史觀測資格。\n'
                '原始 ZIP 位元組被讀取與解壓，但只解碼第一個分隔符之前的時間戳。\n'
                '保留期目標可用性、模型資格、訓練與準確度尚未檢查；最終實驗尚未凍結。\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('building_metadata','window_metadata','input_pins')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
