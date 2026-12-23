from pathlib import Path
from datetime import datetime
import json, psutil
import independent_closeout_v1 as runner

H = Path(__file__).resolve().parent
M = H.parent/'energy_initial_draft_20261010'
J = runner.J
BASE = J/'bdg2017_prequential_pipeline_v2'
RECIPE = '2a3741d12c461812ed00f2ae916c393a3029a4179659ab69dbc0aaf97c647568'
GPU_RELEASE = 'b3c4e2a41283cae0ca7382bf48f8daca17af6d7ce8e5306451802a629d464744'
config, entries = runner.authenticate('30f744617118ddec3857c3414e3446b4553be08c871bd343bdde14cea222d505')
absent = runner.missing(entries)
runner.need(bool(absent), 'This audit expects an incomplete annual inventory')
required = runner.require_live_wait(config, absent)
live = []
for pid, created, command in [
    (62024, '2026-10-10T15:41:33.100513+08:00', 'bdg_prequential_pipeline_v2.py'),
    (36588, '2026-10-10T15:42:12.439777+08:00', 'bdg_prequential_gpu_queue_v2.py'),
    (65696, '2026-10-10T17:48:43.353789+08:00', 'independent_closeout_v1.py'),
    (6504, '2026-10-10T18:22:58.946118+08:00', 'watch_independent_figures_v1.py'),
]:
    p = psutil.Process(pid)
    cmd = p.cmdline()
    runner.need(p.is_running() and abs(p.create_time()-datetime.fromisoformat(created).timestamp()) < 0.001 and any(Path(c).name == command for c in cmd), 'Live process identity changed')
    children = []
    for child in p.children(recursive=True):
        try:
            child_cmd = child.cmdline()
            if child.name().lower() == 'python.exe':
                children.append(dict(pid=child.pid, created=child.create_time(), commandline=child_cmd, cpu_times=child.cpu_times()._asdict()))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    live.append(dict(pid=pid, created=p.create_time(), commandline=cmd, children=children))

april = BASE/'2017-04-01'
roster_path = april/'primary_roster/completion.json'
proof_path = BASE/'gpu_queue/2017-04-01_fixed_weight_verification.json'
roster, proof = runner.read(roster_path), runner.read(proof_path)
entry = next(e for e in entries if e['dataset'] == 'bdg2017' and e['origin'] == '2017-04-01')
runner.need(roster['status'] == entry['completion_status'] and roster['release_sha256'] == RECIPE and not roster['accuracy_scored'], 'Wrong April roster')
runner.need(proof['status'] == 'PASS12_BDG_FIXED_FORECASTS_ALL_ROWS_RAW_MAPPING_WEEKLY_FALLBACK_AND_WEIGHTS' and proof['recipe_sha256'] == RECIPE and not proof['accuracy_scored'] and not proof['energy_source_read'], 'Wrong April replay')
left = {(x['scenario'], x['model']): x for x in roster['forecasts']}
right = {(x['scenario'], x['model']): x for x in proof['forecasts']}
runner.need(len(left) == len(right) == 12 and set(left) == set(right), 'Incomplete April forecasts')
verified = []
for key, item in left.items():
    replay = right[key]
    runner.need(item['path'] == replay['path'] and item['sha256'] == replay['sha256'] and item['rows'] == replay['rows'] and replay['maximum_replay_difference'] == 0, 'April proof mismatch')
    runner.need(runner.sha(item['path']) == item['sha256'], 'April forecast changed after replay')
    verified.append(dict(scenario=key[0], model=key[1], rows=item['rows'], sha256=item['sha256']))
print('April: all 12 sealed forecast files still match full-row composition replay', flush=True)

july_path = BASE/'2017-07-01/inputs/completion.json'
july = runner.read(july_path)
runner.need(july['status'] == 'COMPLETE_FIXED_PREQUENTIAL_BDG_INPUTS_NO_CURRENT_FORECAST_TARGET_ACCESS' and july['release_sha256'] == RECIPE and not july['accuracy_scored'] and july['access']['current_forecast_targets_decoded'] == 0, 'Wrong July historical input receipt')
counts = {}
for origin in ['2017-04-01', '2017-07-01', '2017-10-01']:
    folder = BASE/origin
    counts[origin] = {kind: sum((folder/kind/f'meter{meter}/completion.json').is_file() for meter in range(4)) for kind in ['tree', 'hurdle']}
    counts[origin]['foundation'] = sum((folder/'foundation'/scenario/family/f'meter{meter}/completion.json').is_file() for scenario in runner.bridge.SCENARIOS for family in ['Chronos2', 'TimesFM3'] for meter in range(4))
    counts[origin]['final_forecasts'] = 12 if (folder/'primary_roster/completion.json').is_file() else 0

for output in [runner.INVENTORY, runner.SCORES, runner.ENERGY, H/'independent_closeout_completion_v1.json']:
    runner.need(not output.exists(), 'Unexpected closeout output; inspect actual terminal state')
science_path = M/'scientific_validation_main16_supp18_v1.json'
science = runner.read(science_path)
runner.need(science['status'].startswith('PASS_51_NATIVE_PAGE'), 'Manuscript QA incomplete')
for d in science['documents']:
    runner.need(runner.sha(d['path']) == d['sha256'], 'Manuscript changed after QA')
report = dict(status='PROGRESS_CONDENSED_MANUSCRIPT_FULL51PAGE_QA_APRIL12_FORECASTS_REPLAY_SEALED_JULY_PRODUCERS_LIVE',
    time=datetime.now().astimezone().isoformat(), live_producers=live,
    authenticated_required_waiting_producers=required,
    missing_completion_or_replay_files=[e[k] for e, k in absent],
    completed_meter_jobs_and_final_forecasts=counts,
    april_roster=dict(path=str(roster_path), sha256=runner.sha(roster_path)),
    april_composition_replay=dict(path=str(proof_path), sha256=runner.sha(proof_path), all12_forecast_hashes_rechecked=True, full_row_replay_rerun_by_this_audit=False),
    april_forecasts_verified=verified,
    july_inputs=dict(path=str(july_path), sha256=runner.sha(july_path), clean_rows=july['clean_rows'], eligible_streams=july['eligible_streams'], forecast_rows=july['forecast_rows'], historical_access=july['access'], input_artifact_hashes_reread_by_this_audit=False),
    science_validation_sha256=runner.sha(science_path),
    submission_readiness_sha256=runner.sha(M/'submission_materials_v1/Energy_submission_readiness_v3.txt'),
    current_body_words_pre_references=5289, main_manuscript_condensing_complete=True,
    independent_accuracy_complete=False, current_forecast_targets_decoded_by_this_audit=False,
    primary_method_changed=False, producer_scripts_edited=False, producers_restarted=False,
    new_model_search_added=False, author_approval_confirmed=False,
    universal_literature_superiority_proven=False, preferred_pdf_export_complete=False, submission_ready=False)
runner.write(H/'after_condensed_manuscript_live_audit_v1.json', report)
print(json.dumps({k: report[k] for k in ['status', 'completed_meter_jobs_and_final_forecasts', 'independent_accuracy_complete']}, ensure_ascii=False), flush=True)
