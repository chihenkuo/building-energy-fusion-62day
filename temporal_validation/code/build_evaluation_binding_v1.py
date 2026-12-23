"""Bind the scoring interface after partial fits, before independent scoring.

Earlier recipes/primary commitment establish chronology. This is a later
interface binding, explicitly not a retrospective pre-fit registration.
Only hashes and metadata are inspected; no native target token is decoded.
"""
from pathlib import Path
from datetime import datetime
import csv,json
import shutil
import pyarrow.parquet as pq
import final_score_runner_v2 as scorer
from history_cleaning_v1 import contract
from evaluation_inventory_bridge_v1 import sha,read,write,validate_bindings
H=Path(__file__).resolve().parent;R=H.parent;J=R/'independent_january_preparation_v1'
COMMIT='a594f65b2c9f915fab13932e209c84abecc29cf8b4ff8904769c53e9cde58399'
RECIPES={
    'bdg_january_pipeline_release_v2.json':'a9293f9324f32ec7f521787600d5a7981b8f3f55a9e6526c87828c97d22382e9',
    'bdg_prequential_pipeline_release_v2.json':'2a3741d12c461812ed00f2ae916c393a3029a4179659ab69dbc0aaf97c647568',
    'cofactor_january_primary_assembly_release_v1.json':'04721dea5272c4c8f7d7fbf63bcf043e2d703b9c178f33db4c751e9c83ff3632',
    'cofactor_prequential_pipeline_release_v1.json':'8cc040c09411bac164b53197e6ec72e9e057482c8836aa050518a4e88b26d0b2'}


def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bindings():
    out=[]
    for ds,year in [('bdg2017',2017),('cofactor2021',2021)]:
        for month in [1,4,7,10]:
            origin=f'{year}-{month:02d}-01'
            if ds=='bdg2017':
                recipe='bdg_january_pipeline_release_v2.json' if month==1 else 'bdg_prequential_pipeline_release_v2.json'
                root=J/'bdg2017_01_pipeline_v2' if month==1 else J/'bdg2017_prequential_pipeline_v2'/origin
                completion=root/'primary_roster/completion.json'
                verification=root/'fixed_weight_verification_v1.json' if month==1 else J/'bdg2017_prequential_pipeline_v2/gpu_queue'/f'{origin}_fixed_weight_verification.json'
                status='COMPLETE_TWELVE_FIXED_JANUARY_BDG_FORECASTS_UNSCORED' if month==1 else 'COMPLETE_TWELVE_FIXED_PREQUENTIAL_BDG_FORECASTS_UNSCORED'
                key='release_sha256';value=RECIPES[recipe]
            else:
                recipe='cofactor_january_primary_assembly_release_v1.json' if month==1 else 'cofactor_prequential_pipeline_release_v1.json'
                root=J/'cofactor2021_01_primary_roster_v1' if month==1 else J/'cofactor2021_prequential_v1'/origin/'primary_roster'
                completion=root/'completion.json'
                verification=J/'cofactor_january_primary_roster_verification_v1.json' if month==1 else J/'cofactor2021_prequential_v1/gpu_queue'/f'{origin}_fixed_weight_verification.json'
                status='COMPLETE_TWELVE_JANUARY_PRIMARY_AND_CONTROL_FORECASTS_UNSCORED' if month==1 else 'COMPLETE12_FIXED_COFACTOR_PREQUENTIAL_FORECASTS_UNSCORED'
                key='primary_method_commitment_sha256' if month==1 else 'release_sha256';value=COMMIT if month==1 else RECIPES[recipe]
            out.append(dict(dataset=ds,origin=origin,completion_path=str(completion.resolve()),verification_path=str(verification.resolve()),
                completion_status=status,recipe_path=str((J/recipe).resolve()),recipe_sha256=RECIPES[recipe],receipt_binding_key=key,receipt_binding_value=value))
    return out


def freeze():
    checks=read(H/'evaluation_inventory_bridge_checks_v2.json')
    scorer.kernel.need(checks['status'].startswith('PASS_') and not checks['real_target_sources_opened'],'Unverified native bridge')
    for path,digest in checks['pins'].items():scorer.kernel.need(sha(path)==digest,'Bridge check artifacts changed')
    scorer.kernel.need(sha(H/'primary_method_commitment_v1.json')==COMMIT,'Changed primary commitment')
    c=read(H/'primary_method_commitment_v1.json')
    for name,digest in RECIPES.items():scorer.kernel.need(sha(J/name)==digest,'Changed fixed training recipe '+name)
    for name in ['bdg_january_pipeline_release_v2.json','bdg_prequential_pipeline_release_v2.json','cofactor_prequential_pipeline_release_v1.json']:
        q=read(J/name);scorer.kernel.need(q['models']==c['models'] and not q['score_authorized'],'Different methods or premature scoring')
    ledgers=read(J/'year_forecast_ledgers_v2/completion.json')
    snapshots=H/'evaluation_interface_snapshots_v1'
    scorer.kernel.need(not snapshots.exists(),'Never overwrite interface snapshots')
    snapshots.mkdir()
    provenance=[]
    def snapshot(path,name):
        destination=snapshots/name;destination.parent.mkdir(parents=True,exist_ok=True)
        scorer.kernel.need(not destination.exists(),'Duplicate snapshot path')
        before=sha(path);shutil.copyfile(path,destination)
        scorer.kernel.need(sha(destination)==before and sha(path)==before,'Changed snapshot bytes')
        provenance.append(dict(source_path=str(Path(path).resolve()),snapshot_path=str(destination.resolve()),sha256=before))
        return pin(destination)
    windows=[]
    for w in ledgers['windows']:
        path=Path(w['directory'])/'forecast_ledger.parquet'
        expected=3541440 if w['dataset']=='bdg2017' else 66960
        scorer.kernel.need(w['rows']==expected and pq.ParquetFile(path).metadata.num_rows==expected,'Changed forecast population')
        windows.append(dict(dataset=w['dataset'],origin=w['origin'],
            ledger=snapshot(path,Path('ledgers')/w['dataset']/w['origin']/'forecast_ledger.parquet'),expected_metadata_rows=expected))
    bdg=read(J/'bdg_january_pipeline_release_v2.json')['reserved2017_source_pin']
    cof_prep=read(J/'cofactor_preparation_release.json');archive=Path(cof_prep['archive'])
    cof_hash=cof_prep['source_pins'][str(archive)]
    csv_path=R/'external_candidates/cofactor_drammen/profile_v2/buildings.csv'
    with csv_path.open(encoding='utf-8-sig',newline='') as f:buildings=list(csv.DictReader(f))
    scorer.kernel.need(len(buildings)==45 and all(x['primary_unit']=='Wh' for x in buildings),'Different COFACTOR meter inventory/units')
    artifacts=[pin(H/'primary_method_commitment_v1.json')]+[snapshot(J/n,Path('recipes')/n) for n in RECIPES]+[
        pin(H/'evaluation_inventory_bridge_v1.py'),pin(H/'build_evaluation_binding_v1.py'),
        pin(H/'check_evaluation_inventory_bridge_v1.py'),pin(H/'evaluation_inventory_bridge_checks_v2.json'),
        snapshot(csv_path,'cofactor_buildings.csv'),snapshot(J/'year_forecast_ledgers_v2/completion.json','ledger_completion.json')]
    release=dict(schema='independent_prediction_barrier_v2',status='frozen',
        created_at=datetime.now().astimezone().isoformat(),binding_timing='Evaluation interface bound after partial model fits and permitted prequential historical-label reads, before independent accuracy scoring. Original immutable recipes and primary-method commitment establish the earlier chronology; not preregistration.',
        target_units=scorer.kernel.UNITS,primary_contrast='Fixed H4 versus all five controls, both datasets, January entry primary; four-origin mean secondary.',
        weather_policy='Observed contemporaneous weather conditional primary. Past-weather proxy separately sealed and descriptive sensitivity. No operational future-weather availability claim.',
        adaptation_policy='January uses only preceding years; later origins refit on permitted preceding history with fixed method and weights. No per-dataset method switch.',
        missing_target_policy='Blank/NaN readings excluded only after complete forecast grid; observed zero retained. Negative/infinite native targets fail, never silently dropped.',
        uncertainty_and_multiplicity_policy='Existing20contrasts across two separately Bonferroni-adjusted10contrast families;10000paired site/building cluster replicates. No joint primary-secondary family guarantee or proxy significance claims.',
        history_cleaning_policy=contract(),history_cleaning_implementation=pin(H/'history_cleaning_v1.py'),
        scoring_implementation={n:pin(H/n) for n in scorer.MODULES},statistical_analysis=c['statistical_analysis'],
        models=[dict(**m,artifacts=artifacts) for m in c['models']],windows=windows,
        primary_weather_scenario='observed_weather',required_weather_scenarios=list(('observed_weather','past_weather_proxy')),
        native_roster_bindings=bindings(),primary_commitment_sha256=COMMIT,metadata_recipe_snapshot_provenance=provenance,
        target_sources={
            'bdg2017':dict(path=bdg['path'],sha256=bdg['sha256'],target_unit=scorer.kernel.UNITS['bdg2017'],
                format='kaggle2017_csv',header='row_id,building_id,meter,timestamp,meter_reading'),
            'cofactor2021':dict(path=str(archive),sha256=cof_hash,target_unit=scorer.kernel.UNITS['cofactor2021'],format='cofactor_semicolon_zip',source_unit='Wh',
                buildings=[dict(building_id=int(x['building_id']),member=x['file']) for x in buildings])},
        targets_decoded_by_builder=False,accuracy_scored=False)
    validate_bindings(release)
    for name,spec in release['target_sources'].items():scorer.kernel.need(sha(spec['path'])==spec['sha256'],'Reserved source bytes changed '+name)
    write(H/'final_evaluation_release_v1.json',release)
    print('FROZEN_REAL_EVALUATION_INTERFACE',sha(H/'final_evaluation_release_v1.json'),flush=True)


if __name__=='__main__':freeze()
