"""Prepare and verify seven origin-specific local heads using prior data only."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import sys,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from components import local_components,ARMS

ROOT=Path(__file__).resolve().parent


def main():
    dest=ROOT/'prepared_v1';dest.mkdir(exist_ok=False);records=[];pins={}
    for f in [Path(__file__),ROOT/'components.py',ROOT/'check_components.py',HERE/'panel.py']:
        pins[str(f.resolve())]=sha(f)
    for dataset,parent,panelroot in [('main',HERE/'history_baselines_v1',HERE/'prepared_main'),
                                    ('external',HERE/'external_history_baselines_v1',HERE/'external_v1/prepared')]:
        release=read(parent/'release_v1.json');done=read(parent/'prediction_completion.json')
        pins[str(parent/'release_v1.json')]=sha(parent/'release_v1.json')
        pins[str(parent/'prediction_completion.json')]=sha(parent/'prediction_completion.json')
        for origin in release['origins']:
            panel=panelroot/origin;manifest=read(panel/'manifest.json');verify(manifest['artifact_pins'])
            pins[str(panel/'manifest.json')]=sha(panel/'manifest.json');pins.update(manifest['artifact_pins'])
            cat=pd.read_parquet(panel/'catalog.parquet');indices=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
            values=np.load(panel/'past_log.npy',mmap_mode='r')[indices,-672:]
            mask=np.load(panel/'past_mask.npy',mmap_mode='r')[indices,-672:]
            stats=local_components(values,mask)
            path=dest/f'{dataset}_{origin}.npz';np.savez_compressed(path,series_index=indices,**stats)
            with np.load(path,allow_pickle=False) as archive:
                for key in stats:np.testing.assert_allclose(stats[key],archive[key],equal_nan=True,rtol=0,atol=0)
            mapping=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
            index=pd.Index(indices).get_indexer(mapping.series_index);eligible=index>=0;phase=mapping.horizon_hour.to_numpy()%168
            item=next(x for x in done['predictions'] if x['origin']==origin and x['arm']=='weekly_mean28d')
            need(sha(item['path'])==done['prediction_pins'][item['path']],'Changedweeklybaseline');pins[item['path']]=sha(item['path'])
            previous=pd.read_parquet(item['path']);key='original_row_id' if dataset=='main' else 'row_id'
            np.testing.assert_array_equal(previous[key],mapping.original_row_id)
            np.testing.assert_array_equal(previous.sequence_eligible,eligible)
            reconstructed=stats['mean_log'][index[eligible],phase[eligible]]
            np.testing.assert_allclose(previous.loc[eligible,'prediction_log'],reconstructed,rtol=1e-12,atol=1e-12)
            n=stats['observed_count'][index[eligible],phase[eligible]];k=stats['positive_count'][index[eligible],phase[eligible]]
            records.append({'dataset':dataset,'origin':origin,'path':str(path),'sha256':sha(path),
                'eligible_streams':len(indices),'eligible_forecast_rows':int(eligible.sum()),'fallback_forecast_rows':int((~eligible).sum()),
                'no_same_phase_observation_rows':int((n==0).sum()),
                'observed_phase_without_positive_rows':int(((n>0)&(k==0)).sum()),
                'local_hurdle_reproduces_previous_weekly_mean_on_every_eligible_row':True,
                'positive_level_NaN_meaning':'Unidentified because no observedpositive in chosenpriorpool;globalmu retained during combination.',
                'prior_start_inclusive':str(pd.Timestamp(origin)-pd.Timedelta(hours=672)),
                'prior_end_exclusive':origin,'outer_target_values_read':False})
            print('PREPARED',dataset,origin,len(indices),flush=True)
    protocol={'status':'IMPLEMENTED_SIX_ARM_HURDLE_HISTORY_ABLATION_NOT_YET_PREDICTED',
        'created_at':datetime.datetime.now().astimezone().isoformat(),'arms':list(ARMS),
        'global_heads':'ExistingordinaryLGB127hurdle. Mainone seed;external3seed components combinedperseed then averaged. No globalrefits in thisextension.',
        'local_heads':'Same672hour cleanhistory as neuralcomparators. Positive probability and positiveconditionalmean of log1penergy perweekday/hour,4possibleobservations. Missingweekday/hour usesoverallhistory forfixedcontrols.',
        'point_half':'Average completeglobal andlocal forecasts. Itspositiveconditionalmean is probabilityweighted,not unweighted.',
        'occurrence_half':'Mix occurrenceprobabilities onehalf,retain globalpositivehead.',
        'positive_half':'Retain globalprobability,mix positiveheads onehalf;undefinedlocalpositivelevel retainsgloballevel.',
        'both_half':'Bothheadsmixed onehalf then multiplied;differentfrom point_half by -0.25*(pg-pl)*(mug-mul).',
        'both_support':'Localprobabilityweight=n_observed/(n_observed+4);localpositiveweight=n_positive/(n_positive+4). Emptyphase getszerolocalweight.',
        'both_support_horizon':'Multiply bothsupportweights by2^(-lead_hours/672),a fixed28dayhalflife. Thisdecayisahypothesis,notempiricallyestablished.',
        'fixed_constants':'4pseudoobservations;672hourdecay;none tunedon outeroutcomes.',
        'primary_comparisons':['ordinaryglobalhurdle','hurdlepoint_half','existingdirectLGB127+weeklymean50:50'],
        'scoring_gate':'No candidateouterscore until all6arms across3main and4externalorigins have completed and componentidentitiespassed.',
        'probability_metrics':'Brier andbinarylogloss forpositive-readingindicator;probabilitydiagnosticsdonotprove calibration.',
        'application_metrics':'CU-BEMSnativehourlyerrors,completedailysums andsubmeterpeaks;retain allmetrictradeoffs.',
        'interpretation':['Recordedzero isnotverified equipmentshutdown.','Thisis a deterministicshrinkageheuristic,not a Bayesianposterior or full predictive distribution.',
            'Globalheadsalreadyuse someoflocalhistoricalobservations;noindependent-evidence Bayesianclaim.',
            'Global/localensembles andzero-inflatedenergy headsare established. Noveltyunproven.',
            'Developmentoutcomesalreadyinspected;newfreeze doesnotmake anuntouchedconfirmationcohort.'],
        'prior_art':[{'url':'https://arxiv.org/abs/2012.15059','verified':'Authorabstract:heterogeneous global/local ensembles andclusteredglobalmodels.'},
            {'url':'https://github.com/stephenjlee/mlp-zig-heat-elec-demand','verified':'AuthorREADME:Zero-InflatedGamma buildingenergymodels;correspondingEnergyandAI2026paper.'}],
        'final_test_read':False,'novelty_claim':False,'new_model_fits':0,'prepared_local_components':records,'source_pins':pins}
    write(ROOT/'protocol_and_local_preparation_v1.json',protocol)
    print('PASS_SEVEN_ORIGIN_LOCAL_HEAD_IDENTITY',sum(x['eligible_forecast_rows'] for x in records),flush=True)


if __name__=='__main__':main()
