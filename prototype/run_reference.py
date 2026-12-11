"""Run the fixed, CPU-only learning prototype on the supplied immutable split.

The test set is scored only after all three VAE fits and both linear fits finish.
Hyperparameters are fixed in CONFIG; this script does not select a winning seed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import time
import numpy as np
import scipy
from reference_models import MaskedLowRank, ObservedPPCA, MLPVAE

CONFIG={
    'latent_dimension':4,'hidden_dimension':32,'seeds':[17,29,43],
    'max_epochs':120,'patience':15,'batch_size':32,'learning_rate':1e-3,
    'gradient_clip_norm':10.0,'early_stop_min_delta_standardized_rmse':1e-5,
    'beta':1.0,'adam_beta1':0.9,'adam_beta2':0.999,'adam_epsilon':1e-8,
    'encoder':'concatenate(values with missing standardized entries set to 0, binary mask); Dense(320,32), tanh, mean4 and bounded logvar4',
    'decoder':'Dense(4,32), tanh, Dense(32,160) mean; one learned bounded global observation log variance',
    'architecture_status':'MLP reference prototype; not the planned Conv1D(8,16) model',
    'observation_noise':'Isotropic Gaussian for both PPCA and VAE. The VAE scalar variance is a deliberate simplification of the previously planned per-position variance.',
    'latent_logvar_bounds':[-8.0,6.0],'observation_logvar_bounds':[-10.0,5.0],
    'training_objective':'mean over windows of [sum Gaussian NLL over observed coordinates + sum latent KL]; beta=1',
    'training_weighting':'Uniform shuffled windows; no participant balancing. Observed-coordinate counts weight each window likelihood.',
    'early_stopping':'Validation participant-macro masked RMSE, deterministic decoder at posterior latent mean, best checkpoint restored',
    'primary_score':'For each participant, pool squared error across observed positions and windows, take RMSE, then average participants equally.',
    'reconstruction_convention':'Evaluate observed inputs against reconstructed values at exactly the same observed positions; not forecasting or missing-value accuracy.',
    'missingness_assumption':'Mask is supplied to the VAE and omitted coordinates are integrated out by PPCA; missingness is assumed ignorable, not jointly modeled.',
    'scaling':'One mean and one standard deviation, fitted over all observed TRAIN entries only, shared across participants/splits.',
    'evaluation_scope':'Preassigned film segments; participant sets can differ after quality filtering. No unseen-story or population-generalization claim.',
    'pca_max_iterations':100,'pca_tolerance':1e-7,'pca_solve_ridge':1e-8,
    'ppca_max_iterations':150,'ppca_tolerance':1e-7,'ppca_minimum_observation_variance':1e-8,
    'vae_eval_monte_carlo_samples':8,
    'sampling_hz':10.0,
    'no_test_tuning':True
}


def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def reconstruction_metrics(x,pred,mask,participant,scale,model_name,seed,split):
    error=np.where(mask,pred-x,0.0);total=int(mask.sum());rows=[]
    for person in np.unique(participant):
        ix=participant==person;obs=int(mask[ix].sum())
        rmse=float(np.sqrt(np.sum(error[ix]**2)/obs));mae=float(np.sum(np.abs(error[ix]))/obs)
        rows.append({'model':model_name,'seed':seed,'split':split,'participant':int(person),
                     'windows':int(ix.sum()),'observed_positions':obs,
                     'rmse_standardized':rmse,'rmse_raw_pupil_units':rmse*scale,
                     'mae_standardized':mae,'mae_raw_pupil_units':mae*scale})
    window_rmse=np.sqrt(np.sum(error**2,axis=1)/mask.sum(axis=1))
    metrics={'windows':len(x),'participants':len(rows),'observed_positions':total,
             'participant_ids':[r['participant'] for r in rows],
             'observed_fraction':float(mask.mean()),
             'participant_macro_rmse_standardized':float(np.mean([r['rmse_standardized'] for r in rows])),
             'participant_macro_rmse_raw_pupil_units':float(np.mean([r['rmse_raw_pupil_units'] for r in rows])),
             'participant_macro_mae_raw_pupil_units':float(np.mean([r['mae_raw_pupil_units'] for r in rows])),
             'pooled_rmse_raw_pupil_units':float(np.sqrt(np.sum(error**2)/total)*scale),
             'window_mean_rmse_raw_pupil_units':float(window_rmse.mean()*scale)}
    return metrics,rows


def window_summaries(x,mask,sampling_hz=10.0):
    result={k:[] for k in ['mean','standard_deviation','lag1_correlation','linear_slope_per_second']}
    times=np.arange(x.shape[1])/sampling_hz
    for row,m in zip(x,mask):
        observed=row[m]
        result['mean'].append(float(observed.mean()))
        result['standard_deviation'].append(float(observed.std()))
        valid=m[:-1]&m[1:]
        a=row[:-1][valid];b=row[1:][valid]
        corr=float(np.corrcoef(a,b)[0,1]) if len(a)>2 and a.std()>1e-12 and b.std()>1e-12 else np.nan
        result['lag1_correlation'].append(corr)
        tt=times[m];tt=tt-tt.mean()
        result['linear_slope_per_second'].append(float(tt@(observed-observed.mean())/(tt@tt)))
    return {k:np.asarray(v) for k,v in result.items()}


def compare_summaries(observed,reconstructed):
    result={}
    for key in observed:
        a=observed[key];b=reconstructed[key];valid=np.isfinite(a)&np.isfinite(b)
        correlation=float(np.corrcoef(a[valid],b[valid])[0,1]) if valid.sum()>2 and a[valid].std()>1e-12 and b[valid].std()>1e-12 else None
        result[key]={'valid_paired_windows':int(valid.sum()),'observed_mean':float(a[valid].mean()) if valid.any() else None,
                     'reconstructed_mean':float(b[valid].mean()) if valid.any() else None,
                     'mean_absolute_discrepancy':float(np.abs(a[valid]-b[valid]).mean()) if valid.any() else None,
                     'across_window_correlation':correlation}
    return result


def distributions(summaries):
    result={}
    for key,values in summaries.items():
        values=values[np.isfinite(values)]
        result[key]={'valid_windows':len(values),'mean':float(values.mean()) if len(values) else None,
                     'standard_deviation':float(values.std()) if len(values) else None,
                     'quantiles_05_50_95':np.quantile(values,[0.05,0.5,0.95]).tolist() if len(values) else None}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    path=Path(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    with np.load(path,allow_pickle=False) as data:
        x=np.asarray(data['X'],dtype=np.float64);mask=np.asarray(data['mask'],dtype=bool)
        participant=np.asarray(data['participant'],dtype=int);segment=np.asarray(data['segment'],dtype=int)
        start_s=np.asarray(data['start_s'],dtype=float);split=np.asarray(data['split']).astype(str)
    if x.ndim!=2 or x.shape[1]!=160 or mask.shape!=x.shape:
        raise ValueError('Expected X and mask shape N×160.')
    if not np.array_equal(mask,np.isfinite(x)):
        raise ValueError('Observation mask must exactly match finite raw X entries.')
    if np.any(mask.sum(axis=1)==0):
        raise ValueError('An entirely missing window has no reconstruction estimand.')
    if set(np.unique(split))!={'train','validation','test'}:
        raise ValueError('Exactly train, validation, and test splits are required.')
    for run in np.unique(segment):
        if len(np.unique(split[segment==run]))!=1:
            raise ValueError('A film segment appears in more than one split.')
    identifiers=list(zip(participant.tolist(),segment.tolist(),start_s.tolist()))
    if len(identifiers)!=len(set(identifiers)):
        raise ValueError('Duplicate participant/segment/start window identifiers.')
    ix={name:np.flatnonzero(split==name) for name in ['train','validation','test']}
    train_values=x[ix['train']][mask[ix['train']]]
    global_mean=float(train_values.mean());global_sd=float(train_values.std())
    if global_sd<=0 or not np.isfinite(global_sd):
        raise ValueError('Training standard deviation must be positive and finite.')
    standardized=np.where(mask,(x-global_mean)/global_sd,0.0)
    configuration=dict(CONFIG)
    preprocessing_path=path.parent/'preprocessing_config.json'
    if preprocessing_path.exists():
        preprocessing=json.loads(preprocessing_path.read_text())
        effective_hz=float(preprocessing['sampling_frequency_hz'])/float(preprocessing['bin_width_samples'])
        if not np.isclose(effective_hz,CONFIG['sampling_hz']) or preprocessing['window_positions']!=x.shape[1]:
            raise ValueError('Sampling rate/window size disagrees with preprocessing metadata.')
        configuration['sampling_frequency_source']='preprocessing_config.json: native sampling frequency divided by bin width'
        configuration['window_duration_seconds']=float(preprocessing['window_length_seconds'])
    configuration['reference_code_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['reference_models.py','run_reference.py','verify_reference.py']}
    configuration['data_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    configuration['global_training_mean_raw_pupil_units']=global_mean
    configuration['global_training_standard_deviation_raw_pupil_units']=global_sd
    configuration['split_counts']={name:{'windows':len(rows),'participants':len(np.unique(participant[rows])),
                                        'participant_ids':np.unique(participant[rows]).tolist(),
                                        'segments':np.unique(segment[rows]).tolist(),
                                        'observed_positions':int(mask[rows].sum())} for name,rows in ix.items()}
    training_people=set(participant[ix['train']].tolist())
    configuration['evaluated_people_without_retained_training_windows']={name:sorted(set(participant[ix[name]].tolist())-training_people) for name in ['validation','test']}
    configuration['environment']={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'dtype':'float64','device':'CPU',
                                  'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS'),'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS')}
    write_json(out/'config.json',configuration)
    np.savez_compressed(out/'immutable_split_and_scaling.npz',train_indices=ix['train'],validation_indices=ix['validation'],test_indices=ix['test'],
                        participant=participant,segment=segment,start_s=start_s,global_mean=global_mean,global_sd=global_sd)
    train=ix['train'];val=ix['validation'];test=ix['test']
    print(f'Data: {len(train)} train / {len(val)} validation / {len(test)} test windows. Training-only scale fitted.',flush=True)
    models=[]
    before=time.perf_counter()
    pca=MaskedLowRank(latent=4,max_iter=CONFIG['pca_max_iterations'],tol=CONFIG['pca_tolerance'],ridge=CONFIG['pca_solve_ridge']).fit(standardized[train],mask[train])
    models.append(('masked_rank4','deterministic',pca))
    write_json(out/'history_masked_rank4.json',pca.history)
    np.savez_compressed(out/'model_masked_rank4.npz',mean=pca.mean,loading=pca.loading)
    print(f'Masked rank4 fitted in {time.perf_counter()-before:.2f}s ({len(pca.history)} iterations).',flush=True)
    before=time.perf_counter()
    ppca=ObservedPPCA(latent=4,max_iter=CONFIG['ppca_max_iterations'],tol=CONFIG['ppca_tolerance'],min_variance=CONFIG['ppca_minimum_observation_variance']).fit(standardized[train],mask[train])
    models.append(('ppca','deterministic',ppca))
    write_json(out/'history_ppca.json',ppca.history)
    np.savez_compressed(out/'model_ppca.npz',mean=ppca.mean,loading=ppca.loading,sigma2=ppca.sigma2)
    print(f'Observed-data PPCA fitted in {time.perf_counter()-before:.2f}s ({len(ppca.history)} EM iterations).',flush=True)
    # Every VAE is fitted before any test scores are computed or printed.
    for seed in CONFIG['seeds']:
        model=MLPVAE(seed=seed)
        model.fit(standardized[train],mask[train],standardized[val],mask[val],participant[val],
                  max_epochs=CONFIG['max_epochs'],patience=CONFIG['patience'],batch_size=CONFIG['batch_size'],
                  learning_rate=CONFIG['learning_rate'],clip_norm=CONFIG['gradient_clip_norm'],
                  min_delta=CONFIG['early_stop_min_delta_standardized_rmse'])
        models.append(('vae_mlp',seed,model))
        write_json(out/f'history_vae_seed{seed}.json',model.history)
        np.savez_compressed(out/f'model_vae_seed{seed}.npz',**model.params)
        print(f'VAE seed {seed}: {len(model.history)} epochs; validation-selected epoch {model.best_epoch}; {model.training_seconds:.2f}s.',flush=True)
    print('All fits frozen. Beginning final reconstruction scoring, including test.',flush=True)
    metrics={};per_person=[];summary_checks={};prior_checks={}
    predictions={'test_indices':test,'X_test_raw':x[test],'mask_test':mask[test],
                 'participant_test':participant[test],'segment_test':segment[test],'start_s_test':start_s[test]}
    prior_arrays={'evaluation_masks':mask[test],'participant_for_mask':participant[test]}
    observed_summary=window_summaries(x[test],mask[test])
    prior_checks['observed_test_summary_distribution']=distributions(observed_summary)
    for name,seed,model in models:
        key=f'{name}_seed{seed}' if isinstance(seed,int) else name
        model_metrics={'seed':seed,'splits':{}}
        if isinstance(model,MLPVAE):
            model_metrics.update(parameter_count=model.parameter_count,best_epoch=model.best_epoch,trained_epochs=len(model.history),
                                 training_seconds=model.training_seconds,
                                 reached_epoch_cap=len(model.history)==CONFIG['max_epochs'],
                                 stopped_for_validation_patience=len(model.history)<CONFIG['max_epochs'],
                                 observation_variance_standardized=model.observation_variance,
                                 observation_variance_raw_pupil_units_squared=model.observation_variance*global_sd**2)
        elif isinstance(model,ObservedPPCA):
            model_metrics.update(raw_parameter_count=int(model.mean.size+model.loading.size+1),
                                 em_iterations=len(model.history),
                                 reached_iteration_cap=len(model.history)==CONFIG['ppca_max_iterations'],
                                 final_relative_negative_log_likelihood_change=abs(model.history[-2]['observed_negative_log_likelihood']-model.history[-1]['observed_negative_log_likelihood'])/max(1.0,abs(model.history[-2]['observed_negative_log_likelihood'])),
                                 observation_variance_standardized=model.sigma2,
                                 observation_variance_raw_pupil_units_squared=model.sigma2*global_sd**2)
        else:
            model_metrics['raw_parameter_count']=int(model.mean.size+model.loading.size)
            model_metrics['iterations']=len(model.history)
            model_metrics['reached_iteration_cap']=len(model.history)==CONFIG['pca_max_iterations']
            model_metrics['parameter_count_note']='Mean plus loading entries; rank subspace has rotational redundancy. Training scores are latent coefficients, not a global prediction parameter array.'
        for split_name,rows in ix.items():
            prediction=model.reconstruct(standardized[rows],mask[rows])
            scores,person_rows=reconstruction_metrics(standardized[rows],prediction,mask[rows],participant[rows],global_sd,name,seed,split_name)
            per_person.extend(person_rows)
            if isinstance(model,ObservedPPCA):
                _,_,logpdf=model.posterior(standardized[rows],mask[rows],return_logpdf=True)
                scores['observed_marginal_nll_per_window_standardized']=float(-logpdf.mean())
                scores['observed_marginal_nll_per_observed_coordinate_standardized']=float(-logpdf.sum()/mask[rows].sum())
                scores['observed_marginal_nll_per_observed_coordinate_raw']=float(-logpdf.sum()/mask[rows].sum()+np.log(global_sd))
            if isinstance(model,MLPVAE):
                diagnostic=model.diagnostics(standardized[rows],mask[rows],mc_samples=CONFIG['vae_eval_monte_carlo_samples'],seed=3000+int(seed))
                diagnostic['mc_nll_per_observed_coordinate_raw']=diagnostic['mc_nll_per_observed_coordinate']+float(np.log(global_sd))
                diagnostic['mc_negative_elbo_per_window_raw']=diagnostic['mc_negative_elbo_per_window']+float(mask[rows].sum(axis=1).mean()*np.log(global_sd))
                scores['vae_diagnostics']=diagnostic
            model_metrics['splits'][split_name]=scores
            if split_name=='test':
                raw_prediction=prediction*global_sd+global_mean
                predictions[f'reconstruction_{key}_raw']=raw_prediction
                summary_checks[key]=compare_summaries(observed_summary,window_summaries(raw_prediction,mask[rows]))
                if isinstance(model,MLPVAE):
                    mu,lv=model.encode(standardized[rows],mask[rows])
                    predictions[f'posterior_mean_{key}']=mu;predictions[f'posterior_logvar_{key}']=lv
                elif isinstance(model,ObservedPPCA):
                    mu,cov=model.posterior(standardized[rows],mask[rows])
                    predictions['posterior_mean_ppca']=mu;predictions['posterior_covariance_ppca']=cov
                else:
                    predictions['scores_masked_rank4']=model.encode(standardized[rows],mask[rows])
        if isinstance(model,(MLPVAE,ObservedPPCA)):
            rng=np.random.default_rng(9000+(int(seed) if isinstance(seed,int) else 0))
            z,mean,noisy=model.prior_sample(len(test),rng)
            mean_raw=mean*global_sd+global_mean;noisy_raw=noisy*global_sd+global_mean
            prior_arrays[f'prior_latent_{key}']=z;prior_arrays[f'prior_mean_function_{key}_raw']=mean_raw
            prior_arrays[f'prior_noisy_observations_{key}_raw']=noisy_raw
            prior_checks[key]={
                'matching_mask_rule':'One independent prior draw per test window; apply that same empirical mask for all summaries. Test values never condition generation.',
                'prior_mean_function':distributions(window_summaries(mean_raw,mask[test])),
                'prior_noisy_observations':distributions(window_summaries(noisy_raw,mask[test]))}
        metrics[key]=model_metrics
    vae_test=[metrics[f'vae_mlp_seed{seed}']['splits']['test']['participant_macro_rmse_raw_pupil_units'] for seed in CONFIG['seeds']]
    metrics['vae_seed_summary']={'seeds':CONFIG['seeds'],'test_macro_rmse_raw_each_seed':vae_test,
                               'mean_test_macro_rmse_raw':float(np.mean(vae_test)),
                               'standard_deviation_across_seeds':float(np.std(vae_test,ddof=1)),
                               'note':'Seed dispersion is optimization variability, not a population confidence interval. No test-best seed was selected.'}
    metrics['total_wall_seconds']=time.perf_counter()-start
    write_json(out/'metrics.json',metrics)
    write_json(out/'reconstruction_summary_checks.json',summary_checks)
    write_json(out/'prior_predictive_summary_checks.json',prior_checks)
    np.savez_compressed(out/'test_reconstructions_and_latents.npz',**predictions)
    np.savez_compressed(out/'prior_samples_separate_from_reconstructions.npz',**prior_arrays)
    fields=list(per_person[0])
    for filename,records in [('all_split_perparticipant_metrics.csv',per_person),('heldout_perparticipant_rmse.csv',[r for r in per_person if r['split']=='test'])]:
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
    final={name:value['splits']['test']['participant_macro_rmse_raw_pupil_units'] for name,value in metrics.items() if isinstance(value,dict) and 'splits'in value}
    print(json.dumps({'test_participant_macro_rmse_raw_pupil_units':final,'total_wall_seconds':metrics['total_wall_seconds']},indent=2),flush=True)


if __name__=='__main__':
    main()
