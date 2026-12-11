"""Execute a new PyTorch VAE run with unchanged NumPy linear baselines.

Outputs are written to a separate directory. Existing NumPy results are neither
overwritten nor relabeled. The test set enters scoring only after all fits end.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
import numpy as np
import scipy
import torch
from torch_vae import TorchMLPVAE,fit_torch
from parity_check import run_parity


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def callable_provenance(value):
    try:
        source=inspect.getsource(value)
    except (OSError,TypeError):
        source=None
    return {'qualified_name':f'{value.__module__}.{value.__qualname__}',
            'source_sha256':hashlib.sha256(source.encode()).hexdigest() if source is not None else None,
            'source_inspectable':source is not None}


def run_experiment(data,out,reference_dir,device='cpu',model_class=TorchMLPVAE,fit_function=fit_torch):
    """Run the declared comparison using the supplied model/training definitions.

    Notebook callers can pass their visible class and function; those definitions
    are actually used, including in model parity checks and checkpoint reloads.
    A changed objective must pass the reference-parity contract to remain this
    framework-port comparison. New scientific models require a declared new run.
    """
    args=SimpleNamespace(data=data,out=out,reference_dir=reference_dir,device=device)
    reference=Path(args.reference_dir).resolve();out=Path(args.out).resolve();path=Path(args.data).resolve()
    if out==reference or reference in out.parents:
        raise ValueError('Choose a separate output directory; original NumPy files are protected.')
    sys.path.insert(0,str(reference))
    from reference_models import MaskedLowRank,ObservedPPCA
    from run_reference import CONFIG,write_json,reconstruction_metrics,window_summaries,compare_summaries,distributions
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. The validated default is CPU.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(17)
    out.mkdir(parents=True,exist_ok=True)
    protected=[reference/'reference_models.py',reference/'run_reference.py',reference/'results'/'metrics.json',reference/'results'/'test_reconstructions_and_latents.npz']
    before_hashes={str(f):digest(f) for f in protected if f.exists()}
    parity=run_parity(reference,model_class=model_class)
    write_json(out/'parity.json',parity)
    print('PyTorch/NumPy loss, reconstruction, all-gradient and first-Adam-step parity passed.',flush=True)
    with np.load(path,allow_pickle=False) as data:
        x=np.asarray(data['X'],dtype=np.float64);mask=np.asarray(data['mask'],dtype=bool)
        participant=np.asarray(data['participant'],dtype=int);segment=np.asarray(data['segment'],dtype=int)
        start_s=np.asarray(data['start_s'],dtype=float);split=np.asarray(data['split']).astype(str)
    if x.ndim!=2 or x.shape[1]!=160 or mask.shape!=x.shape or not np.array_equal(mask,np.isfinite(x)):
        raise ValueError('Expected raw X[N,160], NaN missing entries, and the matching finite-value mask.')
    if np.any(mask.sum(axis=1)==0) or set(np.unique(split))!={'train','validation','test'}:
        raise ValueError('Every window needs observations; exactly three declared splits are required.')
    for run in np.unique(segment):
        if len(np.unique(split[segment==run]))!=1:
            raise ValueError('A film segment appears in multiple partitions.')
    identifiers=list(zip(participant.tolist(),segment.tolist(),start_s.tolist()))
    if len(identifiers)!=len(set(identifiers)):
        raise ValueError('Duplicate window identity.')
    data_hash=digest(path)
    original_config=reference/'results'/'config.json'
    if original_config.exists():
        previous=json.loads(original_config.read_text())
        if previous['data_sha256']!=data_hash:
            raise ValueError('This port comparison requires the same data file as the preserved NumPy run.')
    indices={name:np.flatnonzero(split==name) for name in ['train','validation','test']}
    train=indices['train'];val=indices['validation'];test=indices['test']
    observed_train=x[train][mask[train]]
    center=float(observed_train.mean());scale=float(observed_train.std())
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Training standard deviation must be finite and positive.')
    standardized=np.where(mask,(x-center)/scale,0.0)
    config=copy.deepcopy(CONFIG)
    preprocessing=path.parent/'preprocessing_config.json'
    if preprocessing.exists():
        metadata=json.loads(preprocessing.read_text())
        actual_hz=metadata['sampling_frequency_hz']/metadata['bin_width_samples']
        if not np.isclose(actual_hz,CONFIG['sampling_hz']) or metadata['window_positions']!=x.shape[1]:
            raise ValueError('Sampling metadata disagrees with model contract.')
        config['window_duration_seconds']=metadata['window_length_seconds']
    config.update({
        'execution_frameworks':{'masked_rank4':'NumPy','ppca':'NumPy','vae_mlp':'PyTorch'},
        'data_sha256':data_hash,'global_training_mean_raw_pupil_units':center,
        'global_training_standard_deviation_raw_pupil_units':scale,
        'random_stream':'Original NumPy initialization/shuffle/epsilon stream retained for a controlled framework port; neural forward, autograd, clipping and Adam use PyTorch.',
        'gradient_clipping_implementation':'torch.nn.utils.clip_grad_norm_, max_norm10, foreach=False; its numerical denominator guard can cause tiny differences from the hand-written reference.',
        'dtype':'torch.float64','device':args.device,'deterministic_algorithms':True,
        'numpy_results_relabelled':False,'original_numpy_files_untouched':True,
        'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'torch':str(torch.__version__),
                       'platform':platform.platform(),'cuda_available':torch.cuda.is_available(),
                       'torch_cuda_build':torch.version.cuda,'torch_num_threads':torch.get_num_threads()},
        'packaged_code_sha256':{name:digest(Path(__file__).parent/name) for name in ['torch_vae.py','parity_check.py','run_pytorch.py']},
        'implementation_provenance':{'notebook_or_other_overrides_supplied':model_class is not TorchMLPVAE or fit_function is not fit_torch,
                                     'model_class':callable_provenance(model_class),'fit_function':callable_provenance(fit_function),
                                     'note':'The supplied definitions are used directly. If interactive source inspection is unavailable, preserve the executed notebook as the source record.'},
        'unchanged_reference_code_sha256':{name:digest(reference/name) for name in ['reference_models.py','run_reference.py']},
        'split_counts':{name:{'windows':len(rows),'participants':len(np.unique(participant[rows])),
                              'participant_ids':np.unique(participant[rows]).tolist(),'segments':np.unique(segment[rows]).tolist(),
                              'observed_positions':int(mask[rows].sum())} for name,rows in indices.items()}
    })
    training_people=set(participant[train].tolist())
    config['evaluated_people_without_retained_training_windows']={name:sorted(set(participant[indices[name]].tolist())-training_people) for name in ['validation','test']}
    write_json(out/'config.json',config)
    np.savez_compressed(out/'immutable_split_and_scaling.npz',train_indices=train,validation_indices=val,test_indices=test,
                        participant=participant,segment=segment,start_s=start_s,global_mean=center,global_sd=scale)
    started=time.perf_counter();models=[]
    pca=MaskedLowRank(latent=4,max_iter=CONFIG['pca_max_iterations'],tol=CONFIG['pca_tolerance'],ridge=CONFIG['pca_solve_ridge']).fit(standardized[train],mask[train])
    ppca=ObservedPPCA(latent=4,max_iter=CONFIG['ppca_max_iterations'],tol=CONFIG['ppca_tolerance'],min_variance=CONFIG['ppca_minimum_observation_variance']).fit(standardized[train],mask[train])
    models.extend([('masked_rank4','deterministic',pca),('ppca','deterministic',ppca)])
    write_json(out/'history_masked_rank4.json',pca.history);write_json(out/'history_ppca.json',ppca.history)
    np.savez_compressed(out/'model_masked_rank4.npz',mean=pca.mean,loading=pca.loading)
    np.savez_compressed(out/'model_ppca.npz',mean=ppca.mean,loading=ppca.loading,sigma2=ppca.sigma2)
    print('Unchanged NumPy baselines fitted; starting fresh PyTorch VAE fits.',flush=True)
    checkpoint_checks={}
    for seed in CONFIG['seeds']:
        torch.manual_seed(seed)
        model=model_class(seed=seed,dtype=torch.float64,device=args.device)
        model=fit_function(model,standardized[train],mask[train],standardized[val],mask[val],participant[val],
                  max_epochs=CONFIG['max_epochs'],patience=CONFIG['patience'],batch_size=CONFIG['batch_size'],
                  learning_rate=CONFIG['learning_rate'],clip_norm=CONFIG['gradient_clip_norm'],
                  min_delta=CONFIG['early_stop_min_delta_standardized_rmse'])
        models.append(('vae_mlp',seed,model))
        write_json(out/f'history_vae_seed{seed}.json',model.history)
        np.savez_compressed(out/f'model_vae_seed{seed}.npz',**model.numpy_parameters())
        checkpoint={'state_dict':model.state_dict(),'framework':'PyTorch','torch_version':str(torch.__version__),
                    'model_config':{'dimension':160,'hidden':32,'latent':4,'seed':seed,'dtype':'float64'},
                    'normalization':{'mean':center,'standard_deviation':scale},'data_sha256':data_hash,
                    'selected_epoch':model.best_epoch,'checkpoint_kind':'validation-selected inference parameters; optimizer state is not included'}
        checkpoint_path=out/f'checkpoint_vae_seed{seed}.pt'
        torch.save(checkpoint,checkpoint_path)
        # Check serialization on validation data; the test set is still unused.
        loaded=torch.load(checkpoint_path,map_location=args.device,weights_only=True)
        restored=model_class(seed=seed,dtype=torch.float64,device=args.device)
        restored.load_state_dict(loaded['state_dict']);restored.eval()
        error=float(np.max(np.abs(restored.reconstruct_numpy(standardized[val[:4]],mask[val[:4]])-model.reconstruct_numpy(standardized[val[:4]],mask[val[:4]]))))
        if error>1e-12:
            raise AssertionError('PyTorch checkpoint round trip changed predictions.')
        checkpoint_checks[str(seed)]={'validation_reconstruction_max_absolute_error':error,'passed':True}
        print(f'PyTorch seed{seed}: {len(model.history)} epochs, selected{model.best_epoch}, {model.training_seconds:.2f}s.',flush=True)
    print('All fits frozen; beginning final scores, including test.',flush=True)
    metrics={};per_person=[];summary_checks={};prior_checks={}
    predictions={'test_indices':test,'X_test_raw':x[test],'mask_test':mask[test],
                 'participant_test':participant[test],'segment_test':segment[test],'start_s_test':start_s[test]}
    prior_arrays={'evaluation_masks':mask[test],'participant_for_mask':participant[test]}
    observed_summaries=window_summaries(x[test],mask[test],sampling_hz=CONFIG['sampling_hz'])
    prior_checks['observed_test_summary_distribution']=distributions(observed_summaries)
    for name,seed,model in models:
        is_torch=isinstance(model,model_class)
        key=f'{name}_seed{seed}' if isinstance(seed,int) else name
        entry={'seed':seed,'framework':'PyTorch' if is_torch else 'NumPy','splits':{}}
        if is_torch:
            entry.update(parameter_count=model.parameter_count,best_epoch=model.best_epoch,trained_epochs=len(model.history),
                         training_seconds=model.training_seconds,reached_epoch_cap=len(model.history)==CONFIG['max_epochs'],
                         stopped_for_validation_patience=len(model.history)<CONFIG['max_epochs'],
                         observation_variance_standardized=model.observation_variance,
                         observation_variance_raw_pupil_units_squared=model.observation_variance*scale**2)
        elif isinstance(model,ObservedPPCA):
            entry.update(raw_parameter_count=int(model.mean.size+model.loading.size+1),em_iterations=len(model.history),
                         reached_iteration_cap=len(model.history)==CONFIG['ppca_max_iterations'],
                         final_relative_negative_log_likelihood_change=abs(model.history[-2]['observed_negative_log_likelihood']-model.history[-1]['observed_negative_log_likelihood'])/max(1.0,abs(model.history[-2]['observed_negative_log_likelihood'])),
                         observation_variance_standardized=model.sigma2,observation_variance_raw_pupil_units_squared=model.sigma2*scale**2)
        else:
            entry.update(raw_parameter_count=int(model.mean.size+model.loading.size),iterations=len(model.history),reached_iteration_cap=len(model.history)==CONFIG['pca_max_iterations'])
        for split_name,rows in indices.items():
            prediction=model.reconstruct_numpy(standardized[rows],mask[rows]) if is_torch else model.reconstruct(standardized[rows],mask[rows])
            scores,records=reconstruction_metrics(standardized[rows],prediction,mask[rows],participant[rows],scale,name,seed,split_name)
            for record in records:
                record['framework']=entry['framework']
            per_person.extend(records)
            if is_torch:
                diagnostic=model.diagnostics(standardized[rows],mask[rows],mc_samples=CONFIG['vae_eval_monte_carlo_samples'],seed=3000+seed)
                diagnostic['mc_nll_per_observed_coordinate_raw']=diagnostic['mc_nll_per_observed_coordinate']+float(np.log(scale))
                diagnostic['mc_negative_elbo_per_window_raw']=diagnostic['mc_negative_elbo_per_window']+float(mask[rows].sum(axis=1).mean()*np.log(scale))
                scores['vae_diagnostics']=diagnostic
            elif isinstance(model,ObservedPPCA):
                _,_,logpdf=model.posterior(standardized[rows],mask[rows],return_logpdf=True)
                scores['observed_marginal_nll_per_window_standardized']=float(-logpdf.mean())
                scores['observed_marginal_nll_per_observed_coordinate_standardized']=float(-logpdf.sum()/mask[rows].sum())
                scores['observed_marginal_nll_per_observed_coordinate_raw']=float(-logpdf.sum()/mask[rows].sum()+np.log(scale))
            entry['splits'][split_name]=scores
            if split_name=='test':
                raw_prediction=prediction*scale+center
                predictions[f'reconstruction_{key}_raw']=raw_prediction
                summary_checks[key]=compare_summaries(observed_summaries,window_summaries(raw_prediction,mask[rows],sampling_hz=CONFIG['sampling_hz']))
                if is_torch:
                    mean,logvar=model.encode_numpy(standardized[rows],mask[rows])
                    predictions[f'posterior_mean_{key}']=mean;predictions[f'posterior_logvar_{key}']=logvar
                elif isinstance(model,ObservedPPCA):
                    mean,covariance=model.posterior(standardized[rows],mask[rows])
                    predictions['posterior_mean_ppca']=mean;predictions['posterior_covariance_ppca']=covariance
                else:
                    predictions['scores_masked_rank4']=model.encode(standardized[rows],mask[rows])
        if is_torch or isinstance(model,ObservedPPCA):
            rng=np.random.default_rng(9000+(seed if isinstance(seed,int) else 0))
            z,mean,noisy=model.prior_sample(len(test),rng)
            mean_raw=mean*scale+center;noisy_raw=noisy*scale+center
            prior_arrays[f'prior_latent_{key}']=z;prior_arrays[f'prior_mean_function_{key}_raw']=mean_raw
            prior_arrays[f'prior_noisy_observations_{key}_raw']=noisy_raw
            prior_checks[key]={'framework':entry['framework'],
                              'matching_mask_rule':'Independent prior draw per test-window mask; test values never condition the draw.',
                              'prior_mean_function':distributions(window_summaries(mean_raw,mask[test],sampling_hz=CONFIG['sampling_hz'])),
                              'prior_noisy_observations':distributions(window_summaries(noisy_raw,mask[test],sampling_hz=CONFIG['sampling_hz']))}
        metrics[key]=entry
    vae_values=[metrics[f'vae_mlp_seed{seed}']['splits']['test']['participant_macro_rmse_raw_pupil_units'] for seed in CONFIG['seeds']]
    metrics['vae_seed_summary']={'framework':'PyTorch','seeds':CONFIG['seeds'],'test_macro_rmse_raw_each_seed':vae_values,
                               'mean_test_macro_rmse_raw':float(np.mean(vae_values)),
                               'standard_deviation_across_seeds':float(np.std(vae_values,ddof=1)),
                               'note':'Optimization-seed dispersion, not a population confidence interval; no test-best seed selection.'}
    metrics['total_wall_seconds']=time.perf_counter()-started
    after_hashes={str(f):digest(f) for f in protected if f.exists()}
    if after_hashes!=before_hashes:
        raise AssertionError('A protected original NumPy source/result changed during execution.')
    write_json(out/'protected_numpy_files_verification.json',{'unchanged':True,'sha256':after_hashes})
    write_json(out/'checkpoint_roundtrip_verification.json',checkpoint_checks)
    write_json(out/'metrics.json',metrics);write_json(out/'reconstruction_summary_checks.json',summary_checks)
    write_json(out/'prior_predictive_summary_checks.json',prior_checks)
    np.savez_compressed(out/'test_reconstructions_and_latents.npz',**predictions)
    np.savez_compressed(out/'prior_samples_separate_from_reconstructions.npz',**prior_arrays)
    for filename,records in [('all_split_perparticipant_metrics.csv',per_person),('heldout_perparticipant_rmse.csv',[r for r in per_person if r['split']=='test'])]:
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(per_person[0]));writer.writeheader();writer.writerows(records)
    result={key:{'framework':entry['framework'],'test_macro_rmse':entry['splits']['test']['participant_macro_rmse_raw_pupil_units']} for key,entry in metrics.items() if isinstance(entry,dict) and 'splits'in entry}
    print(json.dumps({'results':result,'seconds':metrics['total_wall_seconds'],'original_numpy_files_untouched':True},indent=2),flush=True)
    return {'metrics':metrics,'config':config,'out_dir':str(out)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--reference-dir',default=str(Path(__file__).resolve().parents[1]/'prototype'))
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args()
    run_experiment(args.data,args.out,args.reference_dir,device=args.device)


if __name__=='__main__':
    main()
