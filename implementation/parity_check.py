"""Compare the PyTorch port with independently checked NumPy reference formulas."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch_vae import TorchMLPVAE


def run_parity(reference_dir,model_class=TorchMLPVAE):
    reference_dir=Path(reference_dir).resolve()
    sys.path.insert(0,str(reference_dir))
    from reference_models import MLPVAE
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(681)
    reference=MLPVAE(dimension=160,hidden=32,latent=4,seed=17)
    model=model_class(dimension=160,hidden=32,latent=4,seed=17,dtype=torch.float64,device='cpu')
    initial_error=max(float(np.max(np.abs(reference.params[k]-v))) for k,v in model.numpy_parameters().items())
    model.load_numpy_parameters(reference.params)
    x=rng.normal(size=(4,160));mask=rng.random(x.shape)>0.25
    epsilon=rng.normal(size=(4,4))
    ref_loss,ref_parts,ref_grad=reference.loss_and_grad(x,mask,epsilon=epsilon)
    xt=model.tensor(x);mt=model.tensor(mask,boolean=True);et=model.tensor(epsilon)
    model.zero_grad(set_to_none=True)
    loss,parts=model.negative_elbo(xt,mt,et)
    loss.backward()
    loss_error=abs(ref_loss-float(loss.detach()))
    part_errors={key:abs(ref_parts[key]-float(value.detach())) for key,value in parts.items()}
    reconstruction_error=float(np.max(np.abs(reference.reconstruct(x,mask)-model.reconstruct_numpy(x,mask))))
    mu_np,lv_np=reference.encode(x,mask);mu_t,lv_t=model.encode_numpy(x,mask)
    gradient_errors={}
    for name,param in model.params.items():
        actual=param.grad.detach().cpu().numpy()
        difference=np.abs(ref_grad[name]-actual)
        gradient_errors[name]={'entries':int(actual.size),'maximum_absolute_error':float(difference.max()),
                              'relative_l2_error':float(np.linalg.norm(difference)/max(1e-12,np.linalg.norm(ref_grad[name])))}
        np.testing.assert_allclose(actual,ref_grad[name],rtol=2e-10,atol=2e-11,err_msg=name)
    np.testing.assert_allclose(loss.detach().numpy(),ref_loss,rtol=2e-12,atol=2e-11)
    np.testing.assert_allclose(model.reconstruct_numpy(x,mask),reference.reconstruct(x,mask),rtol=2e-12,atol=2e-11)
    np.testing.assert_allclose(mu_t,mu_np,rtol=2e-12,atol=2e-11)
    np.testing.assert_allclose(lv_t,lv_np,rtol=2e-12,atol=2e-11)
    changed=x.copy();changed[~mask]=rng.normal(100,20,size=int((~mask).sum()))
    changed_loss=model.negative_elbo(model.tensor(changed),mt,et)[0]
    masked_error=abs(float(changed_loss.detach())-float(loss.detach()))
    if masked_error>1e-12:
        raise AssertionError('Masked values affected the PyTorch loss.')
    # First Adam update with the same gradient and clipping threshold.
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,betas=(0.9,0.999),eps=1e-8,
                               weight_decay=0.0,amsgrad=False,foreach=False,fused=False)
    norm=float(np.sqrt(sum(np.sum(g*g) for g in ref_grad.values())))
    clip=min(1.0,10.0/max(norm,1e-12))
    manual={name:value-1e-3*(ref_grad[name]*clip)/(np.sqrt((ref_grad[name]*clip)**2)+1e-8) for name,value in reference.params.items()}
    torch.nn.utils.clip_grad_norm_(model.parameters(),10.0,error_if_nonfinite=True,foreach=False)
    optimizer.step()
    update_error=max(float(np.max(np.abs(manual[name]-value))) for name,value in model.numpy_parameters().items())
    if update_error>1e-9:
        raise AssertionError('First Adam update disagrees with the reference beyond guard/roundoff tolerance.')
    return {'passed':True,'framework':'PyTorch','torch_version':torch.__version__,'device':'cpu','dtype':'float64',
            'reference_sha256':hashlib.sha256((reference_dir/'reference_models.py').read_bytes()).hexdigest(),
            'seed':17,'batch_seed':681,'fixed_noise':True,'parameter_count':model.parameter_count,
            'initialization_max_absolute_error':initial_error,
            'negative_elbo_absolute_error':loss_error,'loss_component_absolute_errors':part_errors,
            'deterministic_reconstruction_max_absolute_error':reconstruction_error,
            'posterior_mean_max_absolute_error':float(np.max(np.abs(mu_np-mu_t))),
            'posterior_logvar_max_absolute_error':float(np.max(np.abs(lv_np-lv_t))),
            'gradient_errors':gradient_errors,
            'all_gradient_entries_checked':sum(v['entries'] for v in gradient_errors.values()),
            'masked_value_invariance_absolute_error':masked_error,
            'first_adam_update_max_absolute_error':update_error,
            'model_class':f'{model_class.__module__}.{model_class.__qualname__}',
            'clipping_note':'Both use threshold10; PyTorch adds a numerical norm guard, so bitwise agreement is not assumed.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',default=str(Path(__file__).resolve().parents[1]/'prototype'))
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    result=run_parity(args.reference_dir)
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    summary={k:v for k,v in result.items() if k!='gradient_errors'}
    summary['maximum_gradient_absolute_error']=max(v['maximum_absolute_error'] for v in result['gradient_errors'].values())
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
