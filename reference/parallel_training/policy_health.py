"""Read-only actor diagnostics. Never samples learner RNG or changes rewards."""
def summarize(actor,replay,updates,episode):
    import torch,numpy as np,time
    if replay.size==0:return None
    ids=np.linspace(0,replay.size-1,min(2048,replay.size),dtype=int)
    device=next(actor.parameters()).device
    obs=torch.as_tensor(replay.arrays['obs'][ids],device=device)
    roles=torch.as_tensor(replay.arrays['roles'][ids],device=device)
    with torch.no_grad():
        latent=actor.encoder(obs*actor.input_scale)
        logits=torch.zeros((len(obs),2),device=device)
        for role,head in enumerate(actor.heads):logits[roles==role]=head(latent[roles==role])
        unit=torch.tanh(logits)
        result={'at':time.time(),'episode':episode,'updates':updates,'sample_n':len(obs),'finite':bool(torch.isfinite(logits).all()),'direction_saturated_fraction':float((unit[:,1].abs()>.99).float().mean()),'direction_dead_fraction':float((unit[:,1].abs()==1).float().mean()),'direction_derivative_mean':float((1-unit[:,1]**2).mean()),'radius_saturated_fraction':float((unit[:,0].abs()>.99).float().mean()),'roles':{}}
        for role in (0,1):
            mask=roles==role
            if mask.any():result['roles'][str(role)]={'n':int(mask.sum()),'direction_saturated_fraction':float((unit[mask,1].abs()>.99).float().mean()),'direction_derivative_mean':float((1-unit[mask,1]**2).mean())}
    return result
