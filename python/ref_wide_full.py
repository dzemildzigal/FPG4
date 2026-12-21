#!/usr/bin/env python3
import sys, time, collections
import numpy as np
sys.path.insert(0, '/home/dzemo/Desktop/PROJECTS/FPG4/python')
import model, fixp_train as F, fixp_softmax as S

FMT=F.FMT; OFF=F.fields_of(FMT)[2]; PTS=[45,51,52]; VALID=10; P_IN=60
p=model.init_params(42,dtype=np.float32,width=64)
store=[]
for W,N,P in [(p['W1'],64,PTS[0]),(p['W2'],64,PTS[1]),(p['W3'],16,PTS[2])]:
    Wp=np.zeros((W.shape[0],N),dtype=np.float32); Wp[:,:W.shape[1]]=W
    e=int(np.ceil(np.log2(np.abs(W).max()))); P0=OFF-36+e
    Wi=np.rint(Wp.astype(np.float64)*2.0**(OFF-P0)).astype(np.int64)
    c,s=F.encode_blocks_sr(np.ascontiguousarray(Wi.T),P0,FMT,None,'nearest')
    store.append({'wc':np.ascontiguousarray(c.T),'ws':np.ascontiguousarray(s.T),'b':np.zeros(N,np.int64),'pb':OFF-F.PB_FRAC,'p':P})
opt=[F.new_state(*np.asarray(l['wc']).shape) for l in store]+[F.new_state(F.bias_column(l['b']).shape[0],1) for l in store]
orig=S.softmax_ce_int
def masked(z,target,batch=None,frac=0,valid=None):
    return orig(z,target,batch=batch,frac=frac,valid=(VALID if valid is None else valid))
F.fixp_softmax.softmax_ce_int=masked
F.P_FORCE=PTS
cfg=dict(F.RUNGS['L7d']); cfg['draw']=0; cfg['rot']=False
clock=F.AdamClock()
D=np.load('/tmp/mnist_wide.npz'); Xtr=D['Xtr'].astype(np.int64); ytr=D['ytr'].astype(np.int64)
Xte=D['Xte'].astype(np.int64); yte=D['yte'].astype(np.int64)
B=np.load('/tmp/batches_wide_10ep.npy')
NSTEPS=int(sys.argv[1]) if len(sys.argv)>1 else len(B)
EVERY=int(sys.argv[2]) if len(sys.argv)>2 else 1000
EPOCH=3750
t0=time.time(); losses=[]
epoch_acc=[]
print('REF_WIDE start steps',NSTEPS,'batches',len(B),flush=True)
for step in range(1,NSTEPS+1):
    b=B[step-1].astype(np.int64)
    loss,cnt=F.train_step(store,opt,Xtr[b],ytr[b],P_IN,clock,{'back':None,'store':None},cfg,FMT)
    losses.append(loss / 2.0**24)
    if step % 100 == 0:
        print('step %d loss %.6f elapsed %.1f s' % (step,float(np.mean(losses[-100:])),time.time()-t0),flush=True)
    if step % EPOCH == 0 or step == NSTEPS:
        acc=F.evaluate(Xte,yte,P_IN,store,rot=False)
        epoch_acc.append((step,acc,float(np.mean(losses[-EPOCH:]))))
        print('EVAL step %d acc %.2f loss %.6f elapsed %.1f s' % (step,acc/100.0,float(np.mean(losses[-EPOCH:])),time.time()-t0),flush=True)
        np.savez('/tmp/ref_wide_out.npz',
                 **{f'wc{l}':store[l]['wc'].astype(np.uint8) for l in range(3)},
                 **{f'ws{l}':store[l]['ws'].astype(np.uint8) for l in range(3)},
                 **{f'b{l}':store[l]['b'].astype(np.int64) for l in range(3)},
                 losses=np.asarray(losses,dtype=np.float32),
                 epoch_acc=np.asarray(epoch_acc,dtype=np.float64),
                 steps=step)
print('REF_WIDE DONE steps %d acc %.2f loss %.6f sec %.1f' % (NSTEPS, epoch_acc[-1][1]/100.0, epoch_acc[-1][2], time.time()-t0),flush=True)
