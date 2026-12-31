# The numbers of pycox

Three scripts wrote the numbers that the Java code is compared with. They need Python 3.11, and [pycox](https://github.com/havakv/pycox) 0.3.0:

```bash
pip install torch pycox==0.3.0 h5py 'numpy<2' 'pandas<2.2' 'scikit-learn<1.6' 'scipy<1.13'
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE     # several at the same time are very slow without this
python values.py ~/.cache/time-will-tell ../src/test/resources/pycox.json
python train_causes.py ~/.cache/time-will-tell 10    # DeepHit with several causes, for FLCHAIN
python train.py ~/.cache/time-will-tell support 10 COX_PH COX_CC COX_TIME LOGISTIC_HAZARD PC_HAZARD PMF MTLR DEEP_HIT BCE_SURV    # one line for each network
```

`values.py` computes losses and gradients in 64 bits: in 32 bits, pycox itself loses digits where little chance is left.

How often the networks look at everybody (10 times for SUPPORT, 20 for METABRIC and FLCHAIN) was chosen with pycox on the validation people, before anybody looked at the test.
