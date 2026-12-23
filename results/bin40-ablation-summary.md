# Bin-40 ablation — grok-long readout

REPLAY GATE: PASS — results/grok-long.csv and results/grok-long-replay.csv are byte-identical (10419 bytes); the recorded trajectory is proven replayable at full scale from its config line.

config: p=97 train_frac=0.4 split_seed=0x5eed5411 batch_seed=0xba7ce5 model_seed=0x900d5eed B=64 steps=60000 eval_every=250 ckpt_every=500 eval_train=2000 eval_val=3000 d_model=128 n_heads=4 n_layers=2 d_ff=512 lr=0.001 beta1=0.9 beta2=0.999 eps=0.00000001 wd=0.1

Probe set: 500 val pairs (probe seed 0x1afd05e), the fourier round's own draw; arms per checkpoint:
`model` = the raw aligned wave; `full` = all-bin reconstruction (the round-trip baseline);
`drop<K>` = every bin except K; `best10` = the checkpoint's globally best 10 bins; `best10drop<K>` = the
best 10 bins with K excluded. The control bin is the median-incoherent-power bin among k=1..48
excluding the targets (per checkpoint, stated below). Lobe mass = argmax-error mass at offsets ±40/±41.

## Step 20000

control bin: k=32

incoherent power at the target bins and their neighbors; k=39: rank 21 of 49; k=40: rank 8 of 49; k=41: rank 15 of 49

| mode | target | acc | Δacc | rest CE | ΔCE | lobe mass | Δlobe |
|---|---:|---:|---:|---:|---:|---:|---:|
| model | none | 0.4000 | | 3.0365 | | 0.0800 | |
| full | none | 0.4000 | +0.0000 | 3.0365 | +0.0000 | 0.0800 | +0.0000 |
| drop | 39 | 0.3980 | -0.0020 | 3.0020 | -0.0345 | 0.0820 | +0.0020 |
| drop | 40 | 0.3960 | -0.0040 | 3.0915 | +0.0550 | 0.0960 | +0.0160 |
| drop | 41 | 0.4000 | +0.0000 | 3.0170 | -0.0195 | 0.0880 | +0.0080 |
| drop | 32 | 0.3980 | -0.0020 | 3.0127 | -0.0239 | 0.0800 | +0.0000 |
| best10 | none | 0.5620 | +0.1620 | 2.3707 | -0.6658 | 0.1080 | +0.0280 |
| best10drop | 39 | 0.5620 | +0.0000 | 2.3707 | +0.0000 | 0.1080 | +0.0000 |
| best10drop | 40 | 0.5600 | -0.0020 | 2.4313 | +0.0606 | 0.1160 | +0.0080 |
| best10drop | 41 | 0.5620 | +0.0000 | 2.3707 | +0.0000 | 0.1080 | +0.0000 |
| best10drop | 32 | 0.5620 | +0.0000 | 2.3707 | +0.0000 | 0.1080 | +0.0000 |

## Step 30000

control bin: k=47

incoherent power at the target bins and their neighbors; k=39: rank 20 of 49; k=40: rank 7 of 49; k=41: rank 16 of 49

| mode | target | acc | Δacc | rest CE | ΔCE | lobe mass | Δlobe |
|---|---:|---:|---:|---:|---:|---:|---:|
| model | none | 0.4400 | | 2.3703 | | 0.1580 | |
| full | none | 0.4400 | +0.0000 | 2.3703 | +0.0000 | 0.1580 | +0.0000 |
| drop | 39 | 0.4400 | +0.0000 | 2.3500 | -0.0203 | 0.1580 | +0.0000 |
| drop | 40 | 0.4200 | -0.0200 | 2.5135 | +0.1432 | 0.1560 | -0.0020 |
| drop | 41 | 0.4380 | -0.0020 | 2.3405 | -0.0298 | 0.1360 | -0.0220 |
| drop | 47 | 0.4420 | +0.0020 | 2.3396 | -0.0308 | 0.1500 | -0.0080 |
| best10 | none | 0.8140 | +0.3740 | 1.6492 | -0.7212 | 0.0820 | -0.0760 |
| best10drop | 39 | 0.8140 | +0.0000 | 1.6492 | +0.0000 | 0.0820 | +0.0000 |
| best10drop | 40 | 0.7860 | -0.0280 | 1.7815 | +0.1324 | 0.0940 | +0.0120 |
| best10drop | 41 | 0.8140 | +0.0000 | 1.6492 | +0.0000 | 0.0820 | +0.0000 |
| best10drop | 47 | 0.8140 | +0.0000 | 1.6492 | +0.0000 | 0.0820 | +0.0000 |

## Step 37500

control bin: k=2

incoherent power at the target bins and their neighbors; k=39: rank 22 of 49; k=40: rank 4 of 49; k=41: rank 19 of 49

| mode | target | acc | Δacc | rest CE | ΔCE | lobe mass | Δlobe |
|---|---:|---:|---:|---:|---:|---:|---:|
| model | none | 0.4860 | | 2.0537 | | 0.1460 | |
| full | none | 0.4860 | +0.0000 | 2.0537 | +0.0000 | 0.1460 | +0.0000 |
| drop | 39 | 0.4900 | +0.0040 | 2.0300 | -0.0237 | 0.1420 | -0.0040 |
| drop | 40 | 0.4620 | -0.0240 | 2.2429 | +0.1892 | 0.1340 | -0.0120 |
| drop | 41 | 0.4860 | +0.0000 | 2.0314 | -0.0223 | 0.1380 | -0.0080 |
| drop | 2 | 0.4900 | +0.0040 | 2.0168 | -0.0370 | 0.1500 | +0.0040 |
| best10 | none | 0.8220 | +0.3360 | 1.6097 | -0.4440 | 0.0600 | -0.0860 |
| best10drop | 39 | 0.8220 | +0.0000 | 1.6097 | +0.0000 | 0.0600 | +0.0000 |
| best10drop | 40 | 0.7900 | -0.0320 | 1.7882 | +0.1784 | 0.0780 | +0.0180 |
| best10drop | 41 | 0.8220 | +0.0000 | 1.6097 | +0.0000 | 0.0600 | +0.0000 |
| best10drop | 2 | 0.8220 | +0.0000 | 1.6097 | +0.0000 | 0.0600 | +0.0000 |

## Step 45000

control bin: k=26

incoherent power at the target bins and their neighbors; k=39: rank 30 of 49; k=40: rank 9 of 49; k=41: rank 31 of 49

| mode | target | acc | Δacc | rest CE | ΔCE | lobe mass | Δlobe |
|---|---:|---:|---:|---:|---:|---:|---:|
| model | none | 0.9860 | | 0.0453 | | 0.0060 | |
| full | none | 0.9860 | +0.0000 | 0.0453 | +0.0000 | 0.0060 | +0.0000 |
| drop | 39 | 0.9880 | +0.0020 | 0.0469 | +0.0015 | 0.0040 | -0.0020 |
| drop | 40 | 0.9860 | +0.0000 | 0.0507 | +0.0054 | 0.0060 | +0.0000 |
| drop | 41 | 0.9880 | +0.0020 | 0.0484 | +0.0030 | 0.0060 | +0.0000 |
| drop | 26 | 0.9900 | +0.0040 | 0.0487 | +0.0034 | 0.0060 | +0.0000 |
| best10 | none | 0.9900 | +0.0040 | 1.8465 | +1.8012 | 0.0020 | -0.0040 |
| best10drop | 39 | 0.9900 | +0.0000 | 1.8465 | +0.0000 | 0.0020 | +0.0000 |
| best10drop | 40 | 0.9840 | -0.0060 | 1.8426 | -0.0039 | 0.0060 | +0.0040 |
| best10drop | 41 | 0.9900 | +0.0000 | 1.8465 | +0.0000 | 0.0020 | +0.0000 |
| best10drop | 26 | 0.9900 | +0.0000 | 1.8465 | +0.0000 | 0.0020 | +0.0000 |

