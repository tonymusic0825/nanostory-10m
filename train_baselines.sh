for seed in 1 2 3; do
    python -m nanostory.train --run baseline_s$seed --seed $seed
done