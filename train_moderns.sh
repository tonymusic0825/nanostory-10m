for seed in 1 2 3; do
    python -m nanostory.train --run modern_s$seed --arch modern --seed $seed
done