# AeroBrain simulation results

These results come from the original two-step evaluation reported in the [OpenFlyV2 paper](https://arxiv.org/pdf/2610.39287). Use `--denoise-steps 2` when following the [evaluation guide](navigation.md#run-a-simulator-evaluation). The README quick start uses one step. Independent simulator runs may vary.

## Public subset (600 episodes)

For comparisons, select all 100 episodes from each environment below in the [fixed manifest](../configs/eval/fixed_test_1100.json). Use the [evaluation assets and calibration instructions](https://huggingface.co/datasets/IPEC-COMMUNITY/OpenFly_DataGen/tree/main/openflyv2_eval_assets) for scene setup. The two unseen environments use calibration from their training trajectories. Report the subset, denoising steps and calibration used.

[Download the 600 episode results (CSV)](aerobrain_public_600.csv). The `path` column matches the manifest. Average each metric across all episodes, including failures. The CSV stores success and oracle success as binary indicators, SPL as a fraction and navigation error (NE) in meters. The tables express success rate (SR), success weighted by path length (SPL) and oracle success rate (OSR) as percentages.

| Environment | Episodes | Successes | SR (%) ↑ | NE (m) ↓ | SPL (%) ↑ | OSR (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `env_airsim_16` (unseen) | 100 | 47 | 47.00 | 34.41 | 45.37 | 58.00 |
| `env_airsim_18` (seen) | 100 | 73 | 73.00 | 35.35 | 71.69 | 76.00 |
| `env_airsim_26` (seen) | 100 | 69 | 69.00 | 29.77 | 67.17 | 76.00 |
| `env_airsim_sh` (seen) | 100 | 64 | 64.00 | 40.15 | 63.36 | 69.00 |
| `env_ue_bigcity` (unseen) | 100 | 74 | 74.00 | 26.05 | 73.73 | 80.00 |
| `env_ue_smallcity` (seen) | 100 | 86 | 86.00 | 17.43 | 85.18 | 91.00 |
| **Public subset** | 600 | 413 | 68.83 | 30.53 | 67.75 | 75.00 |

### Full benchmark (11 environments)

The full benchmark includes the five 3DGS environments. Its seen and unseen splits correspond to Fig. 4B of the paper.

| Split | Episodes | Successes | SR (%) ↑ | NE (m) ↓ | SPL (%) ↑ | OSR (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Seen | 800 | 506 | 63.25 | 32.87 | 61.68 | 70.75 |
| Unseen | 300 | 154 | 51.33 | 37.73 | 50.16 | 61.00 |
| Overall | 1100 | 660 | 60.00 | 34.19 | 58.54 | 68.09 |
