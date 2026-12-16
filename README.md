# FSO-MAPD

Reproducible experiments for online multi-UAV pickup and delivery with service-aware assignment and motion planning.

[Per-seed results](data/per_seed.csv) · [Offline analysis](analyse.py) · [Simulation replay](replay.py) · [Policy](engine/city_policy.py) · [中文复现说明](#中文复现说明)

The evaluation contains 384 distinct missions and 4,352 runs on four synthetic urban grids. Each mission fixes its initial positions, released orders, movement disturbances and feedback schedule across policies. A and B contain 256 missions with seven configurations each. C contains 128 independent missions with 20 configurations each, including the exploratory crossed ablation. Serial timing repeats are stored separately.

## Recompute the estimates

Use Python 3.10 in a clean virtual environment. The recorded environment used CPython 3.10.11 on Windows. Run the commands below in the repository root after activating the environment. Keep assertions enabled and preserve file bytes when checking out the repository. The source integrity checks are sensitive to line-ending changes.

```sh
git clone https://github.com/hiiiyl/FSO-MAPD.git
cd FSO-MAPD
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# On Linux or macOS use source .venv/bin/activate instead.
python -m pip install numpy==2.2.6 scipy==1.15.3
python -B analyse.py
```

The offline check requires no simulator download. It checks the locked engine files, recomputes pairing and input hashes, reconciles the flat CSV with all raw records, validates order histories and reports the timing distributions. It prints external comparisons, deployment and map subsets, late-release counts, ablations and crossed effects. Redirect stdout to a local file to retain a report.

| A and B | Completed | Mean deliveries per step | Gain of Fleet | Wins / ties / losses for Fleet |
| --- | ---: | ---: | ---: | ---: |
| Fleet | 34,248 | 0.86606 | — | — |
| ALNS-16 | 32,124 | 0.81199 | 6.66% | 228 / 12 / 16 |
| ALNS-64 | 32,107 | 0.81133 | 6.75% | 229 / 12 / 15 |

Throughput is averaged over mission-specific rates. The relative gain is 100 times the ratio of mean rates minus 100. Counts by release time use pooled completions. Late releases account for 2,058 of 2,124 and 2,060 of 2,141 additional deliveries. The planned two-comparison intervals for the relative gains are [4.57%, 8.91%] and [4.64%, 9.02%]. Their lower endpoints fall below 5%.

## Replay the simulations

The simulator, four urban grids and experiment code are included in this checkout. Install the dependencies in the active environment. The commands below use the [bundled simulator](simulator/) regardless of the current directory or any previous simulator environment setting. No other repository or data download is needed.

```sh
python -m pip install -r requirements.txt
python -B replay.py --structure
python -B replay.py --smoke
python -B replay.py --full --jobs 4
```

- `--structure` runs geometric, assignment and local score checks, including exhaustive enumeration on 2,000 synthetic configurations and 128 sampled urban configurations.
- `--smoke` runs all 34 configurations across one seed from each of A, B and C (97000201, 98000201 and 99000201). Initial JIT compilation can take time.
- `--full` rebuilds the 384 input records and runs every configuration. Set `--jobs` according to available CPU and memory. Start with one worker on a small machine.
- To include order-by-order replays and sequential timing repeats, run `python -B replay.py --full --with-audits --jobs 4` instead of the last command. It also compares regenerated service records to the archive. Timings depend on hardware, load and compilation state.

Each invocation writes to a fresh `replays/run-*/engine/results/` directory. The runner validates non-timing result fields including command digests. A mismatch stops the run. The offline analysis always reads the fixed archive under `data/`. All simulation workers use one numerical thread. The runner sets QUICK=1 and Q_VAC=1.

## Data and implementation guide

The unique flat-file key is `(seed, method)`. Each seed is `base + 100*c + j`, with bases 97000000, 98000000 and 99000000, operating condition c from 0 to 7 and replicate j from 0 to 15. The flat file includes deployment, map, demand, disturbances, fleet size n, duration h, releases, completions, throughput, priority sum, response sum, separation checks and violations. The raw records include pairing and command digests. Read a compressed JSONL file with Python's `gzip.open(path, "rt", encoding="utf-8")` and apply `json.loads` to each line.

| Location | Content |
| --- | --- |
| `data/round3_inputs.jsonl.gz` | Mission seeds, initial conditions, map identifiers and input hashes |
| `data/round3_{a,b}.jsonl.gz` | Fleet, ALNS and Budget64 on A and B |
| `data/external_{a,b}.jsonl.gz` | Four additional comparisons on the same A and B seeds |
| `data/round3_ablation.jsonl.gz` | Fleet and 11 assignment variants on C |
| `data/round3_literature.jsonl.gz` | Four repeated comparisons and three movement variants on C |
| `data/round3_cross.jsonl.gz` | Exploratory combination of FLocal and no_next, labelled FLocal+no_next in CSV |
| `data/orders/{A,B}{0..7}.jsonl.gz` | Order releases and assignment histories for Fleet and the two ALNS budgets, 16 missions per file. Join by seed and order key. Null completion times indicate unfinished orders. |
| `data/serial.json.gz` | Seven policies, eight A missions, 1,200 decision times in milliseconds per policy |
| `engine/round3.json` | Final plan with source hashes. Earlier development and unsuccessful attempts are excluded from the reported samples. The plan was internal. |
| `engine/src/reference_manifest.json` | Source revision and checksums. The replay uses the 39 entries under `experiments/simulator/`. The eight other historical tape entries are unused. |

The two ALNS configurations revise the current matching with 16 or 64 iterations. Both share the movement planner and quota. Flow and MCA replace assignment without the quota. PIBT and Hindrance replace local move preferences under the common separation rule. The test imposes no shared time limit.

| Method identifier | Interpretation |
| --- | --- |
| Fleet | Complete service-aware policy |
| ALNS, Budget64 | ALNS-16, ALNS-64 |
| flow, mca | Flow–Avg Waiting, marginal cost assignment |
| pibt, hindrance | Distance preference, hindrance tie-break |
| FLocal, FIndependent, FCurrent | Current trip and quota only, no competition from busy UAVs, no extra quota credit |
| FNow, FStatic, FRegion | No residual order value, pre-withdrawal prices, no regional balance |
| FTransfer, FDeadline, FGuard | Extra 16 ALNS iterations, no time or follow-up adjustment, current threshold only |
| FLaunch, FRenew | No joint initial pairing, one later trip on long spans |
| no_next, no_search, I | No next-step term, no refinement, individual progress score |

The simulation entry points are `engine/batch.py` and `engine/context_arms.py`. Assignment variants inherit from the dispatcher in `engine/city_policy.py`. See `engine/initial.py`, `engine/frontier.py` and `engine/recovery.py` for joint departures and matching values. Movement scoring and accelerated implementations are under `engine/paper_motion.py`, `engine/quick_motion.py` and `engine/src/`. Historical protocol files in the engine are retained for exact source verification. Use the root commands for the final batches.

The runner verifies all 35 simulator modules and four map inputs before each replay. See the [source and licence notes](simulator/README.md) for the input provenance. The original locked engine files retain their historical descriptions of external paths. The runner supplies the bundled path automatically.

## 中文复现说明

1. 推荐使用 Python 3.10.11。按上面的命令创建并激活虚拟环境。仅复核归档结果时，安装指定版本的 NumPy 和 SciPy，运行 `python -B analyse.py`。脚本会校验 384 个种子、4,352 条运行记录、逐单明细及独立计时，并复算主对照、分组和消融结果。
2. 查看逐种子数据可直接打开 [per_seed.csv](data/per_seed.csv)。用种子和方法名联合定位单条记录。A、B 各含 128 个种子，每个种子运行 7 种策略。C 含 128 个独立种子，每个种子运行 20 种配置。计时重复不计入上述总数。
3. 重跑仿真需安装 `requirements.txt` 的全部依赖，模拟器和四幅城市栅格均已随仓库提供，无需另行下载。依次运行 `python -B replay.py --structure`、`python -B replay.py --smoke` 和 `python -B replay.py --full --jobs 4`。如需同时重做逐单审计与串行计时，在完整复现命令中加入 `--with-audits`。
4. 新结果写入独立的 `replays/` 子目录。脚本逐项核对非计时字段。实际耗时会随硬件和系统负载变化。若校验失败，请检查仓库内模拟器文件的完整性、依赖版本及文件换行符，保留断言并查阅首次报错的种子与方法。