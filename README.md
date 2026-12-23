# Anticipating competition for follow-on orders in urban drone delivery

This repository contains the simulation code, synthetic mission records and statistical analyses for the study. The model coordinates drones that can accept orders now with drones that will become available after delivery. A provisional order can be assigned to at most one returning drone. Only current assignments are implemented.

[Primary comparisons](results/table2_backlog.csv) · [Fleet performance](results/table3_fleet.csv) · [Long delays](results/table4_delays.csv) · [Experimental protocols](replication/panels.json) · [Mission records](replication/evidence.zip)

## Reproduce the reported results

Run the following commands from the repository root in a clean Python environment with assertions enabled. The statistical analysis requires only NumPy. The full environment for simulation and plotting is listed in [requirements.txt](requirements.txt).

```sh
python -m pip install numpy==2.2.6
python reproduce_trc.py
```

The command checks the archive and its individual files against the [SHA-256 manifest](replication/manifest.json), recomputes all 21 primary comparisons and 416 paired outcomes, and checks the numerical results against the archived estimates. It writes new files to `trc_runs/statistics/`. The published [results](results/) remain unchanged.

## Read the evidence

| Paper | Data and code | Interpretation |
| --- | --- | --- |
| Table 1 and experimental design | [Panels](replication/panels.json), [input generation](trc/scenarios.py), [transfer layouts](mechanism_review/external.py) | Four core networks and three transfer networks |
| Table 2 | [21 planned contrasts](results/table2_backlog.csv) | Original and corrected mean backlog differences, adjusted intervals and win/tie/loss counts |
| Tables 3 and 4 | [Fleet](results/table3_fleet.csv), [delays](results/table4_delays.csv) | Delivery performance and the stages of orders still unfinished after more than 540 steps |
| Figure 3 | [Decision counts](results/r01_decisions.csv), [network estimates](results/figure3_competition.csv), [plot](results/Competition.svg) | Competition with one idle drone and at least two forecast returns |
| Figure 4 | [Priority effects](results/figure4_priority.csv), [plot](results/Priority.svg) | Changes in completion rates and restricted response times |
| Figure 5 | [Transfer estimates](results/figure5_transfer.csv), [plot](results/Transfer.svg) | Eight demand and fleet conditions on M4–M6 |
| Further analyses | [Pricing and movement](results/pricing_and_movement.csv), [long horizons](results/long_horizon.csv), [station access](results/station_access.csv) | Exploratory contrasts, including intervals that cross zero |
| Verification | [Integer audit](results/integer_audit.csv), [separation](results/safety.csv), [serial timing](results/serial_timing.csv), [flow replay](results/flow_check.csv) | Rounding sensitivity, separation across move/hover outcomes and archived timing measurements |

In R01, the two cost specifications share the same 64 paired blocks. The distinct-order rule changed 10,727 of 45,888 eligible decisions. Mean backlog fell by 0.985 orders under marginal pricing and 0.683 under empirical credits. In the exploratory T02 comparison with a common motion controller, the reductions were 5.73% against ALNS-64 and 8.66% against current-trip assignment. The joint service policy left 401 orders older than 540 steps at closing, compared with 42 under joint pickup-time assignment.

### Experimental units

| Panel | Question | Inputs | Policy runs |
| --- | --- | ---: | ---: |
| C01 | Preliminary dispatcher, three primary comparisons with individual forecasts | 128 | 1,024 |
| T01 | Marginal prices, forecast weights and alternatives | 128 | 4,864 |
| T02 | Empirical service credits and common motion control | 128 | 2,048 |
| P1Q | Joint pickup-time comparator on the same T02 inputs | shared | 128 |
| R01 | Distinct follow-on orders at eligible decisions | 128 | 1,024 |
| W01 | Policy changes after 180 common steps | 128 | 1,024 |
| X02 | Transfer to M4–M6 | 144 | 576 |
| L02 | Extended operation over 2,160 steps | 32 | 128 |
| S02 | Berth capacity and handling time | 32 | 128 |

The eight panels contain 848 input records and 10,944 policy runs including P1Q. The five primary studies use separate inputs. Within each primary study, the two loads are averaged within each network and replication before stratified resampling. The 20,000 bootstrap draws use seed 20261222. Positive backlog differences favour the focal policy. The primary intervals use the planned family sizes of 3, 6, 6, 2 and 4 for C01, T01, T02, R01 and W01. Transfer, service and controller comparisons use ordinary 95% intervals.

The [rounding audit](results/integer_audit.csv) covers the 17,676 runs across 22 panels reported in Section 5.4. These are overlapping audit counts. They must not be added to the study sample. Integer rounding changed assignments in 225 flagged missions, flight commands in 224 and mean backlog in 178. The separate [flow check](results/flow_check.csv) compares 174 small-fleet replays with the enumerative solver.

## Replay the simulator and run the theory checks

The reference simulation environment uses CPython 3.10.11. Input checks include a digest of compressed data and can depend on the Python and zlib versions. Use a fresh virtual environment and run the commands below without `-O`.

```sh
python -m pip install -r requirements.txt
python reproduce_trc.py --check-inputs
python reproduce_trc.py --theory
python reproduce_trc.py --replay R01 M0_0_1.00 TravelRival@Chain
python reproduce_trc.py --replay T02 M0_0_1.00 SlotWide@Chain
python reproduce_trc.py --replay T02 M0_0_1.00 PickupJoint@Chain
python replication/plot_results.py
```

A replay takes a panel, input ID and policy. It regenerates the random streams, executes the policy and checks the command digest and recorded outcomes. The default uses integer quotas. Add `--original` to replay a pre-correction mission. For example, compare `T02 M1_1_1.20 Budget64@Chain` with and without this flag. Add `--compact` to use the flow implementation when there are no forecast rows. A full panel can be replayed with `python reproduce_trc.py --panel R01`. This runs all policy/input pairs sequentially and can take hours. Timings in the paper come from the archived serial measurements on an Intel Core i5-14600KF.

The theory command checks feasible-set projection, the three terms of the omitted cost, the planning-cost bound and the proportional-quota corollary. The plotting command writes editable SVG and PDF versions of Figures 3–5 to `trc_runs/figures/`. Times New Roman is preferred when installed.

## Implementation and archive

- [Assignment and quotas](mechanism_review/capacity.py), [independent valuation](mechanism_review/cohort.py), [price and credit specifications](mechanism_review/finalpolicy.py), [integer correction and joint pickup-time baseline](revision/policy.py).
- [Restricted competition rule](mechanism_review/rival.py), [common-history policies](mechanism_review/crossover.py), [simultaneous-release solver](mechanism_review/compact.py).
- [Motion and simulation](trc/engine.py), [through-pickup movement](mechanism_review/integrate.py), [event verification](mechanism_review/verify.py), [continuous separation](trc/verify.py). The [simulator inputs and licence](simulator/README.md) accompany the pinned dependency.
- [Paired estimator](replication/verify_results.py) and [table reconstruction](replication/paper.py). The archive contains `seeds/`, per-run corrected results in `evidence/results/Q1_*.csv`, the T02 comparator in `P1Q.csv`, original backlog and command digests in `evidence/original.csv`, decision and service-stage records, timing observations and reference tables. Match records by panel, input ID and policy. Runs in different panels can share the same short input ID.
