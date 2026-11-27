# Data source

**Dataset:** Anonymised MOT tests and results: test result extracts
**Publisher:** Driver and Vehicle Standards Agency (DVSA)
**Dataset page:** https://www.data.gov.uk/dataset/c63fca52-ae4c-4b75-bab5-8b4735e1a4c9/anonymised-mot-tests-and-results
**Bulk files:** https://open.data.dvsa.gov.uk/mot-anonymised/index.html
**Licence:** Open Government Licence v3.0. *Contains public sector information licensed under the Open Government Licence v3.0.* https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/

**Source files** (all on `https://edh-dvsa-data-gov-uk-files-prod.s3.eu-west-1.amazonaws.com/`). The 2024 and 2025 zips hold 12 monthly CSVs stored uncompressed, so one month can be streamed with HTTP range requests. The 2023 zips hold one pipe-delimited CSV for the whole year, compressed with Deflate64, which Python's `zipfile` cannot read: they are downloaded whole and streamed through `unzip -p`.

| file | use | first downloaded |
|---|---|---|
| `dft_test_result_extracts_2025.zip` (4.8 GB; S3 Last-Modified 2026-06-19) | the tests we predict | 2026-11-13 (Jan), 2026-11-16 (all months) |
| `dft_test_result_extracts_2024.zip` | each sampled car's previous test | 2026-11-17 |
| `dft_test_item_extracts_2024.zip` | defects found at that previous test | 2026-11-17 |
| `lookup.zip`, `dft_mdr_*_extract.csv`, `dft_item_detail_extract.csv` | code meanings (outcomes, fuel types, defect details) | 2026-11-17 |
| `dft_item_group_extract.csv` | test-item hierarchy (item and section names for defects) | 2026-11-19 |
| `dft_test_result_2023.zip` (1.19 GB) | previous tests more than a year back (D11: fixed 2-year look-back) | 2026-11-21 |
| `dft_test_item_2023.zip` (0.46 GB) | defects found at those 2023 previous tests | 2026-11-21 |

**Documentation:** DVSA/DfT *MOT testing data user guide* v5.1, https://edh-dvsa-data-gov-uk-files-prod.s3.eu-west-1.amazonaws.com/mot-testing-data-user-guide-v5.1.odt (read 2026-11-21). It defines PRS, the `XX` postcode area and the 1971-01-01 first-use placeholder.

## Files in this repo
| file | contents |
|---|---|
| `data/raw/results_2025_MM_initial_cars.parquet` | each month of 2025: all initial car tests with a P/F/PRS outcome (82–109 MB each; **git-ignored**, rebuild below) |
| `data/processed/mot_2025_history.parquet` | previous-test history features for each sample test (12.2 MB), see below |
| `data/processed/mot_2025_prev_failure_reasons.csv` | failure-level items (F, P) at the sampled cars' previous tests (2023–2024), counted per defect code `rfr_id` (1,191 codes, 245,221 tests); decoded with the lookups below |
| `data/processed/mot_2025_sample.parquet` | **the analysis sample**: 1,000,000 tests, one per vehicle, stratified by month (26.7 MB). The notebook loads this file. |
| `data/app/app_sample_2025.parquet` | the app's data: 100,000 random rows (seed 42) of the cleaned, feature-engineered analysis sample, with each row's `split` (train/validation/test, the notebook's split); built by `scripts/make_app_data.py` |
| `data/app/cleaning_report.csv` | rows changed by each cleaning rule on the full sample (shown in the app) |
| `data/lookup/` | DVSA lookup tables, unchanged |

## Filter and label
- **Population:**
  - cars only (`test_class_id == 4`)
  - initial tests only (`test_type == "NT"`): retests are consequences of a fail, not new cases
  - definitive outcome only (`test_result ∈ {P, F, PRS}`): abandoned or aborted tests (ABR/ABA) are excluded
- **Label `fail`:** 1 if F (fail) or PRS (pass after rectification at the station: the car arrived with failure-level defects), else 0.

## 2025 in numbers
All initial car tests in 2025: **33,210,951**. Overall fail rate (F+PRS): **27.68%**.

| month | tests | fail rate | | month | tests | fail rate |
|---|---|---|---|---|---|---|
| 01 | 2,958,895 | 28.55% | | 07 | 2,784,824 | 27.82% |
| 02 | 2,732,847 | 28.01% | | 08 | 2,603,579 | 27.56% |
| 03 | 3,275,306 | 27.03% | | 09 | 3,238,347 | 26.95% |
| 04 | 2,439,456 | 27.93% | | 10 | 3,205,764 | 28.57% |
| 05 | 2,462,684 | 26.96% | | 11 | 2,712,247 | 28.32% |
| 06 | 2,640,210 | 26.88% | | 12 | 2,156,792 | 27.56% |

## The analysis sample (`scripts/make_sample.py`, seed 42)
1. **One test per vehicle: the earliest initial test of 2025.**
   - 31,707,812 distinct vehicles; 1,503,139 later repeat initial tests were dropped.
   - Why:
     - Rows stay independent: no car is counted twice.
     - The previous test of every sampled car lies before 2025, so history features never use 2025 results.
   - Effect: the sample fail rate is **28.09%**, against 27.68% for all tests. A second initial test in the same year usually follows a fail and a repair (like a retest), and mostly passes, so dropping it raises the fail rate. The gap is largest in October–December, when more cars have had an earlier 2025 test.
2. **1,000,000 tests stratified by month:** each month keeps its exact share of the 31.7M (largest-remainder rounding).
3. `completed_date` is dropped: it is recorded at the end of the test (leakage).

## Previous-test history (`scripts/build_history.py`)
Output: `data/processed/mot_2025_history.parquet` (12.2 MB), one row per sample `test_id`. Rebuilt 2026-11-21 with the 2023 extracts added (D11).

**Method.** For each sampled 2025 test, take the same vehicle's most recent initial car test (P/F/PRS) from 2023 or 2024 that is **strictly before** the 2025 test date and **at most 730 days** before it (`merge_asof`, backward, `allow_exact_matches=False`, `tolerance=730 days`). A same-day or later test is never used, and every test month gets the same 2-year look-back (both tested in `tests/test_history.py`). Then count that test's items from the 2023 and 2024 test-item extracts.

**2023 format.** One pipe-delimited file per year, with the same columns as 2024 except `completed_date`, which is absent (it is not used anyway). Vehicle IDs link across years: **85.3% of the sampled vehicles appear in the 2023 results.**

**Coverage.**
- 1,840,624 earlier initial tests were found for the sampled vehicles (891,317 of them in 2023).
- **935,305 of 1,000,000 sampled tests (93.5%) have a previous test**: 909,202 in 2024 and 26,103 in 2023 (cars that missed a year).
- The rest (64,695) are mostly first MOTs: 83.6% are cars under 4 years old.
- **Coverage is flat across test months: 92.4% to 94.9%.** The first build searched 2024 only, and coverage rose from 82.5% in January to about 93% later in the year, because a January test could look back about 12 months but a December test about 23. The fixed 2-year window removed that artefact (D11).
- 79 previous tests from 2023 have a blank mileage, so `miles_since_prev` is missing for them.

| feature | meaning |
|---|---|
| `has_prev_test` | 1 if a previous test exists in the 730 days before |
| `prev_result`, `prev_fail` | its outcome; `prev_fail` = F or PRS |
| `days_since_prev`, `miles_since_prev` | gap since it |
| `mileage_rollback` | 1 if the mileage went down |
| `prev_items_A/F/M/P` | number of items of each type at it |
| `prev_dangerous` | number of items with a dangerous mark |

**Item type codes.** These are not decoded in the lookup files, so they were checked against outcomes. The table shows the share of items by previous-test result (2023 and 2024 previous tests; the 2024-only build gave the same shares to within 0.001):

| result | A | F | M | P |
|---|---|---|---|---|
| P (pass) | 0.908 | 0 | 0.092 | 0 |
| F (fail) | 0.434 | 0.505 | 0.054 | 0.006 |
| PRS | 0.497 | 0 | 0.066 | 0.436 |

Passed tests carry only A and M items, failed tests carry F items, and PRS tests carry P items but no F items. So: **A** = advisory, **M** = minor defect, **F** = failure item, **P** = failure item rectified at the station.

**First look** (sample):
- Fail rate after a previous pass: **24.0%**
- after a previous PRS: **39.5%**
- after a previous fail: **44.0%**
- with no previous test in 2 years: **15.0%**

**Cleaning** (applied by `src/motfail/clean.py`; every rule and its count is in notebook section C.1):
- 374 tests (0.04%) come less than 30 days after the previous test, and 93% of those followed a fail. They are effectively retests across the year boundary, so they are dropped (the same reason as the one-test-per-vehicle rule).
- 992 tests show a mileage change of more than 100,000 miles (from −873,599 to +986,317): odometer errors. For 1,349 tests the previous reading was 0. In both cases `miles_since_prev` and `mileage_rollback` are set to missing (2,563 tests in all, counting invalid current readings too).

## Data-quality findings
- **Quote escaping.** DVSA escapes a quote inside a quoted field as `\"`, not the CSV-standard `""`. Example: the model `"STREETZONE 50 2T 12\""` in February 2025. A default CSV reader ends the field early and shifts the rest of the row into the wrong columns. We read with `escapechar="\\"`, tested with the real rows (`tests/test_sources.py`). January was unaffected: the same 2,958,895 rows before and after the fix.
- **Fuel codes.** `dft_mdr_fuel_type_extract.csv` confirms `ED` = Electric Diesel (a diesel hybrid) and `HY` = Hybrid Electric (Clean).
- **Fuel names instead of codes.** 11,818 sample rows hold the name (`ELECTRIC`, `HYBRID ELECTRIC (CLEAN)`) instead of the code; cleaning maps them back with the lookup.
- **Placeholders** meaning "not known": make `UNCLASSIFIED`/`UNKNOWN UNKNOWN`, model `UNCLASSIFIED`/`-`/`.`, colour `NOT STATED`, and first-use date 1971-01-01 (DVLA's date for an unknown date of manufacture: *MOT testing data user guide* v5.1). Cleaning sets them to missing.
- **Postcode area `XX` is not a placeholder:** the user guide says it merges regions with fewer than 5 active test stations, so the station cannot be identified. It is kept as a level.
- **Impossible values:** mileage 0 (1,785) or over 500,000 (79, e.g. 999,999); engine size under 50 cc (50, incl. 30 at 0) or over 10,000 cc (13, e.g. 55,000); one car first used the day after its test. Cleaning sets them to missing. Engine sizes from 8,100 to 9,603 cc are plausibly real (Dodge SRT-10, US motorhomes) and are kept.

## Rebuild
```bash
for m in $(seq 1 12); do uv run python scripts/build_dataset.py --year 2025 --month $m; done   # about 2 min a month
uv run python scripts/make_sample.py --year 2025                                               # about 35 s, about 2.5 GB RAM
uv run python scripts/build_history.py --year 2025                                             # about 45 min plus the 1.65 GB 2023 download, about 1 GB RAM; resumes from data/raw/history/
uv run python scripts/make_app_data.py                                                         # about 10 s
```
`build_dataset.py` skips months already built (`--force` rebuilds). Downloads use 8 MB HTTP range requests, 4 in flight, each retried up to 5 times; a single long stream was throttled by S3 to about 170 KB/s.
