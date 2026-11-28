# Run summary: scmpra-v2-disk (2026-11-28)

In-place rewrite of 12 primary `.scmpra` objects under
`/nfs/roberts/project/pi_skr2/shared/` from legacy to canonical column names
(schema version 2), followed by verification. Per-object row counts and MPRA
UMI totals are in `migration_report.json`; raw accounting is in
`run_stats_20261128_173551.txt`.

## Jobs

All on partition `priority`, account `prio_skr2`, 8 CPUs, 1 node. Times are
America/New_York. CPU utilization is the job average (CPU time / (8 cores x
wall time), from jobstats); a per-interval maximum is not recorded. Peak RSS is
sacct MaxRSS of the batch step.

| Job | Purpose | State | Start | End | Elapsed | Node | CPU model | Memory requested (GiB) | Peak RSS (GiB) | CPU utilization, avg (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| 34983651 | migrate, whole-part rewrite | OUT_OF_MEMORY | 17:35:53 | 17:37:50 | 00:01:57 | a1132u05n03 | Xeon 8562Y+ (emeraldrapids) | 64 | 64.0 | 31.6 |
| 34984254 | migrate, row-group streaming, then verify | FAILED (in verify) | 17:54:11 | 18:15:52 | 00:21:41 | a1132u11n01 | Xeon 8562Y+ (emeraldrapids) | 256 | 46.6 | 66.5 |
| 34986612 | verify only | COMPLETED | 18:17:32 | 18:19:00 | 00:01:28 | a1114u02n01 | EPYC 9575F (turin) | 64 | 8.5 | 6.7 |

## What happened

- **34983651** rewrote 12 objects (takeshi and the 11 shendure, seelig and cohen
  training tables) and 96 of 229 parts of
  `cohen/retina_single_counting_u6.scmpra`, then ran out of memory. Parts of
  that object range from 12 to 124,523,910 rows (median 1,327,728), and each
  part was loaded whole into pandas.
- **34984254** used the row-group streaming rewrite, finished the remaining
  133 Cohen parts, and passed the reload check (1,493,337,547 rows,
  3,597,480 MPRA UMIs). The rewrite phase peaked near 17 GiB; the reload of the
  full Cohen object through `scMPRA_data.from_parquet`, two partitions at a
  time, set the 46.6 GiB peak. Verification then failed on `takeshi_obs_nb`:
  the `takeshi_*` orthos store a pickled Dask graph that reads
  `takeshi_scmpra_umiwise.scmpra` part files by the legacy column names.
- The takeshi object was restored byte-for-byte from the pre-migration backup
  (sha256 verified) and removed from the migration targets.
- **34986612** verified the final state: only data parts and `members.json`
  changed inside the 12 objects, 6,809 sibling ortho files are unchanged in
  size and mtime, the takeshi object is identical to its backup, all 11 ortho
  training tables equal the tables in the published HuggingFace archives, and
  five orthos load and yield Bounds (three with embedded tables, two that read
  legacy-named sources: `takeshi_obs_nb`, `cohen_obs_nb_phantom_20260401`).

## Resource notes

- The streaming rewrite needs about 2 GiB per worker. The memory driver is the
  package reload of the Cohen object, where Dask maps one partition per part
  file. The 46.6 GiB peak with two partitions at a time suggests a 64 GiB
  request would suffice, but that was not tested.
