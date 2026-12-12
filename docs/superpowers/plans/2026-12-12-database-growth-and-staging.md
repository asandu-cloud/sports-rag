# Database growth and a staging site (D149)

**Status: plan only, waiting for the owner.** No code, no server change. Every figure below was read on 12 Dec from the
server, read-only: the two nightly copies opened with `immutable=1` at the lowest disk priority, never the live file.

## 1. What grows

`platform.db` on the server is 16.58 GB (12 Dec 23:49). The nightly copies were 15.92 GB (11 Dec 04:30) and 16.26 GB
(12 Dec 04:31).

- **Free pages play no part.** Both copies have 0 free pages out of about 4 million (`freelist_count` 0). A VACUUM
  would give back nothing today.
- **One table is almost all of it.** Between the two copies the file grew 335.6 MB, and `match_reads` grew 322.8 MB
  of that (96%, 616 new rows). The next biggest were `kb_refresh_queue` (+5 MB, 25,571 rows), `sync_runs` (+1.7 MB) and
  `player_feature_snapshots` (+1.6 MB). Nothing else grew by more than 1 MB.
- **`match_reads` is 8.2 GB of the 16.3 GB copy:** 11,108 stored versions of 1,336 matches. Most matches have 6–13
  versions, and some have up to 21. The worker writes a new version each time a match's inputs change (every 10
  minutes it looks). Each recent version is about 0.85 MB.
- **What a version holds:** 787 KB of the 850 KB is `canonical_results`, and 701 KB of that is the
  `decision_audit` block, one per market result (7 per read). It holds every bookmaker price and candidate the
  selector looked at. It is real data: fair prices, the reference price for publications, confidence labels, the
  calibration and disagreement studies, the research match view and the compiler all read it.
- **Pace:** 0.33–0.39 GB of new read JSON a day on 9–11 Dec (midweek European nights included). December so far is
  2.61 GB in 11.5 days. The pace rose after the move: the server doesn't sleep like the Mac did, so every match gets
  all its versions.
- **Not growing now, but will:** `published_recommendations` (1.6 GB) and `match_read_selections` (1.7 GB) have had
  no new rows since 18 Nov, the last Value pick (D142). When Value returns they add roughly 10 MB a day at the
  1–18 Nov pace.

**What still uses old versions.** On the 12 Dec copy, the versions some feature needs are:
- the board's two per match (D148);
- the owner dashboard's last read before kickoff;
- the first version, whose kickoff time the board uses;
- every version with a published pick (3,751).

Together that is 5,377 of 11,108 versions and 3.6 of 8.1 GB of JSON. The other 5,731 versions (4.5 GB) are read
only by studies and replays that look at how a read changed: the blocked-Value study, D99's "taken off before kickoff"
counts, and calibration over all versions.

## 2. When the disk runs short

The disk is 102.9 GB (decimal; 96 GiB in `df -h`): 64.3 GB is in use, 38.6 GB is free, and about 15.5 GB of that use
is everything that isn't `platform.db` or its copies.

The nightly copy (`platform_backup`) first deletes all but the newest older copy. It then refuses, with a Telegram
alert, if writing tonight's copy would leave under 15 GiB free. At its peak it therefore needs the live file,
yesterday's copy and tonight's copy at once: three times the database.

| | Copy refuses at 0.33 GB/day | at 0.40 GB/day |
|---|---|---|
| As today | 4 Jan | 31 Dec |
| Copies compressed (option A) | 6 Feb | 27 Jan |
| A, then reads compressed (option C), even with staging | about 10 months | about 10 months |

A correction to the first estimate: the disk does not fill in 5 weeks. When the copy refuses, it has already deleted
the older copy, so the live file still has room until it reaches about 64 GB, around April. The real risk is quieter:
from about New Year **no new nightly copy is made**, and the board, the jobs and the picks carry on normally. The
alert reaches the owner's chat.

## 3. Options

Sizes are as of 12 Dec.

| Option | Space it saves | What it needs |
|---|---|---|
| **A. Compress the nightly copies (zstd)** | About 31 GB at once: each copy goes from 16.3 GB to 0.96 GB (zstd -3, 36 s on 2 cores, measured on the 12 Dec copy). The refusal date moves out by about 5 weeks. | A small code change in `platform_backup` and `dev_copy`, plus a release. zstd is already on the server. No restart, no server change, no money. |
| **B. Keep one copy instead of two** | 16 GB during the day, nothing at the 04:30 peak (the new copy has to be checked before the old one goes). With A, two copies cost about 2 GB, so B adds nothing. | A one-line change. Not recommended. |
| **C. Store each read's JSON compressed (zlib)** | Reads go from 8.2 GB to about 0.7 GB (11.6×, measured on 40 recent reads), so the live file drops from 16.6 to about 9 GB. Growth falls from 0.35 to about 0.05 GB a day. Nothing is thrown away. | Code: one codec that reads both old and new rows, used by the repository and the roughly 15 places that read the column directly, with a test that blocks new direct reads. A one-off rewrite of existing rows, tried on a copy first and checked row by row. A swap of the file with the jobs paused for about 15–30 minutes, outside refresh hours, and a website restart. |
| **D. Slim old versions** (drop the audit block from versions nothing above needs, once the match has ended) | About 3.5 GB now, and about half of each day's growth after that. | Loses the data the blocked-Value study, D99-type counts and all-version calibration need. Rows can't be deleted: `match_read_selections` deletes on cascade and `supersedes_id` blocks it. Not recommended, because C saves more and loses nothing. |
| **E. A bigger disk** | Whatever is bought. | Money each month: OVH's next plan up or an extra disk, at the price on OVH's page. A server change. |
| **F. Copies off the server** | With A, only about 2 GB. | Safety rather than space. The Mac's `dev_copy` already fetches the newest copy. OVH Object Storage would cost a few cents a month and need a new key on the server. |

What each option changes for the board, the scorecard, the owner dashboard and the true close:

| | Board | Scorecard | Owner dashboard | True close |
|---|---|---|---|---|
| A, B, F | nothing | nothing | nothing | nothing (none of them read the copies; restoring a copy takes one decompress step, 1–2 min) |
| C | nothing visible; each read is decompressed (about 2 ms) | nothing (it doesn't read `match_reads`) | same numbers (its sync reads the column, so it goes through the codec) | nothing (it reads publications and OddsPapi) |
| D | nothing (its versions are kept) | nothing (published reads kept) | nothing (last-before-kickoff kept) | nothing; studies of withdrawn picks lose their history |
| E | nothing | nothing | nothing | nothing |

**Recommendation:** A now, since it is small and buys about 5 weeks at no cost. Then C before the end of January,
or before staging if staging comes first. That leaves E for when the data really outgrows the disk.

## 4. Staging sketch

A second website on the same server that mirrors the live one, for checking a release before it goes live.

- **Where:** its own checkout `/srv/spix-staging` on a `staging` branch, run by its own Unix user `spix-staging`. The
  live files are owned by `spix` and are not writable by others, so the system itself stops staging writing to
  them. Every local file the website writes is named from its own folder (`Index/…`, checked in `users.py`,
  `telegram_links.py`, `bet_tracker_store.py`, `live_feed.py`, `stats_questions/log.py`, `owner_dashboard/store.py`),
  so a separate checkout gets its own copies: accounts (`predictions.db`), the Research Assistant log
  (`Index/stats_questions/log.db`), `bet_tracker.db`, `telegram_bot.db` and `live_feed.db`.
- **The website:** `spix-staging-website.service`, uvicorn on port 8001, ufw open on `tailscale0` only, no Funnel,
  behind its own preview password. The engine switches are the same as production's.
- **Its database:** a copy rebuilt every night from the newest nightly copy, so it never opens the live file.
  `spix-staging-refresh` runs at 04:20:
  1. it stops the staging website and deletes the staging copy, so the 04:30 backup's peak doesn't grow;
  2. it waits for that night's copy (or uses the newest one if the backup refused);
  3. it decompresses the copy, runs `quick_check`, and starts the website again.

  Staging is down for about 04:20–05:00, and anything written into its `platform.db` resets each night.
- **Its `.env`, built from an allow-list, never a deny-list:** a small script copies only named, non-secret switches
  (the nine engine switches, `DOCUMENT_STORE`, the `SPIX_*` feature switches) from production's `.env`. It prints
  only names, never values. It then sets staging's own `DATABASE_URL`, a new `JWT_SECRET` and its own preview
  password. Everything else is left out. A start-up guard (`SPIX_ROLE=staging`) refuses to start when:
  - the database path is outside `/srv/spix-staging`;
  - any key, token or secret is set;
  - it runs from `/srv/spix`.
- **Nothing goes out, and the live budget isn't spent:**
  - the API-Football, OddsPapi, OpenAI, Stripe, Discord and Telegram keys and tokens are absent, and no job,
    bot, poller or tracker unit exists for staging;
  - `SPIX_LINEUPS` and `SPIX_LIVE_STATUS` are off on staging (feature switches, not engine switches). Line-ups
    show the record of past starts, and live minutes show stored values;
  - the Research Assistant answers "unavailable" unless the owner chooses to give staging an OpenAI key (a small
    cost per question);
  - Stripe webhooks can't reach it, since it's on Tailscale only.
- **Cookies:** browsers don't separate cookies by port. Opening staging at `http://100.71.152.16:8001` keeps its
  cookies apart from the live site's name. Its own `JWT_SECRET` means neither site accepts the other's sign-in.
- **Memory:** the live website uses about 1 GB (RSS) and peaked at 1.4 GB after D148. Staging is lightly used:
  about 0.5–1.5 GB. The server has about 10 GB available, plus 4 GB of swap. The two databases share the page cache,
  so heavy use of staging can make the live board's first loads slower.
- **Disk:** one more database (16.6 GB today, about 9 GB after C), its own venv (0.85 GB), and the website's other
  files (`documents.sqlite3`, `football_data.sqlite3`, `game_read_history.sqlite3`, the normalized JSON, `Output/`;
  about 2–3 GB).
- **A release:**
  1. Push the checked commit to staging (`git push origin <hash>:staging`).
  2. A second workflow (`deploy-staging.yml`) deploys it as `spix-staging`, with the same forced-command pattern
     and the same deploy key.
  3. Check staging: the board, `/best`, the Fixtures tab, the Research Area and the slip, on the latest night's data.
  4. Push **the same hash** to production (`git push origin <hash>:production`), as today.

  `deploy.sh` takes the folder, branch and services as settings, so one script serves both.
- **What staging can't show:** live minutes, Telegram messages, payments, line-ups, and anything that depends on the
  jobs' new writes during the day.

**Does the disk work come first? Yes, option A at least.** As things stand, the live file, two full copies and a
staging copy would take four times the database plus 15.5 GB. That's about 82 GB of 103 today, and the disk would
fill in the second half of December, which breaks the live writes. With A, staging leaves the copy's refusal date at
late January or early February, because the 04:20 step keeps the 04:30 peak as it is. With C as well, there is
room for about 10 months.

## 5. Build tasks, if approved

Each task gets a start commit and a done commit, and each is approved on its own.

1. **Compressed nightly copies (A).**
   - `platform_backup`: back up to `.partial`, run `quick_check`, then `zstd -3 -T2` into
     `platform-DATE.db.zst` and delete the partial. Keep the newest two, counting both `.db` and `.db.zst`. The
     free-space check counts the partial.
   - `dev_copy` fetches the `.zst` and decompresses it on the Mac.
   - The runbook's restore section gains the decompress step.
   - Tests: tonight's copy is compressed and checked before the older one goes; old `.db` copies age out; a failed
     check keeps the previous copy.
   - Needs a release only.
2. **Compressed read JSON (C).**
   - `read_json_codec`: zlib with a marker byte, and the decoder accepts plain JSON. The model column and every
     direct reader use it, and a guard test fails on any new direct read.
   - The rewrite script runs on a copy first, compares every decoded row with the original, then makes the slim
     file with `VACUUM INTO`.
   - The swap happens in a window the owner picks: jobs paused, website restart.
   - WAL mode, the fix for "database is locked", could be switched in the same window if the owner wants it.
3. **The staging `.env` builder and the start-up guard.**
4. **Staging units, the install option, the deploy settings and the second workflow** (`install.sh --staging` makes
   the user, the folder, the venv and the 8001 firewall rule).
5. **Runbook:** first setup by the owner (a server change: user, units, `.env`), the release steps and the staging
   checklist.
