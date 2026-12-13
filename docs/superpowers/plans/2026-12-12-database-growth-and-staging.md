# Database growth and a staging site (D149)

**Status: approved by the owner on 13 Dec for task 1 (A) and the staging tasks 3–6, with task 7 (versions and
rollback, the owner's request). Task 2 (C) approved on 13 Dec evening: code only; built 13 Dec. Its release, the
rehearsal and the swap window (deploy/README.md, section 10) are booked with the owner separately.** Every figure below was read on 12 Dec from the
server, read-only: the two nightly copies opened with `immutable=1` at the lowest disk priority, never the live file.

## Progress

Built in this order: 1, 7, 4, 3, 5, 6. Each task has a start commit (`Start D149 task N: …`) and a done commit
(`Done D149 task N: … (<tests>, D149)`), so `git log --grep "D149 task"` lists the build and any task can be undone
alone with `git revert <its done commit>`. The owner is asked, through the orchestrator, before each release
(production, and staging once it exists), the one-off chmod on the server and the first staging setup.

| Task | What | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | Compressed nightly copies (A) | Done | 19f8bcd, e164df7 | 20 in `test_platform_backup.py`; suite 3,624 passed, 4 skipped |
| 7 | Release tags and `rollback.sh` | Done | 1163c30, 333d393 | 8 in `test_rollback_script.py`, 2 in `test_deploy_files.py`; suite 3,634 passed, 4 skipped |
| 4 | Close the live side to other users | Done (code; the one-off chmod waits for the owner) | ee9314a, 463e37b | 3 in `test_deploy_files.py`; suite 3,646 passed, 4 skipped |
| 3 | Staging `.env` builder and start-up guard | Done | d91164e, 96ec212 | 26 in `test_staging_env.py`; suite 3,672 passed, 4 skipped |
| 5 | Staging units, install option, deploy settings, second workflow | Done | d720100, 3e53f7f | 11 in `test_staging_refresh.py`, 8 in `test_staging_deploy_files.py`, 1 in `test_deploy_script.py`; suite 3,692 passed, 4 skipped |
| 6 | Runbook, and one rehearsed rollback on staging | Done (runbook; the rehearsal runs on the server after the first setup) | c4715c8, done in the next commit | 1 in `test_staging_deploy_files.py`; suite 3,724 passed, 5 skipped |
| 2 | Compressed read JSON (C) | Done (code; release, rehearsal and window wait for the owner) | 000c89d, done in the next commit | 7 in `test_read_json_codec.py`, 7 in `test_compress_reads.py`; suite 3,739 passed, 5 skipped; golden unchanged across 54 fixtures |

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
| Copies compressed (option A), alert line following the database size | 16 Jan | 10 Jan |
| A, then reads compressed (option C), with staging | 8 months or more | 8 months or more |

With A, the alert line becomes the larger of 15 GiB and the database size plus 2 GiB (orchestrator's review, 13 Dec),
so there is always room to unpack a copy for a restore. That costs A about three weeks against a fixed 15 GiB line (it
would have reached 27 Jan–6 Feb), and it is why C is needed by early January.

A correction to the first estimate: the disk does not fill in 5 weeks. When the copy refuses, it has already deleted
the older copy, so the live file still has room until it reaches about 64 GB, around April. The real risk is quieter:
from about New Year **no new nightly copy is made**, and the board, the jobs and the picks carry on normally. The
alert reaches the owner's chat.

## 3. Options

Sizes are as of 12 Dec.

| Option | Space it saves | What it needs |
|---|---|---|
| **A. Compress the nightly copies (zstd)** | About 31 GB at once: each copy goes from 16.3 GB to 0.96 GB (zstd -3, 36 s on 2 cores, measured on the 12 Dec copy). Tonight's partial still needs full size at 04:30, and the alert line keeps room for a restore, so the refusal date moves out by about 2 weeks, to 10–16 Jan. | A small code change in `platform_backup` and `dev_copy`, plus a release. zstd is already on the server. No restart, no server change, no money. |
| **B. Keep one copy instead of two** | 16 GB during the day, nothing at the 04:30 peak (the new copy has to be checked before the old one goes). With A, two copies cost about 2 GB, so B adds nothing. | A one-line change. Not recommended. |
| **C. Store each read's JSON compressed (zlib)** | Reads go from 8.2 GB to about 0.7 GB (11.6×, measured on 40 recent reads), so the live file drops from 16.6 to about 9 GB. Growth falls from 0.35 to about 0.05 GB a day. Nothing is thrown away. | Code: one codec that reads both old and new rows, used by the model path (model, repository, service) and the 10 files that read the raw column (listed in task 2), with a test that blocks new direct reads. A one-off rewrite of existing rows, tried on a copy first and checked row by row. A swap of the file with the jobs paused for about 15–30 minutes, outside refresh hours, and a website restart. |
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

**Recommendation:** A now, since it is small, frees about 31 GB and costs nothing. Then C by early January (before
about 10 Jan), and in any case before staging. That leaves E for when the data really outgrows the disk.

## 4. Staging sketch

A second website on the same server that mirrors the live one, for checking a release before it goes live.

- **Where:** its own checkout `/srv/spix-staging` on a `staging` branch, run by its own Unix user `spix-staging`. The
  live files are owned by `spix` and are not writable by others, so the system already stops staging writing to
  them. Reading is a different matter: today `/srv/spix`, `Index/` and `platform.db` are readable by every user, so
  the live side is closed first (task 4's prerequisite, below). Every local file the website writes is named from its own folder (`Index/…`, checked in `users.py`,
  `telegram_links.py`, `bet_tracker_store.py`, `live_feed.py`, `stats_questions/log.py`, `owner_dashboard/store.py`),
  so a separate checkout gets its own copies of the Research Assistant log (`Index/stats_questions/log.db`),
  `bet_tracker.db`, `telegram_bot.db`, `live_feed.db` and `predictions.db` (users.py still creates that file; it starts
  empty, and production's is never copied).
- **Member accounts live in `platform.db`, not `predictions.db`** (orchestrator's review, 13 Dec).
  - `PLATFORM_ENABLED` is set (checked set/not-set only), so `users.py` sends accounts through `UserRepository` into
    `platform.db`.
  - The 12 Dec copy has `app_users` 5, `app_subscription_events` 0, `app_referrals` 0, `trial_users` 2,
    `trial_parlays` 16 and `parlay_sessions` 45 (counts only, no rows read). Cyber confirmed these six are the
    member-linked tables:
    - `app_users`: email, password hash, Stripe ids;
    - `app_subscription_events`: Stripe event bodies;
    - `app_referrals`;
    - `trial_users`, `trial_parlays` and `parlay_sessions`: Discord ids and thread ids.
  - Not member-linked: `predictions`, `match_read_deliveries` (surface and external reference only),
    `raw_payload_archive`, `live_*` and `kb_*`. Sign-in states and one-time codes are kept in memory only.
  - **The choice:**
    - (a) copy `PLATFORM_ENABLED` and keep real members on staging: rejected. Members' emails, password hashes and
      Stripe ids would sit in less-reviewed code, and real members could sign in there;
    - (b) leave it out: rejected, because staging would then run a different account path from production;
    - (c) **recommended, agreed with cyber:** keep `PLATFORM_ENABLED` and scrub the six tables in each night's
      rebuild. The owner's test accounts made on staging survive the night.
- **The website:** `spix-staging-website.service`, uvicorn on port 8001, ufw open on `tailscale0` only, no Funnel,
  behind its own preview password. The engine switches are the same as production's.
- **Its database:** a copy rebuilt every night from the newest nightly copy, so it never opens the live file.
  `spix-staging-refresh` runs at 04:20 as root, in a work folder only root can open (700). Staging never holds an
  unscrubbed byte:
  1. Stop the staging website. Save its test accounts: the `app_users` rows of the old staging copy go to
     `/srv/spix-staging/Index/staging_accounts.json` (600, owned by `spix-staging`). Only a count is logged. Then
     delete the old staging copy, so the 04:30 backup's peak doesn't grow.
  2. Wait for that night's copy, or use the newest one if the backup refused.
  3. Decompress it into the work folder and run `quick_check`.
  4. Scrub, on one connection: `PRAGMA secure_delete=ON`, so deleted rows are overwritten rather than left on free
     pages. Empty the six member tables, then put back only the saved `app_users` rows. Subscription events and
     referrals stay empty. The copy is in rollback-journal mode; if C switches it to WAL, add
     `PRAGMA wal_checkpoint(TRUNCATE)`.
  5. Check that each of the six tables holds exactly what the file restores, and stop with an alert if not.
  6. Only then hand the file to `spix-staging`, move it into place and start the website.

  Staging is down for about 04:20–05:00. Anything else written into its `platform.db` resets each night.
- **Its `.env`, built from an allow-list, never a deny-list:** a small script copies only named, non-secret switches
  (the nine engine switches, `DOCUMENT_STORE`, `PLATFORM_ENABLED`, and the `SPIX_*` feature switches except tokens
  and passwords) from production's `.env`. It prints only names, never values. It then sets staging's own
  `DATABASE_URL`, a new `JWT_SECRET`, its own preview password and `SPIX_PREVIEW_COOKIE=spix_preview_staging` (see
  Cookies). Everything else is left out. A start-up guard (`SPIX_ROLE=staging`) refuses to start when:
  - the database path is outside `/srv/spix-staging`;
  - any key, token or secret is set;
  - it runs from `/srv/spix`;
  - `app_users` holds any row that isn't in `staging_accounts.json`.
- **Nothing goes out, and the live budget isn't spent:**
  - the API-Football, OddsPapi, OpenAI, Stripe, Discord and Telegram keys and tokens are absent, and no job,
    bot, poller or tracker unit exists for staging;
  - `SPIX_LINEUPS` and `SPIX_LIVE_STATUS` are off on staging (feature switches, not engine switches). Line-ups
    show the record of past starts, and live minutes show stored values;
  - the Research Assistant answers "unavailable" unless the owner chooses to give staging an OpenAI key (a small
    cost per question);
  - Stripe webhooks can't reach it, since it's on Tailscale only.
- **Cookies:**
  - The sign-in token sits in `localStorage`, which is per origin (scheme, host and port), so the two sites never share
    it. Staging's own `JWT_SECRET` means a production token wouldn't validate there anyway.
  - The only cookie is the preview password's `spix_preview`. Cookies are per host, not per port, so
    `spix-server:8000` and `spix-server:8001` would share it, and entering one site's password would sign you out of
    the other each time.
  - Cyber will add a `SPIX_PREVIEW_COOKIE` setting (default `spix_preview`, so production is unchanged), with
    staging set to `spix_preview_staging`. It goes in on cyber's branch before staging goes live. Staging can then
    be reached by any name.
  - The owner dashboard on `100.71.152.16:8300` sets no cookies and reads none, so sharing a host with it doesn't
    matter.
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
10–16 Jan, the same as A alone, because the 04:20 step keeps the 04:30 peak as it is. With C as well, there is room
for 8 months or more.

## 5. Build tasks, if approved

Each task gets a start commit and a done commit, and each is approved on its own.

1. **Compressed nightly copies (A).**
   - `platform_backup`:
     1. back up to `.partial` and run `quick_check`;
     2. run `zstd -3 -T2` into `platform-DATE.db.zst.partial`;
     3. **test the compressed file with `zstd -t`**: if it fails, delete it and keep the older copy, with an alert;
     4. rename it into place and delete the uncompressed partial.

     Keep the newest two, counting both `.db` and `.db.zst`. The older copy goes only after tonight's has passed
     both checks.
   - The alert line follows the database size: refuse when the free space, with the partial written, would be under
     the larger of 15 GiB and the database size plus 2 GiB. A restore therefore always has room to unpack.
   - New copies are 600, so other server users can't read members' rows (cyber). The Mac's fetch reads them as
     `spix` (`--rsync-path="sudo -n -u spix rsync"`, which the ubuntu user already may do).
   - `dev_copy` fetches the whole `.zst` (about 1 GB; the block-level rsync no longer helps) and unpacks it beside
     the old copy. Before fetching, it checks that the Mac has room for the `.zst`, the unpacked copy and its 5 GB
     margin, and refuses cleanly if not. That is about 24 GiB free today, shrinking about 0.35 GB a day until C. It
     calls zstd by full path (`/opt/homebrew/bin/zstd`, v1.6.0; not on launchd's PATH), or finds it with `shutil.which`
     over that folder.
   - The runbook's restore section gains the decompress step.
   - Tests:
     - tonight's copy is compressed and passes both checks before the older one goes;
     - a failed `zstd -t` keeps the older copy and alerts;
     - old `.db` copies age out;
     - the alert line follows the size;
     - the file mode is 600;
     - `dev_copy` refuses when the Mac lacks room.
   - Needs a release only.
2. **Compressed read JSON (C).**
   - `read_json_codec`: zlib with a marker byte, and the decoder accepts plain JSON.
   - `read_json` appears in 43 non-test files under `Scripts`. Most are unrelated: pandas' `pd.read_json` in the
     league scripts, the benchmark helper `artifacts.read_json` and the phase-4 tools that use it, `graph/build_graph.py`
     and `00_normalize_to_docs.py`. None uses SQLite's JSON functions on the column (orchestrator, checked). The ones
     that touch the `match_reads` column:
     - through the model: `models/match_reads.py` (the column; it becomes a type that encodes on write and decodes on
       read), `repositories/match_reads.py` (reads `read.read_json`), `services/match_reads.py` (writes the payload),
       and the migration `alembic/versions/0007_match_reads.py` (schema only; no change);
     - raw values from SQL, which must call the codec: `data_platform/calibration_data.py`,
       `data_platform/disagreement.py`, `data_platform/m1_gate.py`, `ops/blocked_value_study.py`,
       `ops/calibration_study.py`, `ops/owner_dashboard/sync.py`, `ops/phase6_shadow.py`,
       `ops/prediction_baseline.py`, `ops/stage1_replay.py` and `ops/stage4_replay.py`.
   - The guard test's scope: any non-test file whose SQL selects `read_json` from `match_reads`, or that parses a
     `["read_json"]` value, must import the codec. The unrelated files above are named in the test as exceptions.
   - The rewrite script runs on a copy first, compares every decoded row with the original, then makes the slim
     file with `VACUUM INTO`.
   - The swap happens in a window the owner picks: jobs paused, website restart.
   - WAL mode, the fix for "database is locked", could be switched in the same window if the owner wants it.
   - **As built (13 Dec):**
     - Writing packed reads sits behind `SPIX_READ_JSON_STORE=zlib`, off by default. The release only teaches the
       readers both forms, so it can be reverted until the window. The window turns the switch on. Staging copies it.
     - The column type `ReadJSON` lives in `models/json_type.py`. On PostgreSQL it stays JSONB, untouched. The codec is
       standard library only. `latest_read_rows` hands on JSON text, so its five callers need no change.
     - `compress_reads` packs (or `--unpack`s) a copy and checks every row before naming the slim file.
       `--newest N` shows the form of the newest reads, inside the refresh gate.
     - On 300 synthetic reads the ratio was 11.7×, at about 11 seconds a GB on the Mac.
     - The runbook is `deploy/README.md` section 10: release, rehearsal on last night's copy, the window, and going
       back. The pre-swap file is kept until the owner confirms. Going back after the jobs have run means
       unpacking, not swapping.
     - WAL: recommended in a window of its own, at least a day later, so each change can be judged alone (section 10).
3. **The staging `.env` builder and the start-up guard**, including the `app_users` check. It needs cyber's
   `SPIX_PREVIEW_COOKIE` merged first.
4. **First, close the live side to other users (agreed with cyber, 13 Dec).** Today `/srv/spix`, `Index/`,
   `Index/logs` and `Output/` are 755, `platform.db` is 644, `.venv` is 775 and `.env` is already 600 (metadata only,
   13 Dec). A `spix-staging` user could therefore read the live database, its `-journal`, the old copies and the code.
   - **One-off, run as `spix`. This is a server change and needs the owner's OK:**
     - `chmod 750 /srv/spix`, which on its own shuts every other user out of everything below it;
     - as a second layer: `Index/` 750, `platform.db` 640, the existing copies 600, and `.venv` 755.
     SQLite gives `-journal`, `-wal` and `-shm` files the database file's mode, so 640 covers them.
   - **New files stay closed:**
     - `UMask=0027` in every `spix-*` unit;
     - `umask 027` near the top of `deploy.sh`, which runs as the SSH forced command, so the units' setting doesn't
       reach it;
     - `platform_backup` sets its copies to 600 explicitly (task 1).
   - **`install.sh` must not undo it.** It runs `install -d … -m 755` on `$APP` (line 130) and on `Index Index/logs`
     (line 194), and `install -d` resets the mode of a folder that already exists. Both become 750, and a test fails
     if any `install -d` in `install.sh` gives `/srv/spix` or `Index` a mode others can read.
   - **The group:** 750 rather than 700 keeps the `spix` group, which has no members today and leaves room for a
     read-only ops group later. `spix-staging` is never added to it.
   - **The staging start-up guard also refuses to start** if `spix-staging`:
     - can open `/srv/spix/Index/platform.db`;
     - can stat anything inside `/srv/spix`;
     - has `spix` among its groups (`id -nG`).
   - **Nothing that runs today breaks:**
     - our reads go through `sudo -u spix`;
     - the deploy runs as `spix`;
     - logrotate runs as root;
     - the Mac's `dev_copy` reads through `--rsync-path="sudo -n -u spix rsync"`;
     - the owner still edits `.env` with `sudo -u spix nano`.
5. **Staging units, the install option, the deploy settings and the second workflow.**
   - `install.sh --staging` makes the user, the folder, the venv, the root-only 700 work folder and the 8001 firewall
     rule.
   - `spix-staging-refresh` covers the save, the scrub, the count check and the hand-over, with tests run on a small
     database.
6. **Runbook:**
   - first setup by the owner, a server change: the chmod from task 4, then the user, the units and the `.env`;
   - the release steps;
   - the staging checklist;
   - the rollback rehearsal on staging (section 6, point 4).
7. **Release tags and `rollback.sh`** (section 6, points 1 and 2).
   - `deploy.yml` gains a second job, `tag`, that runs only after the deploy job succeeds. It alone has
     `contents: write`; the deploy job keeps `contents: read`. It uses no third-party action: it makes an annotated
     tag `prod-YYYY-MM-DD-HHMM` (UTC) on the deployed commit through GitHub's REST API with the run's own token.
   - `deploy/rollback.sh <tag>`, run on `main` in the Mac's main folder: refuses unless the tag exists and is a
     `prod-…` or `staging-…` tag, the branch is `main`, the tree is clean, and `origin/production` is an ancestor of
     `HEAD` (so the new commit fast-forwards on the server). It makes one commit whose tree is the tag's tree, with
     `HEAD` as its parent, checks `git diff --quiet <tag> HEAD`, and prints the two push commands. It pushes nothing.
   - Tests: the workflow's shape (the tag job needs the deploy job, has write rights, uses no action, names the tag
     in UTC); `rollback.sh` on a throwaway repo with a bare origin (the tree matches the tag, the parent is the old
     `HEAD`, a new commit fast-forwards `production`, and each refusal leaves `HEAD` where it was).

## 6. Versions and rollback

The owner asked for good version control and a clear way back if something breaks (13 Dec).

1. **Release tags.** Every release that ran gets an annotated tag in UTC: `prod-YYYY-MM-DD-HHMM` for production,
   `staging-YYYY-MM-DD-HHMM` for staging. The four past releases are tagged by hand (orchestrator, 13 Dec):
   `prod-2026-12-07-1931` (114aad3), `prod-2026-12-07-1957` (11e0067), `prod-2026-12-07-2030` (e84afc0) and
   `prod-2026-12-10-2233` (f5db43c). From task 7 on, the workflow makes the tag once the deploy succeeds, so a tag
   always means "this ran". If the repository's settings refuse the workflow's token the right to make tags, the tag
   job fails while the deploy stays green, and the orchestrator tags by hand instead.
2. **Two ways back.** `deploy.sh` only fast-forwards, so pushing an older hash to `production` fails. Going back is
   always a new commit:
   - (a) **normal:** `git revert -m 1 <merge>` on `main`, the usual checks, then a release;
   - (b) **emergency:** `bash deploy/rollback.sh <prod tag>` on `main` in the Mac's main folder. Its one commit has
     exactly the tree of a version that already ran, so it needs no new checks, only the owner's OK to push. It also
     takes `main` back to that tree: work merged after the tag comes back later with `git revert <rollback commit>`.
3. **An undo for each step that touches data or the server,** written into the runbook by the task that adds the
   step:
   - **A (task 1):** the older copy is deleted only after tonight's compressed copy has passed both `quick_check` and
     `zstd -t`. Restoring a `.zst` is one `zstd -d`. Rolling the code back makes plain copies again; the old code
     doesn't see `.zst` files, so delete those by hand (about 1 GB each).
   - **The permissions (task 4):** today's modes are `/srv/spix`, `Index`, `Index/backups`, `Index/logs` and
     `Output` 755; `platform.db` and the copies 644; `.venv` 775; `.env` 600. The runbook gives the exact commands to
     put them back, run as `spix`. They are read again (metadata only) just before the chmod.
   - **Staging (tasks 5 and 6):** one command stops and disables every `spix-staging-*` unit and leaves production's
     alone.
   - **C (task 2), if approved:** the file from before the swap is kept until the owner confirms; the runbook has a
     swap-back procedure; the codec reads both formats.
4. **A rehearsal before the first production release that goes through staging:** deploy to staging, roll back
   with `rollback.sh`, and check that the tag and the site match.
