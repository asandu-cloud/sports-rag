# Spix on the server: the switch runbook (tracker D115)

How to install the server, seed its data, switch production over from the Mac, and go back if needed. The plan
behind it is `docs/superpowers/plans/2026-11-17-always-on-server.md`.

**The server (ordered 6 Dec):** OVHcloud VPS-3 in the UK (OVH had no EU Linux stock), Ubuntu 24.04. Its Tailscale
name is `spix-server`, and its `hostname -s`, the value the runner-host marker takes at the switch, is `vps-f4ce9903`.

**Rules that hold throughout**
- Claude never reads `.env`. The owner copies it.
- Never print keys or Telegram URLs. Pipe every log read through the redaction in the next line:
  `sed -E 's/(apiKey=)[^&[:space:]]+/\1<redacted>/g; s/bot[0-9]+:[A-Za-z0-9_-]+/bot<token>/g'`.
- Read `platform.db` only inside `data_access()`, and never while the refresh runs. On the Mac, check with
  `ps aux | grep "[d]ata_platform refresh-season"`. On the server, check with
  `systemctl is-active spix-daily-data-refresh.service`.
- **One runner.** The jobs run on the Mac or on the server, never on both at once.
  - `Index/runner-host` names the one machine that runs them (task 2). On any other machine, each scheduled job, the
    poller and the bet tracker print "not the runner" and stop before any work.
  - Each machine has its own marker. Every `rsync` below leaves it out.
  - Check a machine with `PYTHONPATH=. .venv/bin/python -m Scripts.data_platform.services.runner_guard`. It prints
    the machine's short name and whether it runs the jobs.
  - The Telegram bot has no guard. Stop it by hand on the machine that hands over. Telegram also refuses a second
    bot reading updates with the same token.

**What is in this folder**

| File | What it is |
|---|---|
| `install.sh` | Sets up Ubuntu 24.04. Safe to run more than once, and never enables a unit. |
| `push-install.sh` | Runs `install.sh` (or, with `--staging`, `install-staging.sh`) on the server from the Mac, from a copy of `deploy/` at the released hash (D150). |
| `systemd/spix-website.service` | The website on port 8000. Restarts always. |
| `systemd/spix-<job>.service` and `.timer` | The 9 scheduled jobs, at the Mac's Bucharest times. |
| `systemd/spix-backup.service` and `.timer` | The nightly copy of `platform.db` at 04:30, into `Index/backups/`, compressed with zstd (`.db.zst`, 600), the newest two kept. |
| `systemd/spix-fixtures-live.service` | The Fixtures tab's live poller. It also runs the bet tracker. Restarts on failure. It works only while `.env` has `SPIX_FIXTURES_TAB=on`: that one switch pauses all live API-Football spending (live minutes, tracked bets settling, the board's live answers); the Fixtures tab itself answers either way (D153). |
| `systemd/spix-telegram-bot.service` | The SpixTracker bot. Restarts on failure. |
| `systemd/spix-owner-dashboard.service` | The owner dashboard on the server's Tailscale address, port 8300. Restarts on failure. |
| `logrotate/spix` | Rotates `Index/logs/*.log` weekly and keeps 8 weeks. |
| `deploy.sh` | Push-to-deploy, run on the server (section 7). The staging site runs it too, with its own settings. |
| `rollback.sh` | The emergency way back to a tagged release, run on the Mac (section 7, D149). |
| `install-staging.sh` | Sets up the staging site, once the live side is closed (sections 8 and 9, D149). Run through `push-install.sh --staging` only. |
| `staging/systemd/spix-staging-*` | The staging website (8001), its nightly rebuild in three steps from 04:20 (release, export, pull) and the rebuild's alert. `install.sh` never installs them. |

- **Logs** go where launchd put them: `/srv/spix/Index/logs/<job>.stdout.log` and `.stderr.log`.
  - The poller's and the bot's lines pass through `Scripts/ops/redacted_log.py`, which takes out `apiKey=` values and
    bot tokens before writing.
  - The systemd journal has the start and stop lines: `journalctl -u spix-<job>`. It needs no sudo: ubuntu is in
    `systemd-journal` (D155, from the next push-install; before that, `sudo journalctl`).
- **Root sudo asks for ubuntu's password (D155).** Over SSH, any command that runs `sudo` as root, or as
  `spix-staging`, needs `ssh -t`; without a terminal it fails with "a terminal is required". Keep a pipe inside the
  quotes (`ssh -t ubuntu@<server> "sudo … | grep …"`) so the password prompt shows. `sudo -u spix` stays
  passwordless.
- **No unit sets a switch or an `EnvironmentFile`.** The app reads `.env` itself, as on the Mac.

Below, `<server>` is the server's Tailscale name and `<ip>` its public address.

## 1. Install (Sun 6 Dec evening)

The owner has done task 5: the server is ordered, their SSH key is on it, and Tailscale is installed on the Mac.

1. **Tailscale on the server** (the owner, because it needs their login). The `ubuntu` user also needs sudo without a
   password, which is OVH's default; the copies below rely on it.
   ```
   ssh ubuntu@<ip>
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up
   ```
   From here on, connect with `ssh ubuntu@<server>`.
2. **First run of the install script.**
   ```
   scp deploy/install.sh ubuntu@<server>:
   ssh -t ubuntu@<server> sudo bash install.sh
   ```
   It sets up the following:
   - the packages and the `Europe/Bucharest` time zone;
   - daily security upgrades;
   - user `spix` and `/srv/spix`;
   - uv and Python 3.13;
   - the firewall: nothing comes in, except SSH, 8000 and 8300 on `tailscale0`. Public SSH stays open until step 4.

   It ends by printing the `spix` user's public deploy key. The public half is not a secret.
3. **The deploy key and the clone.**
   - The owner adds the key on GitHub: `asandu-cloud/sports-rag` → Settings → Deploy keys, read only.
   - Then clone and run the script again. The second run builds the venv from `requirements.txt` (exact versions
     from the Mac), creates the log files, and installs logrotate and the units. It enables none of them.
   ```
   ssh ubuntu@<server> 'sudo -u spix git clone --branch main git@github.com:asandu-cloud/sports-rag.git /srv/spix'
   deploy/push-install.sh                      # on the Mac (SPIX_SERVER=ubuntu@<server> if not spix-server)
   ```
   **Never `sudo bash /srv/spix/deploy/install.sh` (D150).** The `spix` user can edit everything in `/srv/spix`, so
   root running a script, unit or logrotate file from there hands root to whoever controls `spix`. `push-install.sh`
   fetches `origin/production`, prints its hash, copies `deploy/` at that hash into `~/spix-deploy` on the server and
   runs it with sudo there. `install.sh` stops, changing nothing, if it, its units, its logrotate file or any folder
   above it is a link, isn't owned by root or `ubuntu`, or is writable by group or others. It also does every step on
   `spix`'s own files (its `.ssh`, `Index`, the log files) as `spix`.
4. **Close public SSH.** Connected over Tailscale, run:
   ```
   deploy/push-install.sh --close-public-ssh
   sudo ufw status verbose        # on the server: 22, 8000 and 8300 on tailscale0 only
   ```
   It stays closed: once Tailscale's SSH rule exists, a rerun of `install.sh` never adds public SSH back (7 Dec,
   tracker D115).
   Then, still over Tailscale, turn off SSH passwords and root login (security review, cyber). Keep one SSH session
   open while it runs, and test a new login from a second terminal before closing it:
   ```
   deploy/push-install.sh --ssh-keys-only
   ssh -t ubuntu@<server> "sudo sshd -T | grep -Ei '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin) '"
   ```
   Given alone, it changes SSH only: no packages, firewall, venv or units. It stops before changing anything unless
   the account running it logs in with a key. It writes `/etc/ssh/sshd_config.d/05-spix-keys-only.conf`, checks it
   with `sshd -t` (and removes it if refused), then reloads SSH; open sessions stay up. To undo it: `sudo rm` that
   file, then `sudo systemctl reload ssh`.
5. **`.env` (the owner).** Claude does not read it.
   ```
   scp ~/Desktop/Betting_RAG/.env ubuntu@<server>:/tmp/spix.env
   ssh -t ubuntu@<server> 'sudo install -o spix -g spix -m 600 /tmp/spix.env /srv/spix/.env && rm /tmp/spix.env'
   ```
   Then point `DATABASE_URL` at the server's database. The Mac's line holds a `/Users/` path, which made the
   website's health check fail with "unable to open database file" (6 Dec):
   ```
   ssh ubuntu@<server> "sudo -u spix sed -i 's|^DATABASE_URL=.*|DATABASE_URL=sqlite:////srv/spix/Index/platform.db|' /srv/spix/.env"
   ```
   Deleting the line works too: with no `DATABASE_URL` the code uses the repo's own `Index/platform.db`.
6. **Check the switches match the Mac's.** Compare values only, never the file. Run on each machine and compare:
   ```
   cd /srv/spix && sudo -u spix PYTHONPATH=. .venv/bin/python -c \
     "from Scripts.rag_ingest.core.engine_switches import snapshot; print(snapshot())"
   ```
   Then check that no `.env` value still points into a Mac home folder. It prints key names and kinds, never values:
   ```
   cd /srv/spix && sudo -u spix PYTHONPATH=. .venv/bin/python -m Scripts.ops.env_paths_check
   ```
   Expected: "No .env value points into a Mac home folder." Any key it names needs its server path, as above.

## 2. Seed the data (after step 1, outside refresh hours)

**What the server needs:** about 21 GB of the Mac's live data, which leaves room on the 100 GB disk:
- `platform.db` (13 GB);
- the rest of `Index/` without the research data (about 6 GB). It includes `Index/documents.sqlite3`, the document
  store the Match Reads read team profiles from (`DOCUMENT_STORE=sqlite`);
- `Output/` (1 GB).

**How it travels.** Every copy goes straight into `/srv/spix` as `spix` (`--rsync-path="sudo -u spix rsync"`). The Mac's rsync is
macOS's own 2.6.9, which has no `--info`: big single files show `--progress`, folders print `--stats` at the end. There is
no staging folder, because a second copy would nearly fill the disk. Chroma (`Index/chroma`, 19 GB) stays on the Mac: with
`DOCUMENT_STORE=sqlite` no job, service or the website opens it (D115, checked 6 Dec). The jobs keep running on the
Mac meanwhile, so
`platform.db` is copied in two steps:
- **now:** a consistent copy, a few minutes old by the time it arrives, which is fine for the checks;
- **at the switch:** a final `rsync` with every Mac job stopped, which sends only the changed blocks.

1. **A consistent copy of `platform.db` on the Mac.**
   - Check that no refresh runs (see the rules above).
   - Pause the jobs that write: boot out `prediction-measurement`, `match-read-worker`, `odds-archive`,
     `odds-archive-near-kickoff`, `fixture-schedule` and `true-close` with
     `launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.bettingrag.<job>.plist`. The website only reads, so
     it stays up.
   - Copy, inside the gate (2–3 minutes for 13 GB; the Mac has about 27 GB free):
     ```
     cd ~/Desktop/Betting_RAG && PYTHONPATH=. .venv/bin/python - <<'EOF'
     import sqlite3
     from Scripts.data_platform.services.refresh_coordination import data_access
     with data_access():
         src = sqlite3.connect("file:Index/platform.db?mode=ro", uri=True)
         dst = sqlite3.connect("Index/platform-seed.db")
         src.backup(dst)
         print(dst.execute("PRAGMA quick_check").fetchone()[0])
         dst.close(); src.close()
     EOF
     ```
     Expected: `ok`.
   - Load the six jobs again: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.bettingrag.<job>.plist`.
2. **Send it, and the rest** (about 21 GB: roughly 1 hour at 50 Mbit/s upload; `--partial` lets a broken copy resume):
   ```
   cd ~/Desktop/Betting_RAG
   R='--rsync-path=sudo -u spix rsync'
   rsync -a --partial --progress "$R" Index/platform-seed.db ubuntu@<server>:/srv/spix/Index/platform.db
   rsync -a --partial --stats "$R" \
     --exclude chroma --exclude prediction_experiments --exclude history_staging --exclude research_environments \
     --exclude 'phase6_shadow*' --exclude shadow_runs --exclude launchd-backup --exclude logs --exclude .DS_Store \
     --exclude runner-host \
     --exclude platform.db --exclude 'platform.db.*' --exclude platform.before-2026-27.db \
     --exclude platform.pre_phase0_backup.db --exclude platform-seed.db \
     Index/ ubuntu@<server>:/srv/spix/Index/
   rsync -a --partial --stats "$R" Output/ ubuntu@<server>:/srv/spix/Output/
   rm Index/platform-seed.db
   ```
3. **Check it on the server.**
   - `sudo -u spix sqlite3 -readonly /srv/spix/Index/platform.db "PRAGMA quick_check"`. Expected: `ok`.
   - `df -h /srv`. Expected: about 21 GB used.
   - No `Index/chroma` on the server: nothing on it reads Chroma (checked 6 Dec).

## 3. Monday's checks on the server (no jobs running there)

1. **The full suite:**
   `cd /srv/spix && sudo -u spix .venv/bin/python -m pytest Scripts/tests -q`. Expected: no failures and no errors.
   The 10 Phase 4 research-archive modules (`test_phase4_*` that read `Research/`) skip, because `Research/` is never
   copied to the server.
2. **The golden check**, with every switch written out on the line:
   ```
   cd /srv/spix && sudo -u spix env SPIX_CARDS_REFERENCE=off SPIX_COUNT_DISPERSION=floors \
     SPIX_DEVIG_METHOD=proportional SPIX_MARKET_ANCHOR=off SPIX_SELECTION_POLICY=legacy SPIX_BOOKMAKER_SET=all \
     SPIX_CONFIDENCE_LABELS=edge SPIX_BEST_BETS=likeliest PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
     .venv/bin/python -m Scripts.ops.golden_snapshots check
   ```
   Expected: "no changes across 54 fixtures". **If anything changed, stop:** the Linux build gives other numbers
   (review focus 3), and the switch waits.
3. **The website on its own.**
   - Start it with `sudo systemctl start spix-website`. Start only the website, no timers.
   - Over Tailscale, open `http://<server>:8000/` beside the live site. Compare the home page, today's board, a match
     page, the Research Area, Best Bets and `/api/health/platform`. The data is the copy's.
   - Then `sudo systemctl stop spix-website`. Nothing on the server has called an API.

## 4. The switch

**When:** once the server is ready and Monday's checks (section 3) pass. In the morning, after the Mac's daily refresh and the 08:00 scorecard, with no covered match kicking off within 3 hours.
The site is down from step 1 to step 4, about 30–60 minutes.

1. **Stop everything on the Mac.**
   - For each of the 10 plists (the website and 9 jobs):
     `launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.bettingrag.<job>.plist`.
   - Move the plists to `Index/launchd-backup/<date>/`, so they don't load again at login.
   - Stop the hand-run poller and bot.
   - Check that nothing is left:
     `ps aux | grep -E "[S]cripts\.(data_platform|ops|web_app)|[w]eb_app\.telegram_bot|[u]vicorn"`. Expected:
     nothing.
   - Check there is no hot journal: `ls ~/Desktop/Betting_RAG/Index/platform.db-journal` should find no file.
   - **Mark the Mac.** Write the server's short name into the Mac's marker, so a job loaded by mistake does nothing:
     ```
     ssh ubuntu@<server> hostname -s          # the server's short name
     echo <server-short-name> > ~/Desktop/Betting_RAG/Index/runner-host
     cd ~/Desktop/Betting_RAG && PYTHONPATH=. .venv/bin/python -m Scripts.data_platform.services.runner_guard
     ```
     Expected: "<mac> does not run the scheduled jobs".
2. **The final copy.** It sends only the changes.
   ```
   cd ~/Desktop/Betting_RAG
   R='--rsync-path=sudo -u spix rsync'
   rsync -a --partial --progress "$R" Index/platform.db ubuntu@<server>:/srv/spix/Index/platform.db
   rsync -a --partial --stats "$R" \
     --exclude chroma --exclude prediction_experiments --exclude history_staging --exclude research_environments \
     --exclude 'phase6_shadow*' --exclude shadow_runs --exclude launchd-backup --exclude logs --exclude .DS_Store \
     --exclude runner-host \
     --exclude platform.db --exclude 'platform.db.*' --exclude platform.before-2026-27.db \
     --exclude platform.pre_phase0_backup.db \
     Index/ ubuntu@<server>:/srv/spix/Index/
   rsync -a --partial --stats "$R" Output/ ubuntu@<server>:/srv/spix/Output/
   ssh ubuntu@<server> 'sudo -u spix sqlite3 -readonly /srv/spix/Index/platform.db "PRAGMA quick_check"'
   ```
   - Expected: `ok`. If not, start nothing on the server and go back (section 5). The Mac still has the good copy.
   - The SQLite side files (`-wal`, `-shm`) travel with their databases. With every writer stopped, they are
     complete.
   - Leave the Mac's gate files behind (`platform.db.*`). The server makes its own.
3. **Start the server.** First mark it as the runner, then start everything:
   ```
   sudo -u spix sh -c 'hostname -s > /srv/spix/Index/runner-host'
   cd /srv/spix && sudo -u spix PYTHONPATH=. .venv/bin/python -m Scripts.data_platform.services.runner_guard
   # expected: "<server> runs the scheduled jobs"
   sudo systemctl enable --now spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard
   sudo systemctl enable --now spix-daily-data-refresh.timer spix-match-read-worker.timer \
     spix-prediction-measurement.timer spix-fixture-schedule.timer spix-odds-archive.timer \
     spix-odds-archive-near-kickoff.timer spix-true-close.timer spix-bookmaker-coverage.timer spix-scorecard.timer \
     spix-backup.timer
   systemctl list-timers 'spix-*'
   ```
   Expected: 10 timers. The 9 jobs run at the Mac's times, and the nightly copy at 04:30.
4. **Watch the first hour.** Read the logs through the redaction.
   - A measurement cycle every minute: `tail Index/logs/prediction-measurement.stdout.log`.
   - A Match Reads cycle within 10 minutes, and an odds archive run.
   - The poller's minutes on the Fixtures tab, and the bot answering `/start` with no error in its log.
   - The website's pages over Tailscale, and `/api/health/platform`.
   - `systemctl --failed` lists nothing.
   - The owner dashboard at `http://<server>:8300/`.

## 5. Going back (in the first days, if needed)

1. **Stop the server:**
   ```
   sudo systemctl disable --now 'spix-*.timer'
   sudo systemctl disable --now spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard
   ```
   Wait until `systemctl list-units 'spix-*' --state=active` lists nothing. Then point the server's marker at the
   Mac, so nothing there runs again by mistake:
   `echo <mac-short-name> | sudo -u spix tee /srv/spix/Index/runner-host`. The Mac's short name is what `runner_guard`
   printed on the Mac.
2. **Bring the server's data back,** so nothing written there is lost: `platform.db`, `live_feed.db`,
   `bet_tracker.db`, `telegram_bot.db`, `owner_dashboard.db`, `home_wins.json`, `odds_archive/`, `oddspapi/`,
   `raw_archive/` and `ops-alerts/`. Run on the Mac, with the Mac's jobs still stopped:
   ```
   cd ~/Desktop/Betting_RAG
   rsync -a --partial --stats --rsync-path='sudo -u spix rsync' \
     --exclude logs --exclude chroma --exclude runner-host --exclude backups --exclude 'platform.db.*' \
     ubuntu@<server>:/srv/spix/Index/ Index/
   sqlite3 -readonly Index/platform.db "PRAGMA quick_check"
   ```
   Expected: `ok`.
3. **Put the Mac back.**
   - Remove its marker: `rm ~/Desktop/Betting_RAG/Index/runner-host`. Then check that `runner_guard` says the Mac
     runs the jobs.
   - Move the plists from `Index/launchd-backup/<date>/` to `~/Library/LaunchAgents/`, then
     load each with `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.bettingrag.<job>.plist`.
   - Start the poller and the bot by hand as before.

## 6. The Mac's copy for development (after the switch)

The Mac's `Index/platform.db` becomes a copy, at most a day old. The test sites on 8100 and 8200 read it. To refresh
it from the server's newest nightly copy:
```
cd ~/Desktop/Betting_RAG && PYTHONPATH=. .venv/bin/python -m Scripts.ops.dev_copy --from ubuntu@<server>
```
- **How it works.** Since D149 the nightly copies are compressed (`platform-YYYY-MM-DD.db.zst`, about 1 GB) and 600,
  so it lists and fetches them as `spix` (`sudo -n -u spix`, which the ubuntu user may run). It unpacks the copy
  beside the old one with zstd (`/opt/homebrew/bin/zstd`; found even when launchd's PATH lacks it), checks the
  result with `quick_check`, and renames it into place in one step, inside the gate. A plain `.db` copy from before
  D149 is fetched as before: a clone of the current file, with `rsync` sending only the changed blocks.
- **Room.** Before fetching, it checks the Mac has room for the `.zst`, the unpacked copy and 5 GB to spare (about
  24 GB free in mid-December, growing about 0.35 GB a day until the reads are compressed). Short of room it stops
  with `{"status": "no_room", ...}` and changes nothing.
- **What can go wrong.** A failed check, or a writer mid-transaction (`platform.db-journal`), leaves the old copy as
  it was. Expected: `{"status": "ok", ...}`.
- **On the server,** read the nightly copy's log at `Index/logs/backup.stdout.log`. An alert goes to the owner's chat
  when the copy would leave less free than the larger of 15 GB and the database size plus 2 GB (the room to unpack a
  copy), when it fails `quick_check` or `zstd -t`, or when zstd is missing. In each case the previous copy is kept.

### Restoring from a nightly copy, and undoing the compression

- **Restore.** Unpack the copy to a new name, check it, then put it in place with every `spix-*` unit stopped
  (section 5's step 1):
  ```
  cd /srv/spix/Index
  sudo -u spix zstd -d backups/platform-YYYY-MM-DD.db.zst -o platform.restored.db
  sudo -u spix sqlite3 -readonly platform.restored.db "PRAGMA quick_check"
  ```
  Expected: `ok`, in 1–2 minutes. The alert line keeps the database size plus 2 GB free, so there is room to unpack.
- **The older copy goes only after tonight's passed both checks** (`quick_check` on the plain copy, then `zstd -t` on
  the compressed one), so a failed night always leaves yesterday's copy.
- **Undo.** Revert D149 task 1 on `main` and release it. The old code makes plain copies again, but it doesn't see
  `.zst` files, so delete those by hand once a plain copy exists:
  `sudo -u spix rm /srv/spix/Index/backups/platform-*.db.zst` (about 1 GB each). Watch the disk: two plain copies
  bring back the refusal around New Year (D149).

## 7. Push-to-deploy (task 10)

**How a release works.** A push to the `production` branch deploys that commit to the server, as Render does. The
branch moves only on the owner's OK:
```
git push origin <checked commit on main>:production
```
- The GitHub Action (`.github/workflows/deploy.yml`) joins the tailnet with an ephemeral key, then connects to the
  server as `spix`. On the server that key can only run `deploy/deploy.sh`.
- `deploy.sh` does the rest, in order. If any step fails, it stops with nothing half done:
  - waits while the daily refresh runs or its gate marker is there (up to 90 minutes);
  - fast-forwards to `origin/production`;
  - installs `requirements.txt` only when it changed;
  - restarts the website, the poller, the bot and the dashboard (only those already running);
  - checks the website answers and prints the commit now running.
- The timer jobs take the new code at their next run.
- When unit files change, the run ends with a warning to run `deploy/push-install.sh` from the Mac.
- By hand on the server, the same: `sudo -u spix bash /srv/spix/deploy/deploy.sh`.

**Release tags (D149 task 7).** Once a deploy succeeds, the workflow's `tag` job puts an annotated tag
`prod-YYYY-MM-DD-HHMM` (UTC) on the deployed commit, so every tag is a version that ran. Only that job may write to
the repository, and it runs no third-party action. The releases before it were tagged by hand: `prod-2026-12-07-1931`
(114aad3), `prod-2026-12-07-1957` (11e0067), `prod-2026-12-07-2030` (e84afc0) and `prod-2026-12-10-2233` (f5db43c).
List them with `git fetch --tags origin && git tag -l 'prod-*'`. If the tag job fails, the deploy itself still ran
(its own job is green): tag the commit by hand with `git tag -a prod-<UTC time> <hash> -m "…"` and push the tag.

**Going back.** `deploy.sh` only fast-forwards, so pushing an older hash to `production` fails. Going back is always a
new commit on `main`:
- **Normal:** `git revert -m 1 <merge>` on `main`, the usual checks, then a release.
- **Emergency:** in the Mac's main folder, on `main`:
  ```
  git fetch --tags origin
  bash deploy/rollback.sh prod-YYYY-MM-DD-HHMM
  ```
  It makes one commit whose files are exactly that release's, checks it against the tag, and prints the two push
  commands. It pushes nothing; the owner's OK comes first. Those files already ran, so no new checks are needed. It
  refuses (changing nothing) on another branch, with an unknown tag, when `origin/production` has commits `main`
  lacks, or when an uncommitted change touches a file the rollback would change (it names them). Other uncommitted
  changes, like the main folder's usual `Index/…` and `README.md` ones, are left as they are. It also takes `main` back to that version: once the problem is fixed,
  bring the later work back with `git revert <the rollback commit>`.

**One-time set-up.** The owner handles the secrets; Claude never sees them.
1. **Tailscale.**
   - In the admin console's access controls, add a `tag:ci` owned by you. Let it reach only the server's SSH port:
     ```
     "tagOwners": { "tag:ci": ["autogroup:admin"] },
     "hosts":     { "spix-server": "<the server's 100.x address>" },
     "acls": [
       { "action": "accept", "src": ["autogroup:member"], "dst": ["*:*"] },
       { "action": "accept", "src": ["tag:ci"], "dst": ["spix-server:22"] }
     ]
     ```
     The first rule replaces the default "everything may reach everything", so `tag:ci` gets nothing more.
   - Under Settings → Keys, make an auth key: reusable, ephemeral, pre-approved, tag `tag:ci`. It expires after at most
     90 days, so renew it then.
2. **The deploy key.** On the Mac:
   ```
   ssh-keygen -t ed25519 -N "" -C spix-github-deploy -f ~/.ssh/spix-github-deploy
   scp ~/.ssh/spix-github-deploy.pub ubuntu@<server>:
   deploy/push-install.sh --deploy-key /home/ubuntu/spix-github-deploy.pub
   ssh ubuntu@<server> rm spix-github-deploy.pub
   ```
   `spix`'s `authorized_keys` then holds one line starting `restrict,command="/usr/bin/bash /srv/spix/deploy/deploy.sh"`.
   That key can run the deploy and nothing else.
   - Given alone, `--deploy-key` adds that line and the deploy's sudo rule, then stops. It installs no packages and
     leaves the firewall, the venv and the units alone.
   - Check afterwards with `sudo ufw status verbose`: port 22 is still on `tailscale0` only.
3. **The four secrets.** Run in the repo with GitHub's `gh`, or add them under Settings → Secrets and variables →
   Actions:
   ```
   gh secret set TAILSCALE_AUTHKEY                       # paste the key from step 1
   gh secret set DEPLOY_SSH_KEY < ~/.ssh/spix-github-deploy
   gh secret set DEPLOY_KNOWN_HOSTS --body "$(ssh-keyscan -t ed25519 <server> 2>/dev/null)"
   gh secret set DEPLOY_HOST --body <server>
   rm ~/.ssh/spix-github-deploy                          # GitHub holds the only copy of the private half
   ```
4. **The branch.**
   - First put the server on a local `production` branch at the commit it runs:
     `sudo -u spix git -C /srv/spix checkout -b production`.
   - Then, with the owner's OK, create it on GitHub from that same commit:
     `git push origin <that commit>:production`.
   - The first run should end with "Already running …".
   - Optional: protect `production` on GitHub, so only the owner can push to it.

## 8. Closing the live side to other users (D149 task 4, before staging)

Until now `/srv/spix`, `Index/`, `Index/backups`, `Index/logs` and `Output/` were 755, `platform.db` and the nightly
copies 644, `.venv` 775 and `.env` 600. Any other user on the server, such as a future `spix-staging`, could read the
live database, its journal, the copies and the code. This closes them. Nothing that runs today needs them open: our
reads go through `sudo -u spix`, the deploy runs as `spix`, logrotate switches to `spix`, the Mac's `dev_copy` reads
through `sudo -n -u spix` (since D149 task 1), and the owner edits `.env` with `sudo -u spix nano`.

What the code does from this release on:
- every `spix-*` unit has `UMask=0027`, and `deploy.sh` sets `umask 027`, so new files are closed to other users;
- `install.sh` makes `/srv/spix`, `Index` and `Index/logs` 750 (it used to reset them to 755 on every run);
- the nightly copies are made 600 (task 1).

**The one-off, a server change: the owner's OK first.** After the release that carries task 4, outside refresh hours:
1. Read the modes as they are (metadata only):
   ```
   sudo -u spix stat -c '%a %U:%G %n' /srv/spix /srv/spix/Index /srv/spix/Index/backups /srv/spix/Index/logs \
     /srv/spix/Output /srv/spix/.venv /srv/spix/.env /srv/spix/Index/platform.db
   sudo -u spix sh -c "stat -c '%a %n' /srv/spix/Index/backups/platform-*"
   ```
   Expected: the modes above. If anything differs, stop and write it down before going on.
2. Close it:
   ```
   deploy/push-install.sh   # on the Mac (D150): the units with UMask=0027; /srv/spix, Index, Index/logs to 750
   sudo -u spix chmod 640 /srv/spix/Index/platform.db
   sudo -u spix sh -c 'cd /srv/spix/Index && for f in telegram_bot.db bet_tracker.db live_feed.db predictions.db stats_questions/log.db; do for g in "$f" "$f-wal" "$f-shm" "$f-journal"; do [ ! -e "$g" ] || chmod 640 "$g"; done; done'
   sudo -u spix sh -c 'chmod 600 /srv/spix/Index/backups/platform-*'
   sudo -u spix chmod 755 /srv/spix/.venv
   ```
   The second line gives the other files that hold members' data (Telegram chat ids, tracked bets, Research
   Assistant questions) the same second layer as `platform.db` (cyber, 13 Dec). They were 644. `bet_tracker.db`,
   `telegram_bot.db` and `live_feed.db` run in WAL mode, and their `-wal` and `-shm` files keep the mode they were
   made with, so the loop sets those too (seen on the server, 13 Dec).
   `chmod 750 /srv/spix` alone shuts every other user out of everything below it; the rest is a second layer. SQLite
   gives a new `-journal` the database file's mode, so 640 covers it. The 750s keep the `spix` group, which has no
   members; `spix-staging` is never added to it. The four long-running services take the new UMask at their next
   restart (the next release restarts them); no restart is needed now.
3. Check:
   ```
   sudo -u nobody ls /srv/spix                                   # Permission denied
   sudo -u nobody cat /srv/spix/Index/platform.db > /dev/null    # Permission denied
   curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/   # 401: the website still answers
   ```
   The next morning: `Index/logs/backup.stdout.log` ends with `"status": "ok"`, and the jobs' logs carry on as before.

**Undo** (back to the modes above, run as `spix`):
```
sudo -u spix chmod 755 /srv/spix /srv/spix/Index /srv/spix/Index/logs
sudo -u spix chmod 644 /srv/spix/Index/platform.db
sudo -u spix sh -c 'cd /srv/spix/Index && for f in telegram_bot.db bet_tracker.db live_feed.db predictions.db stats_questions/log.db; do for g in "$f" "$f-wal" "$f-shm" "$f-journal"; do [ ! -e "$g" ] || chmod 644 "$g"; done; done'
sudo -u spix sh -c 'chmod 644 /srv/spix/Index/backups/platform-*'
sudo -u spix chmod 775 /srv/spix/.venv
```
To undo the code as well, revert D149 task 4 on `main`, release it, and run `deploy/push-install.sh` from the Mac
to put back the units without `UMask`. Never undo while a `spix-staging` user exists.

## 9. The staging site (D149)

A second website on the same server that mirrors the live one, for checking a release before it goes live:
`http://spix-server:8001/`, on Tailscale only, behind its own preview password. Its database is rebuilt every night
from the newest nightly copy, with every member's data scrubbed out before staging can read it. It holds no key or
token, runs no job, and spends none of production's API budget.

**What it can't show:** live minutes, line-ups (the record of past starts shows instead), Telegram messages, payments,
the Research Assistant's answers (no OpenAI key), and anything the jobs write during the day.

**How the nightly rebuild works.** Three steps, chained, none as root:
1. 04:20, `spix-staging-release` (spix-staging) stops the staging website, saves staging's own test accounts and
   deletes its copy, so the 04:30 nightly copy has its room.
2. `spix-staging-export` (spix) waits for the nightly copy, scrubs it in `/srv/spix-handoff/work` (spix's alone) and
   moves it into `/srv/spix-handoff/copy` with the website's other data.
3. `spix-staging-pull` (spix-staging) takes it, puts its test accounts back and starts the website.

A failed step leaves staging down and sends one alert naming the step. The logs:
`journalctl -u spix-staging-release -u spix-staging-export -u spix-staging-pull --since today --no-pager`.

**Security notes.**
- spix-staging is never in the spix group, and `/srv/spix` is closed to it (section 8, and `InaccessiblePaths` in its
  units). The website's start-up guard refuses to start if it can see the live side.
- The database in `/srv/spix-staging/Index` stays owned by spix (660, group spix-feed), so it isn't copied a second
  time. That is safe only while `/srv/spix-staging` stays 750 spix-staging: never open `/srv/spix-staging` to spix.
- The staging website holds group spix-feed (`SupplementaryGroups`) to write that database, so a compromised staging
  site could also write into `/srv/spix-handoff/copy`. That is accepted: spix treats that folder as hostile. It never
  opens, reads or copies into anything there, and only removes what is there without following links and renames its
  own files in. Nothing under `/srv/spix` may ever have group spix-feed; the export and the installer check it.
- spix-feed has no members. Only the units that need it hold it, for their run.
- Both installers run only from the copy `push-install.sh` puts in ubuntu's home, never from `/srv/spix` (D150).

### First setup (a server change: the owner's OK first)

**Before it:** tasks 1 and 7 released, task 4 released with its one-off done (section 8), and D150 and D149 task 5 on
`production` (`push-install.sh` takes `deploy/` from there). Ideally C (D149 task 2) too, since staging holds a second
copy of the database during the day.

**What only the owner can do,** each at its step:
- give the OK for the server change and for pushes to `staging`;
- on GitHub, add the staging server's read-only deploy key (step 2). No new Actions secret is needed: the staging
  workflow reuses production's four (`TAILSCALE_AUTHKEY`, `DEPLOY_SSH_KEY`, `DEPLOY_KNOWN_HOSTS`, `DEPLOY_HOST`), and
  step 3 lets the same push-to-deploy key run staging's deploy, and only that, as spix-staging;
- type staging's own preview password when step 4 asks for it, in the terminal (it isn't echoed). Never in a chat.

Steps:
1. **The branch.** On the Mac, with the owner's OK: `git push origin <checked commit on main>:staging`.
2. **The user, the group and the folders.** On the Mac: `deploy/push-install.sh --staging`. It stops, changing nothing,
   unless `/srv/spix` is closed to others. It prints spix-staging's public key: add it on GitHub under Settings → Deploy
   keys, read only, named `spix-staging-server`. Then clone, as it says:
   `ssh -t ubuntu@spix-server 'sudo -u spix-staging git clone -b staging git@github.com:asandu-cloud/sports-rag.git /srv/spix-staging'`.
3. **The venv, the logs and the units,** with the push-to-deploy key's public half from the Mac (section 7):
   ```
   scp ~/.ssh/spix-github-deploy.pub ubuntu@spix-server:
   deploy/push-install.sh --staging --deploy-key /home/ubuntu/spix-github-deploy.pub
   ssh ubuntu@spix-server rm spix-github-deploy.pub
   ```
4. **Its `.env`.** spix passes on only the allowed switches from production's `.env`, and spix-staging writes its own
   (600). It asks for staging's own preview password, not production's, and prints names only:
   ```
   ssh -t ubuntu@spix-server "sudo -v && sudo -u spix sh -c 'cd /srv/spix && exec .venv/bin/python -B -m Scripts.ops.staging_env export' \
     | sudo -u spix-staging sh -c 'cd /srv/spix-staging && exec .venv/bin/python -B -m Scripts.ops.staging_env write'"
   ```
5. **The first rebuild,** which also starts the website:
   `ssh -t ubuntu@spix-server sudo systemctl start spix-staging-release.service`. Export starts once release ends, and
   takes about 5 minutes once that morning's nightly copy exists. Then, on the server:
   ```
   journalctl -u spix-staging-export -u spix-staging-pull --since today --no-pager | tail -n 4   # "status": "ok"
   curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8001/   # 401: up, behind its password
   sudo tail -n 5 /srv/spix-staging/Index/logs/website.stderr.log
   ```
   If the guard refused, the last lines say why, one reason per line.
6. **Only Tailscale reaches it.** The staging website listens on all addresses (`0.0.0.0:8001`), as the live one does
   on 8000, so the firewall alone keeps both off the public internet. Check both ways:
   - on the server, `sudo ufw status verbose` shows "Default: deny (incoming)", and 8000 and 8001 allowed only
     `on tailscale0`;
   - from the Mac with Tailscale switched off: `curl -s -m 5 -o /dev/null http://<ip>:8000/; echo $?` and the same for
     `http://<ip>:8001/` both print 28 (timed out) or 7 (refused), never 0. Switch Tailscale back on.
7. **Keep it running:**
   `ssh -t ubuntu@spix-server 'sudo systemctl enable spix-staging-website && sudo systemctl enable --now spix-staging-release.timer'`.
8. Open `http://spix-server:8001/` from the Mac and sign in with the staging password. Make a test account if you want
   one: it survives the nightly rebuild.

### A release through staging

1. With the owner's OK, push the checked commit to staging: `git push origin <hash>:staging`. The workflow
   (`deploy-staging.yml`) deploys it as spix-staging, then tags it `staging-YYYY-MM-DD-HHMM`.
2. **The checklist,** on staging:
   - the board for today and the next match day, a match page with Most likely, Value and Explore;
   - `/best`, the Fixtures tab, the Live tab;
   - the Research Area: a team, a player, a referee and a match view;
   - the slip: add, remove, and "Follow these legs";
   - sign in with a staging test account and out again;
   - the version: `ssh -t ubuntu@spix-server sudo -u spix-staging git -C /srv/spix-staging rev-parse --short HEAD` is the
     pushed hash.
3. With the owner's OK, push **the same hash** to production: `git push origin <hash>:production`. It is tagged
   `prod-…` once it ran.

### Stopping it (production untouched)

One command stops staging, its rebuild and its timer, and keeps them from coming back at boot or at 04:20:
```
sudo systemctl disable --now spix-staging-release.timer spix-staging-website spix-staging-release spix-staging-export spix-staging-pull
```
To start it again, step 7 of the first setup. Removing it altogether (a server change, the owner's OK first) also
takes out `/etc/systemd/system/spix-staging-*` (then `sudo systemctl daemon-reload`), the 8001 firewall rule
(`sudo ufw delete allow in on tailscale0 to any port 8001 proto tcp`), `/etc/sudoers.d/spix-staging-deploy`, the
user (`sudo userdel -r spix-staging`), `/srv/spix-staging`, `/srv/spix-handoff`, the group (`sudo groupdel spix-feed`)
and the deploy key on GitHub. Undo section 8's permissions only once spix-staging is gone.

### The rollback rehearsal (once, before the first production release that goes through staging)

It proves the tags and `rollback.sh` on staging, where nothing is lost. Production is not touched. Pick a quiet hour
when nothing else merges into `main`, and get the owner's OK for the pushes to `:staging`:
1. **The tag job worked.** After at least two releases through staging: `git fetch --tags origin && git tag -l 'staging-*'`
   lists one `staging-…` tag per release, and `git rev-parse <the newest>^{commit}` is the hash staging runs. Note the
   one before it, `<T0>`.
2. On `main` in the Mac's main folder: `bash deploy/rollback.sh <T0>`. It makes one commit, `<R>`, with `<T0>`'s files,
   and checks the tree matches. Confirm it too: `git diff --quiet <T0> <R> && echo same` prints `same`.
3. Push it to staging only: `git push origin main` and `git push origin <R>:staging`. The workflow tags it, `<T1>`.
4. Check: `git fetch --tags origin`, then `git diff --quiet <T0> <T1> && echo same` prints `same`, and
   `ssh -t ubuntu@spix-server sudo -u spix-staging git -C /srv/spix-staging rev-parse HEAD` is `<R>`. The site answers on
   8001, and the checklist's board and match page load.
5. Put main back: `git revert --no-edit <R>`, run the usual checks, then `git push origin main` and
   `git push origin <the revert's hash>:staging`. Staging is back on the newest version, tagged again, and
   `production` still fast-forwards from `main`.

## 10. Packing the stored reads (D149 task 2, option C)

`match_reads` was 8.2 of `platform.db`'s 16.3 GB on 12 Dec, and grows by about 0.33 GB a day. Each read's JSON is
stored as text, about 0.85 MB. zlib takes it to about a twelfth: 11.7 times smaller on a test of 300 reads.

**What the code does.** Every reader takes both forms: plain JSON text, or the packed form (`\x00z` and the zlib of the
same text, so unpacking gives back the same characters). The website, the worker and the services read through
`MatchRead`, and the studies and the owner dashboard through `read_json_codec`. A test fails on any new file that reads
the column without it. New reads are written packed only while `.env` has `SPIX_READ_JSON_STORE=zlib`. Without that
line nothing changes on release: new reads are written plain, as today. That is what keeps the release revertible.

**The order.**
1. **Release** the code that reads both forms. Nothing on the site changes. Watch it for a day.
2. **Rehearse** the rewrite on last night's copy (below). The live site keeps running. This gives the window's length.
3. **The window** (about 15 minutes, booked with the owner): jobs and website stopped, the rewrite (the owner adds the
   `.env` line while it runs), the swap, a check of the line, start everything.
4. **Keep `platform.db.pre-compress`** until the owner confirms, at the earliest after a day of running and a good
   04:30 copy.

The tool is `python -m Scripts.ops.compress_reads --source <db> --out <slim db>` (`--unpack` for the reverse).
- **It never writes to the source.** It opens it read-only, copies it with SQLite's backup into `<out>.work`, and
  rewrites the reads there in batches of 100.
- It makes `<out>` with `VACUUM INTO` and checks it against the source before naming it:
  - `quick_check`, the schema, `user_version` and every table's row count;
  - every read: the same rowids and other columns, and the same JSON text once unpacked.
- Any difference deletes the partial file and prints `"status": "mismatch"`; the source is untouched.
- It refuses while the refresh's gate marker sits beside the source, and when the disk lacks twice the source plus
  2 GB (about 35 GB for the live file).
- It prints counts and sizes only.

### The rehearsal (a server change: the owner's OK first; the site keeps running)

Outside refresh hours. Since task 1, the nightly copies are compressed, so unpack last night's to a scratch name first:
```
cd /srv/spix/Index
df -h /srv                       # about 45 GB free is needed: the unpacked copy, the work copy and the slim file
sudo -u spix zstd -d backups/platform-YYYY-MM-DD.db.zst -o rehearsal.db
cd /srv/spix && sudo -u spix PYTHONPATH=. .venv/bin/python -m Scripts.ops.compress_reads \
  --source Index/rehearsal.db --out Index/rehearsal.packed.db
```
- **Expected:** one JSON line with `"status": "ok"`, `rows` equal to the number of reads, `changed` the same, and
  `out_gb` about half of `source_gb` (the other tables stay as they are).
- `minutes` is how long the window's step 3 takes. On the Mac it ran at about 11 seconds a GB. On the server (15 Dec,
  16.9 GB copy, 11,850 reads) it took 10.7 minutes at `nice -n 19`; the real run in the window took 10.6.
- Then remove both files: `sudo -u spix rm Index/rehearsal.db Index/rehearsal.packed.db`.
- A `mismatch` stops everything: send the `problems` lines to the backend. They name rowids, never content.

### The rule for every window with an owner step

A step only the owner can do (a `.env` line, a password, a choice) goes **inside the longest step, never after it**.
- List the owner's steps at the top of the window, so they are in front of the owner for its whole length.
- Ask for each one as soon as it is safe, usually right after everything is stopped, and check it (without opening
  `.env`) just before anything starts.
- Why: on 15 Dec this window's `.env` line came after the swap, so the site stayed stopped about 2 h 20 min waiting for
  it, for a 13-minute job. The WAL window below follows the same rule.

### The window

**When:** as for the switch (section 4): no refresh running, no covered match kicking off within 3 hours, and away
from 04:20–05:00 (the staging rebuild and the nightly copy). Mid-week, late morning after the daily refresh has
finished, fits.

**The owner's steps** (have them ready before step 1):
- step 2, the stops (sudo);
- step 3, while the rewrite runs: add `SPIX_READ_JSON_STORE=zlib` to the server's `.env`;
- step 6, the starts (sudo).
1. **Check that nothing is writing.**
   - `ps aux | grep "[d]ata_platform refresh-season"` prints nothing.
   - `ls /srv/spix/Index/platform.db.refresh-incomplete` finds no file.
2. **Stop the jobs and the website.** Timers first, so nothing new starts:
   ```
   sudo systemctl stop spix-daily-data-refresh.timer spix-match-read-worker.timer \
     spix-prediction-measurement.timer spix-fixture-schedule.timer spix-odds-archive.timer \
     spix-odds-archive-near-kickoff.timer spix-true-close.timer spix-bookmaker-coverage.timer spix-scorecard.timer \
     spix-backup.timer
   sudo systemctl stop spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard
   systemctl list-units 'spix-*' --state=active --no-legend | grep -v staging
   ```
   - Expected: nothing listed. A oneshot job still running shows here: wait for it to finish, and don't kill it.
   - `ls /srv/spix/Index/platform.db-journal` finds no file (no hot journal).
3. **The rewrite**, as spix (about 11 minutes):
   ```
   cd /srv/spix && sudo -u spix PYTHONPATH=. .venv/bin/python -m Scripts.ops.compress_reads \
     --source Index/platform.db --out Index/platform.db.compressed
   ```
   **While it runs, the owner adds the switch line** `SPIX_READ_JSON_STORE=zlib` to the server's `.env`:
   `ssh -t ubuntu@spix-server 'sudo -u spix nano /srv/spix/.env'`. Claude never reads `.env`.
   - This is safe now: nothing is running, and the line only decides how *new* reads are written. `packing()` reads
     the environment on each call, and every reader takes both forms, so a packed or a plain read works either way.
     The rewrite itself never looks at the line.

   Expected: `"status": "ok"`, as in the rehearsal. Anything else: skip to step 6 with nothing changed (the site comes
   back exactly as it was). The owner may remove the line first; that is optional, since the code reads both forms,
   but it keeps the database plain as before.
4. **The swap.** It keeps the old file:
   ```
   cd /srv/spix/Index
   sudo -u spix mv platform.db platform.db.pre-compress
   sudo -u spix mv platform.db.compressed platform.db
   sudo -u spix stat -c '%a %U:%G %s %n' platform.db platform.db.pre-compress
   ```
   Expected: both spix:spix. The new file is 640 and about half the size.
5. **Check the switch line** (added in step 3) before anything starts, without opening the file:
   `cd /srv/spix && sudo -u spix .venv/bin/python -c "from dotenv import dotenv_values; print(dotenv_values('.env').get('SPIX_READ_JSON_STORE'))"`.
   It prints `zlib`. `None` means the line is missing: add it now, then check again.
6. **Start everything**, as section 4's step 3 (the four services and the ten timers), then
   `systemctl --failed` lists nothing.
7. **Check.**
   - The board, a match page, Best Bets, the Fixtures tab and `/api/health/platform` load over Tailscale.
   - After the worker's next cycle (within 10 minutes), new reads are packed:
     `cd /srv/spix && sudo -u spix PYTHONPATH=. .venv/bin/python -m Scripts.ops.compress_reads --newest 20`.
     It reads inside the refresh gate. Expected: `packed` grows as reads come in; the older ones are packed already.
   - The next days: `ls -l /srv/spix/Index/platform.db` grows by about 0.03 GB a day instead of 0.33.

**Afterwards.**
- **The nightly copy** carries the packed reads. zstd gains little on them, so the compressed copy shrinks less than
  the database.
- **Staging** gets the same file each night, and its `.env` copies the switch (`staging_env`).
- **The Mac's dev copy** (section 6) is packed too. Any checkout older than this task reads packed rows as bytes and
  fails. `git merge main` brings it up to date.

### Going back

- **Before step 6 (nothing has started):** stop again if needed, then
  `cd /srv/spix/Index && sudo -u spix mv platform.db platform.db.compressed-aside && sudo -u spix mv platform.db.pre-compress platform.db`.
  Remove the `.env` line, then start everything. Nothing is lost.
- **After the jobs have run:** don't swap back. `platform.db.pre-compress` lacks everything written since, including
  reads, measurements, the refresh and members' bets. Instead:
  - **To stop writing packed reads**, remove the `.env` line and restart the website and the services. The code still
    reads both forms, so nothing else is needed.
  - **To go back to code from before this task** (it reads plain text only), unpack first, in a window like the one
    above: `--source Index/platform.db --out Index/platform.db.unpacked --unpack`, then swap. Keep the packed file
    aside. Then release the revert. Unpacking before the revert matters: the old code cannot read packed reads.
- **When the owner confirms**, delete the kept file (16 GB):
  `sudo -u spix rm /srv/spix/Index/platform.db.pre-compress`.

### WAL: a window of its own

WAL (`PRAGMA journal_mode=WAL`) is the fix for the occasional "database is locked" in prediction-measurement and
fixture-schedule (D148). **I recommend it in a separate window**, at least a day after this one, not in the same one:
- **One change at a time.** If something misbehaves after a window that changed both, we can't tell which change
  caused it. That is the same reason as the stage rule.
- **It changes how other things work:**
  - the refresh gate and its lock timing;
  - read-only openers (`?mode=ro` needs the `-shm` file, which only spix can write; every reader is spix today, but
    that needs checking line by line);
  - the nightly copy and the staging export (WAL adds a `-wal` file next to the database).
  Each needs its own check before the window.
- **Its window is short**, about 2 minutes: steps 1–2 above, one `PRAGMA journal_mode=WAL` as spix, then step 6. Any
  owner step goes at the top of it, by the rule above.
- **Going back** is one `PRAGMA journal_mode=DELETE` with everything stopped. A plan for it can follow once C has run
  clean for a day.
