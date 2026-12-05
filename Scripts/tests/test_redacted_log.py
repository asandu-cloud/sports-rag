"""The server's log wrapper for the long-running poller and bot (D115): keys and bot tokens never reach a log file."""
import sys

from Scripts.ops import redacted_log

KEY = "a1b2c3d4e5f6"
TOKEN = "123456789:AAH-x_YzSecretTokenValue0987"


def test_keys_and_bot_tokens_are_taken_out_of_each_line():
    line = (f'GET https://api.oddspapi.io/v4/odds?fixtureId=9&apiKey={KEY}&bookmakers=x "apiKey={KEY}" '
            f"POST https://api.telegram.org/bot{TOKEN}/getUpdates\n")
    out = redacted_log.redact(line)
    assert KEY not in out and TOKEN not in out and "123456789" not in out
    assert out == ('GET https://api.oddspapi.io/v4/odds?fixtureId=9&apiKey=<redacted>&bookmakers=x "apiKey=<redacted>" '
                   "POST https://api.telegram.org/bot<token>/getUpdates\n")
    assert redacted_log.redact("Kickoff 19:45, robot 2:1 fine\n") == "Kickoff 19:45, robot 2:1 fine\n"


def test_the_command_runs_with_both_streams_appended_redacted_and_its_exit_code_kept(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "fixtures-live.stdout.log").write_text("earlier line\n")
    child = ("import sys; print('poll https://x/odds?apiKey=" + KEY + "&a=1'); "
             "print('Traceback: https://api.telegram.org/bot" + TOKEN + "/sendMessage', file=sys.stderr); "
             "sys.exit(3)")
    code = redacted_log.main(["--logs", str(logs), "fixtures-live", "--", sys.executable, "-c", child])
    out = (logs / "fixtures-live.stdout.log").read_text()
    err = (logs / "fixtures-live.stderr.log").read_text()
    assert code == 3
    assert out == "earlier line\npoll https://x/odds?apiKey=<redacted>&a=1\n"
    assert err == "Traceback: https://api.telegram.org/bot<token>/sendMessage\n"


def test_a_command_that_cannot_start_fails_with_its_reason_in_the_error_log(tmp_path):
    code = redacted_log.main(["--logs", str(tmp_path), "bot", "--", str(tmp_path / "missing-python")])
    assert code == 127 and "could not start" in (tmp_path / "bot.stderr.log").read_text()
