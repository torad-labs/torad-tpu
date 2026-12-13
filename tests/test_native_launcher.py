"""Exercise the Linux launcher's process contract, not the spelling of its C template."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.build_binary import DEFAULT_V5P_LIBTPU_INIT_ARGS, build_native_launcher

# A main function records exactly the process the serving CLI receives. The
# marker module is discoverable only through a .pth entry in the supplied site.
_ENTRY_POINT = """
import json
import os
import signal
import sys
from site_marker import marker

def main(args):
    print(json.dumps({
        "args": args,
        "flags": os.environ.get("LIBTPU_INIT_ARGS"),
        "isolated": sys.flags.isolated,
        "marker": marker,
        "pipe_ignored": signal.getsignal(signal.SIGPIPE) == signal.SIG_IGN,
        "interrupt_handled": signal.getsignal(signal.SIGINT) == signal.default_int_handler,
    }))
    return 0
"""


@unittest.skipUnless(sys.platform == "linux", "the production launcher uses /proc/self/exe and ELF")
class NativeLauncherTest(unittest.TestCase):
    def test_cli_receives_flags_signals_arguments_and_site_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            cli = bundle / "lib_so" / "torad_tpu"
            cli.mkdir(parents=True)
            (cli / "__init__.py").touch()
            (cli / "cli.py").write_text(_ENTRY_POINT)
            site = root / "site"
            modules = site / "additional"
            modules.mkdir(parents=True)
            (site / "extra.pth").write_text("additional\n")
            (modules / "site_marker.py").write_text("marker = 73\n")
            launcher = build_native_launcher(bundle)
            args = ["--model", "some path", "--port", "8090"]
            for settings, expected in (
                ({}, DEFAULT_V5P_LIBTPU_INIT_ARGS),
                ({"TORAD_TPU_XLA_PRESET": "custom"}, None),
                ({"TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS": "1"}, None),
                ({"LIBTPU_INIT_ARGS": "explicit"}, "explicit"),
            ):
                with self.subTest(settings=settings):
                    result = subprocess.run(
                        [launcher, *args], cwd=root, capture_output=True, text=True, check=True,
                        env={"PATH": os.defpath, "TORAD_TPU_SITE_PACKAGES": str(site), **settings},
                    )
                    self.assertEqual(json.loads(result.stdout), {
                        "args": args, "flags": expected, "isolated": 1, "marker": 73,
                        "pipe_ignored": True, "interrupt_handled": True,
                    })
