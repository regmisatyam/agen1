import io
from contextlib import redirect_stdout

from agen1 import __version__
from agen1.cli import main


def test_version_flags():
    for flag in ('--version', '-V', 'version'):
        out = io.StringIO()
        with redirect_stdout(out):
            assert main([flag]) == 0
        assert out.getvalue().strip() == f'agen1 {__version__}'
