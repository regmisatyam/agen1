"""Write the Homebrew formula for an agen1 release on PyPI.

    python packaging/homebrew_formula.py 0.2.0 > Formula/agen1.rb   (in the tap repository)

The formula installs agen1 with PDF reading (pypdf) into its own virtualenv. Long-term memory
(mem0, fastembed, onnxruntime) is left out: too heavy to package for Homebrew."""
import json
import sys
from urllib.request import urlopen

PYPDF_BELOW = (7,)  # pyproject.toml: pypdf>=5,<7


def pypi(name, version=None):
    url = f"https://pypi.org/pypi/{name}/{version + '/' if version else ''}json"
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def sdist(data):
    found = [u for u in data["urls"] if u["packagetype"] == "sdist"]
    if not found:
        raise SystemExit(f"{data['info']['name']} {data['info']['version']} has no source distribution on PyPI")
    return found[0]["url"], found[0]["digests"]["sha256"]


def newest_pypdf():
    releases = pypi("pypdf")["releases"]
    def key(v):
        return tuple(int(p) for p in v.split("."))
    usable = [v for v in releases if v.replace(".", "").isdigit() and key(v) < PYPDF_BELOW and not all(f.get("yanked") for f in releases[v])]
    return max(usable, key=key)


def resource(name, version=None):
    url, sha = sdist(pypi(name, version))
    return f'''  resource "{name}" do
    url "{url}"
    sha256 "{sha}"
  end
'''


def formula(version):
    url, sha = sdist(pypi("agen1", version))
    # Homebrew builds without fetching build tools, so the build backends come first:
    # flit-core builds pypdf, setuptools builds agen1.
    resources = "\n".join([resource("flit-core"), resource("setuptools"), resource("pypdf", newest_pypdf())])
    return f'''class Agen1 < Formula
  include Language::Python::Virtualenv

  desc "Autonomous research agent: literature, experiments, benchmarks, and a cited paper"
  homepage "https://agen1.satym.me"
  url "{url}"
  sha256 "{sha}"
  license "GPL-3.0-only"

  depends_on "python@3.13"

{resources}
  def install
    virtualenv_install_with_resources
  end

  def caveats
    <<~EOS
      Put your model server and keys in ~/.agen1/.env, then run: agen1 doctor
      Long-term memory (mem0) is not included in the Homebrew package.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/agen1 --version")
  end
end
'''


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: homebrew_formula.py VERSION")
    sys.stdout.write(formula(sys.argv[1]))
