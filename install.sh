#!/bin/sh
# Install the agen1 command-line tool.
#   curl -fsSL https://agen1.satym.me/install | sh
# Options (environment variables):
#   AGEN1_EXTRAS=all|pdf|memory|none   optional features to include (default: all)
#   AGEN1_VERSION=0.2.0                pin a version (default: latest)
#   AGEN1_SOURCE=git                   install from the GitHub default branch instead of PyPI
set -eu

REPO="https://github.com/regmisatyam/agen1-research-agent"
EXTRAS="${AGEN1_EXTRAS:-all}"

say() { printf '\033[1magen1:\033[0m %s\n' "$*"; }
die() { printf '\033[31magen1: %s\033[0m\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
  Linux|Darwin) ;;
  *) die "unsupported OS $(uname -s); on Windows use WSL2, or: uv tool install 'agen1[all]'" ;;
esac

if [ "${AGEN1_SOURCE:-pypi}" = "git" ]; then
  base="agen1 @ git+$REPO"
  [ "$EXTRAS" = "none" ] && spec="$base" || spec="agen1[$EXTRAS] @ git+$REPO"
else
  spec="agen1"
  [ "$EXTRAS" != "none" ] && spec="agen1[$EXTRAS]"
  [ -n "${AGEN1_VERSION:-}" ] && spec="$spec==$AGEN1_VERSION"
fi

# uv gives agen1 its own isolated Python (3.11+ is downloaded if missing), like pipx but faster.
if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"
  else
    say "installing uv (Python tool manager) ..."
    command -v curl >/dev/null 2>&1 || die "curl is required"
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null \
      || die "could not install uv; install it from https://docs.astral.sh/uv/ and re-run"
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
fi

say "installing $spec ..."
uv tool install --force --python '>=3.11' "$spec"

bin_dir="$(uv tool dir --bin 2>/dev/null || echo "$HOME/.local/bin")"
case ":$PATH:" in
  *":$bin_dir:"*) ;;
  *) uv tool update-shell >/dev/null 2>&1 || true
     say "added $bin_dir to your PATH; open a new terminal (or run: export PATH=\"$bin_dir:\$PATH\")" ;;
esac

# A settings file to fill in, used from every directory. An existing one is never touched.
config="$HOME/.agen1/.env"
if [ ! -f "$config" ]; then
  mkdir -p "$HOME/.agen1"
  if curl -fsSL https://raw.githubusercontent.com/regmisatyam/agen1-research-agent/master/.env.example -o "$config" 2>/dev/null; then
    chmod 600 "$config"
    say "created $config: set AGEN1_BASE_URL, AGEN1_MODEL and any API keys there"
  else
    rm -f "$config"
  fi
fi

say "done. Try:"
echo "  agen1 --version"
echo "  agen1 doctor          # check your model server and keys in ~/.agen1/.env"
echo "  agen1                 # interactive session"
