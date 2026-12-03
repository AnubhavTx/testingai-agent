# Chinook support-agent demo — common commands.
# Run `just` (or `just --list`) to see everything.

set dotenv-load := true          # load .env so recipes inherit LANGSMITH_* etc.

db := "data/chinook.sqlite"

# List available recipes
default:
    @just --list

# ── setup ────────────────────────────────────────────────────────────────

# Install / sync dependencies (uv)
install:
    uv sync

# ── evals ────────────────────────────────────────────────────────────────

# Regenerate data/evals/support_evals.jsonl from its Python source
build-evals:
    uv run scripts/build_evals.py
    @echo "→ JSONL rebuilt. Push it to LangSmith with: just upload-evals --replace"

# Push the eval set to LangSmith — `just upload-evals --replace` to recreate
upload-evals *args:
    @echo "→ pushing data/evals/support_evals.jsonl — run 'just build-evals' first if you changed evals.py"
    uv run scripts/upload_evals.py {{args}}

# Run the agent over the dataset → a scored LangSmith experiment (T6.4).
#   just run-evals                              # production config (scoped + middleware)
#   just run-evals --variant naive              # the raw-SQL tool layer (D19 matrix)
#   just run-evals --split easy                 # cheaper subset
#   just run-evals --list-variants              # show configs and exit
# (--group research supplies langchain-community for the naive tool layer)
run-evals *args:
    uv run --group research scripts/run_evals.py {{args}}

# ── data ─────────────────────────────────────────────────────────────────

# Open a SQLite shell on the Chinook database
db:
    sqlite3 {{db}}

# Print the Chinook schema
db-schema:
    sqlite3 {{db}} .schema

# Build the catalog embedding index (T3.2 / D8). Local OSS, offline, no key;
# idempotent — pass --force to rebuild:  just build-index --force
build-index *args:
    uv run scripts/build_catalog_index.py {{args}}

# Restore a clean disposable DB copy (D6) — run between demo runs so
# update_account writes start from a pristine state. Never touches {{db}}.
reset-db:
    uv run python -c "from chinook_agent import db; print('reset →', db.reset_disposable_db())"

# ── dev ──────────────────────────────────────────────────────────────────

# Lint with ruff (config in pyproject.toml; shared verbatim with CI — D13/T9.3)
lint:
    uv run ruff check .

# Auto-format with ruff
fmt:
    uv run ruff format .

# Type-check chinook_agent/ with mypy (config in pyproject.toml)
typecheck:
    uv run mypy

# Full local quality gate: lint + typecheck + tests (what CI will run — T9.3)
check: lint typecheck
    uv run --group research pytest -q

# ── worktrees (one VS Code window per Linear ticket) ───────────────────────

# Resolve paths from the MAIN worktree so these recipes work no matter which
# worktree you run them from (just executes recipes in the justfile's own dir,
# so a bare `../trees` would nest wrongly when invoked from inside a worktree).
mainwt := `git worktree list --porcelain | sed -n '1s/^worktree //p'`
treesdir := parent_directory(mainwt) / "trees"

# Create a worktree for a ticket and open it in VS Code.
#   branch — Linear's "Copy git branch name" value (the new branch, cut from main)
#   slug   — short dir name; the worktree lands at <repo-parent>/trees/<slug>
#   port   — langgraph dev's default is 2024; pass 2025+ for each *additional*
#            concurrent Studio so parallel worktrees don't clash on the port
# Copies the main worktree's .env across (gitignored, so it won't travel) + uv sync.
#
# Example (a second window, so a non-default port):
#   just tree feature/get-invoices-tool get-invoices 2025
tree branch slug port="2024":
    git worktree add -b {{branch}} "{{treesdir}}/{{slug}}" main
    cp "{{mainwt}}/.env" "{{treesdir}}/{{slug}}/.env" 2>/dev/null || true
    cd "{{treesdir}}/{{slug}}" && uv sync --quiet   # --quiet: skip the package-install dump that buried the "ready" line
    code "{{treesdir}}/{{slug}}"
    @echo "→ {{treesdir}}/{{slug}} ready. Studio: langgraph dev --port {{port}}"

# List active worktrees (oversight: what's open right now).
# Shows each tree's path *relative to the repo parent* — so you can see at a
# glance which live under trees/ and which are siblings — plus working-tree
# state (clean/dirty) and how many commits it sits ahead of main.
trees:
    #!/usr/bin/env bash
    set -uo pipefail
    parent="$(dirname "{{mainwt}}")"
    printf "%-26s %-7s %5s  %s\n" "PATH" "STATE" "AHEAD" "BRANCH"
    branch="(detached)"
    while read -r key val; do
      case "$key" in
        worktree) path="$val"; branch="(detached)" ;;
        branch)   branch="${val#refs/heads/}" ;;
        "")
          rel="${path#$parent/}"
          [ "$path" = "{{mainwt}}" ] && rel="$rel (main)"
          if [ -n "$(git -C "$path" status --porcelain 2>/dev/null)" ]; then state="dirty"; else state="clean"; fi
          ahead="$(git -C "$path" rev-list --count main..HEAD 2>/dev/null || echo '?')"
          printf "%-26s %-7s %5s  %s\n" "$rel" "$state" "$ahead" "$branch"
          ;;
      esac
    done < <(git worktree list --porcelain)

# Remove a finished worktree once its PR is merged: `just untree get-invoices`
untree slug:
    git worktree remove "{{treesdir}}/{{slug}}"
    @echo "removed {{treesdir}}/{{slug}} — branch still exists; delete with: git branch -d <branch>"

# ── studio ─────────────────────────────────────────────────────────────────

# Launch LangGraph Studio locally (langgraph dev). Default port 2024; pass
# 2025+ for additional concurrent Studios:  just studio 2025
# In Studio, set customer_id in the run's "Context" panel to pick the session
# customer (e.g. {"customer_id": 23}); traces flow to LangSmith EU via .env.
studio port="2024":
    uv run --group research langgraph dev --port {{port}}

# Reset Studio to a clean slate, then relaunch: stop any running server, wipe
# local threads/checkpoints (.langgraph_api/), and restore the disposable DB.
#   just studio-fresh [port]
studio-fresh port="2024": reset-db
    -pkill -f "langgraph dev"
    rm -rf .langgraph_api/
    sleep 1
    @echo "→ fresh slate (server stopped, .langgraph_api wiped, DB reset) — launching Studio"
    just studio {{port}}
