#!/usr/bin/env bash
# filemap - prints a full tree-like map from current directory
# with git last-updated date per file
#
# usage: ./file_map_script.sh [path] [--all] [--no-git]
#                             [--from dd-mm-yyyy]
#                             [--ext PATTERN ...] [--compact]
#
#   --ext PATTERN  Filter to files whose name ends with PATTERN.
#                  Repeatable, or comma-separated: --ext .py,.md
#                  Suffix match, so all of these work:
#                     .py          -> any Python file
#                     trainer.py   -> base_trainer.py, ssl_simclr_trainer.py, ...
#                     .md          -> any Markdown file
#
#   --compact      Emit the compact "brace" form instead of the tree, e.g.:
#                     experiments/experiment_runner.py
#                     src/{data/datasets/ssl.py,evaluation/knn.py,models/{pooled_encoder.py,ssl/simclr.py}}
#
# example: ./file_map_script.sh
# example: ./file_map_script.sh src
# example: ./file_map_script.sh . --all
# example: ./file_map_script.sh . --no-git
# example: ./file_map_script.sh . --from 01-03-2024
# example: ./file_map_script.sh . --ext .py
# example: ./file_map_script.sh . --ext .py,.md --from 01-06-2024
# example: ./file_map_script.sh . --ext trainer.py --compact
# example: ./file_map_script.sh src --ext .py --compact --from 08-12-2026

ROOT="."
SHOW_ALL=0
SHOW_GIT=1
COMPACT=0
FILE_EXT_PATTERNS=()
FROM_DATE_RAW=""
FROM_DATE=""   # normalised to YYYY-MM-DD for lexicographic compare

# Parse args (while/shift so we can support `--from DATE` and `--from=DATE`)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all)       SHOW_ALL=1 ;;
    --no-git)    SHOW_GIT=0 ;;
    --compact)   COMPACT=1 ;;
    --from)
      shift
      [[ $# -gt 0 ]] || { echo "ERROR: --from requires a date (dd-mm-yyyy)" >&2; exit 1; }
      FROM_DATE_RAW="$1"
      ;;
    --from=*)   FROM_DATE_RAW="${1#--from=}" ;;
    --ext)
      shift
      [[ $# -gt 0 ]] || { echo "ERROR: --ext requires a pattern" >&2; exit 1; }
      IFS=',' read -ra _exts <<< "$1"
      FILE_EXT_PATTERNS+=("${_exts[@]}")
      ;;
    --ext=*)
      IFS=',' read -ra _exts <<< "${1#--ext=}"
      FILE_EXT_PATTERNS+=("${_exts[@]}")
      ;;
    --*)
      echo "Unknown flag: $1" >&2
      exit 1
      ;;
    *)
      ROOT="$1"
      ;;
  esac
  shift
done

# Validate + normalise dd-mm-yyyy -> yyyy-mm-dd
if [[ -n "$FROM_DATE_RAW" ]]; then
  if [[ ! "$FROM_DATE_RAW" =~ ^([0-2][0-9]|3[01])-(0[1-9]|1[0-2])-([0-9]{4})$ ]]; then
    echo "ERROR: --from expects dd-mm-yyyy, got: $FROM_DATE_RAW" >&2
    exit 1
  fi
  FROM_DATE="${BASH_REMATCH[3]}-${BASH_REMATCH[2]}-${BASH_REMATCH[1]}"
fi

# Files/folders to ignore in the tree output
IGNORE_PATTERNS=(
  ".vscode"
  ".venv"
  "*cache"
  ".git"
  "__pycache__"
  "*.pyc"
  "*_review.md"
  "*.egg-info"
  ".DS_Store"
  "node_modules"
  "*.ogg"
  "*.npy"
)

# Cache: is this a git repo?
IN_GIT=0
if (( SHOW_GIT == 1 )) && git rev-parse --git-dir >/dev/null 2>&1; then
  IN_GIT=1
fi

# --- helpers ---------------------------------------------------------------

is_ignored() {
  local name="$1" pat
  (( SHOW_ALL == 1 )) && return 1
  for pat in "${IGNORE_PATTERNS[@]}"; do
    [[ "$name" == $pat ]] && return 0
  done
  return 1
}

has_active_filter() {
  [[ -n "$FROM_DATE" ]] || (( ${#FILE_EXT_PATTERNS[@]} > 0 ))
}

# Suffix match against --ext patterns. No patterns -> pass.
file_matches_ext() {
  local f="$1" name pat
  (( ${#FILE_EXT_PATTERNS[@]} == 0 )) && return 0
  name=$(basename "$f")
  for pat in "${FILE_EXT_PATTERNS[@]}"; do
    [[ "$name" == *"$pat" ]] && return 0
  done
  return 1
}

# Last-known modification date as YYYY-MM-DD.
# Prefers git commit date when available, falls back to filesystem mtime.
file_ymd() {
  local f="$1" d=""
  if (( IN_GIT == 1 )); then
    d=$(git log -1 --format=%cs -- "$f" 2>/dev/null || true)
  fi
  if [[ -z "$d" ]]; then
    d=$(stat -c %y "$f" 2>/dev/null | cut -d' ' -f1)     # GNU
    [[ -z "$d" ]] && d=$(stat -f %Sm -t %Y-%m-%d "$f" 2>/dev/null || true)  # BSD/macOS
  fi
  printf '%s' "$d"
}

# True if file passes the --from filter (or no filter set).
file_matches_date() {
  local f="$1"
  [[ -z "$FROM_DATE" ]] && return 0
  local d
  d=$(file_ymd "$f")
  [[ -z "$d" ]] && return 1
  [[ "$d" < "$FROM_DATE" ]] && return 1
  return 0
}

file_matches_all() {
  file_matches_ext  "$1" || return 1
  file_matches_date "$1" || return 1
  return 0
}

# Recursive: does this dir contain at least one non-ignored file passing filters?
dir_has_match() {
  local dir="$1" e name
  shopt -s nullglob dotglob
  for e in "$dir"/* "$dir"/.*; do
    name=$(basename "$e")
    [[ "$name" == "." || "$name" == ".." ]] && continue
    is_ignored "$name" && continue
    if [ -d "$e" ] && [ ! -L "$e" ]; then
      dir_has_match "$e" && return 0
    else
      file_matches_all "$e" && return 0
    fi
  done
  return 1
}

git_date() {
  local file="$1"
  (( IN_GIT == 0 )) && return

  local date
  date=$(git log -1 --format=%ci -- "$file" 2>/dev/null)

  if [[ -z "$date" ]]; then
    if git ls-files --error-unmatch "$file" >/dev/null 2>&1; then
      echo -n " [tracked, no commit?]"
    else
      echo -n " [untracked]"
    fi
    return
  fi

  local dirty=""
  if ! git diff --quiet -- "$file" 2>/dev/null; then
    dirty="*"
  elif ! git diff --cached --quiet -- "$file" 2>/dev/null; then
    dirty="*"
  fi

  echo -n " [$date$dirty]"
}

# --- compact (brace) output ------------------------------------------------
# build_node PATH     -> "name" or "name/<children>" for a directory
# build_children DIR  -> "<single>" for 1 child, "{a,b,...}" for many

build_node() {
  local path="$1" name
  name=$(basename "$path")
  if [ ! -d "$path" ] || [ -L "$path" ]; then
    printf '%s' "$name"
    return
  fi
  local inner
  inner=$(build_children "$path")
  if [[ -z "$inner" ]]; then
    printf '%s' "$name"
  else
    printf '%s/%s' "$name" "$inner"
  fi
}

build_children() {
  local dir="$1"
  local -a entries=()
  shopt -s nullglob dotglob
  mapfile -t entries < <(printf "%s\n" "$dir"/* "$dir"/.* 2>/dev/null | sort -u | grep -v -E "/\.$|/\.\.$")

  local -a children=()
  local e name
  for e in "${entries[@]}"; do
    name=$(basename "$e")
    is_ignored "$name" && continue
    if [ -d "$e" ] && [ ! -L "$e" ]; then
      dir_has_match "$e" && children+=("$e")
    else
      file_matches_all "$e" && children+=("$e")
    fi
  done

  local n=${#children[@]}
  (( n == 0 )) && return
  if (( n == 1 )); then
    build_node "${children[0]}"
    return
  fi
  local -a parts=()
  local c
  for c in "${children[@]}"; do
    parts+=("$(build_node "$c")")
  done
  local IFS=','
  printf '{%s}' "${parts[*]}"
}

# --- tree output -----------------------------------------------------------

print_map() {
  local dir="$1" prefix="$2"

  local entries=()
  shopt -s nullglob dotglob
  mapfile -t entries < <(printf "%s\n" "$dir"/* "$dir"/.* 2>/dev/null | sort -u | grep -v -E "/\.$|/\.\.$")

  local filtered=()
  local entry name
  for entry in "${entries[@]}"; do
    name=$(basename "$entry")
    is_ignored "$name" && continue

    if [ -d "$entry" ] && [ ! -L "$entry" ]; then
      # Prune empty branches only when a filter is active
      if has_active_filter && ! dir_has_match "$entry"; then
        continue
      fi
    else
      file_matches_all "$entry" || continue
    fi
    filtered+=("$entry")
  done

  local total=${#filtered[@]}
  local i=0
  for entry in "${filtered[@]}"; do
    ((i++))
    name=$(basename "$entry")
    local connector="├──"
    local next_prefix="│ "
    (( i == total )) && { connector="└──"; next_prefix=" "; }

    if [ -d "$entry" ] && [ ! -L "$entry" ]; then
      echo "${prefix}${connector} ${name}/"
      print_map "$entry" "${prefix}${next_prefix}"
    else
      local suffix=""
      (( SHOW_GIT == 1 )) && suffix=$(git_date "$entry")
      echo "${prefix}${connector} ${name}${suffix}"
    fi
  done
}

# --- header + dispatch -----------------------------------------------------

header="${ROOT}/"
(( SHOW_ALL == 1 )) && header="${ROOT}/ [ALL FILES]"
[[ -n "$FROM_DATE" ]] && header+=" [modified >= ${FROM_DATE_RAW}]"
if (( ${#FILE_EXT_PATTERNS[@]} > 0 )); then
  _joined=$(IFS=','; echo "${FILE_EXT_PATTERNS[*]}")
  header+=" [ext: ${_joined}]"
fi
echo "$header"

if (( COMPACT == 1 )); then
  # Gather root children (respecting filters + ignores)
  root_entries=()
  shopt -s nullglob dotglob
  mapfile -t root_entries < <(printf "%s\n" "$ROOT"/* "$ROOT"/.* 2>/dev/null | sort -u | grep -v -E "/\.$|/\.\.$")

  root_children=()
  for e in "${root_entries[@]}"; do
    name=$(basename "$e")
    is_ignored "$name" && continue
    if [ -d "$e" ] && [ ! -L "$e" ]; then
      dir_has_match "$e" && root_children+=("$e")
    else
      file_matches_all "$e" && root_children+=("$e")
    fi
  done

  if (( ${#root_children[@]} == 0 )); then
    echo "(no matching files)"
    exit 0
  fi

  parts=()
  for e in "${root_children[@]}"; do
    parts+=("$(build_node "$e")")
  done
  printf '%s\n' "${parts[*]}"
else
  print_map "$ROOT" ""
fi
