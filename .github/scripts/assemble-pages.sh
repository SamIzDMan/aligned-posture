#!/usr/bin/env bash
# Build one Pages tree:
#   _site/           production (latest v* tag, an explicit prod ref, or main)
#   _site/dev/       main
#   _site/pr-<n>/    every open pull request from this repository
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

OUT_DIR=${OUT_DIR:-"$ROOT/_site"}
if [[ "$OUT_DIR" != /* ]]; then
  OUT_DIR="$ROOT/$OUT_DIR"
fi
case "$OUT_DIR" in
  ""|/|"$ROOT")
    echo "Refusing to assemble into '$OUT_DIR'." >&2
    exit 1
    ;;
esac

EVENT_NAME=${EVENT_NAME:-}
REF_TYPE=${REF_TYPE:-}
REF_NAME=${REF_NAME:-}
RELEASE_TAG=${RELEASE_TAG:-}
PROD_REF_INPUT=${PROD_REF_INPUT:-}
UPSTREAM_EVENT=${UPSTREAM_EVENT:-}
UPSTREAM_BRANCH=${UPSTREAM_BRANCH:-}
UPSTREAM_SHA=${UPSTREAM_SHA:-}
GITHUB_REPOSITORY=${GITHUB_REPOSITORY:-}
SKIP_FETCH=${SKIP_FETCH:-}
# gh refuses to run in Actions unless GH_TOKEN is set. GITHUB_TOKEN is always present there.
export GH_TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"

export GIT_TERMINAL_PROMPT=0

ref_ok() {
  local ref=$1
  [[ "$ref" =~ ^[A-Za-z0-9._/-]+$ ]] || return 1
  [[ "$ref" == *..* || "$ref" == /* ]] && return 1
  git rev-parse --verify --quiet --end-of-options "${ref}^{commit}" >/dev/null
}

latest_release_tag() {
  git tag --list 'v*' | grep -E '^v[0-9]' | sort -V | tail -n 1 || true
}

fetch_refs() {
  git fetch --prune --tags origin '+refs/heads/main:refs/remotes/origin/main'
}

resolve_main_tree() {
  if git rev-parse --verify --quiet --end-of-options 'origin/main^{commit}' >/dev/null; then
    printf '%s\n' origin/main
  elif git rev-parse --verify --quiet --end-of-options 'main^{commit}' >/dev/null; then
    printf '%s\n' main
  else
    echo "Could not find main." >&2
    exit 1
  fi
}

# Print a tree-ish for a user-facing ref (main, tag, branch, or SHA).
resolve_tree() {
  local ref=$1
  if [[ "$ref" == "main" ]]; then
    printf '%s\n' "$MAIN_TREE"
    return 0
  fi
  if ref_ok "$ref"; then
    printf '%s\n' "$ref"
    return 0
  fi
  if ref_ok "origin/$ref"; then
    printf '%s\n' "origin/$ref"
    return 0
  fi
  return 1
}

ensure_ref() {
  local ref=$1
  if resolve_tree "$ref" >/dev/null; then
    return 0
  fi
  if [[ "$SKIP_FETCH" == "1" || ! "$ref" =~ ^[A-Za-z0-9._/-]+$ || "$ref" == *..* ]]; then
    return 1
  fi
  git fetch --no-tags origin "refs/heads/${ref}:refs/remotes/origin/${ref}" || true
  git fetch --no-tags origin "refs/tags/${ref}:refs/tags/${ref}" || true
  resolve_tree "$ref" >/dev/null
}

promote_tag() {
  local branch=$1 sha=$2 event=$3
  local pointed=""
  branch=${branch#refs/tags/}
  if [[ "$branch" =~ ^v[0-9] ]] && ref_ok "refs/tags/$branch"; then
    printf '%s\n' "$branch"
    return 0
  fi
  if [[ "$sha" =~ ^[0-9a-f]{40}$ ]]; then
    pointed=$(git tag --points-at "$sha" 2>/dev/null | grep -E '^v[0-9]' | sort -V | tail -n 1 || true)
    if [[ -n "$pointed" ]]; then
      printf '%s\n' "$pointed"
      return 0
    fi
  fi
  if [[ "$event" == "release" && "$GITHUB_REPOSITORY" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    local latest=""
    latest=$(gh api "repos/${GITHUB_REPOSITORY}/releases/latest" --jq '.tag_name' 2>/dev/null || true)
    if [[ "$latest" =~ ^v[0-9] ]]; then
      printf '%s\n' "$latest"
    fi
  fi
}

choose_prod_ref() {
  local candidate="" promoted=""
  case "$EVENT_NAME" in
    workflow_dispatch)
      candidate=$PROD_REF_INPUT
      ;;
    release)
      candidate=$RELEASE_TAG
      if [[ ! "$candidate" =~ ^v[0-9] ]]; then
        echo "Release tag '$candidate' is not a v* version." >&2
        exit 1
      fi
      ;;
    push)
      if [[ "$REF_TYPE" == "tag" ]]; then
        candidate=$REF_NAME
        if [[ ! "$candidate" =~ ^v[0-9] ]]; then
          echo "Tag '$candidate' is not a version tag. Production stays on the latest v* tag." >&2
          candidate=""
        fi
      fi
      ;;
    workflow_run)
      case "$UPSTREAM_EVENT" in
        push|release)
          promoted=$(promote_tag "$UPSTREAM_BRANCH" "$UPSTREAM_SHA" "$UPSTREAM_EVENT")
          candidate=$promoted
          ;;
        pull_request|"")
          candidate=""
          ;;
        *)
          echo "Unexpected upstream event '$UPSTREAM_EVENT'." >&2
          exit 1
          ;;
      esac
      ;;
    pull_request)
      candidate=""
      ;;
    *)
      echo "Unsupported event '$EVENT_NAME'." >&2
      exit 1
      ;;
  esac

  if [[ -z "$candidate" ]]; then
    candidate=$(latest_release_tag)
    candidate=${candidate:-main}
  fi

  if ! ensure_ref "$candidate"; then
    echo "Prod ref '$candidate' does not resolve to a commit." >&2
    exit 1
  fi
  printf '%s\n' "$candidate"
}

extract_tree() {
  local tree=$1 dest=$2
  mkdir -p "$dest"
  git archive --format=tar "$tree" | tar -x -C "$dest"
  rm -rf "$dest/.github"
  stamp_asset_versions "$tree" "$dest"
}

stamp_asset_versions() {
  local tree=$1 dest=$2 sha
  sha=$(git rev-parse --short=12 "$tree" 2>/dev/null || true)
  [[ -n "$sha" && -f "$dest/index.html" ]] || return 0
  # Query strings keep prod, dev, and preview paths relative while forcing a refresh.
  sed -i -E "s#(href=\"\\./(base|style)\\.css)\"#\\1?v=${sha}\"#; s#(src=\"\\./app\\.js)\"#\\1?v=${sha}\"#" "$dest/index.html"
}

clear_reserved_paths() {
  local dir base
  rm -rf "${OUT_DIR:?}/dev"
  shopt -s nullglob
  for dir in "$OUT_DIR"/pr-[0-9]*; do
    base=$(basename "$dir")
    if [[ -d "$dir" && "$base" =~ ^pr-[0-9]+$ ]]; then
      rm -rf "$dir"
    fi
  done
  shopt -u nullglob
}

collect_open_prs() {
  if [[ -v PR_PREVIEWS ]]; then
    printf '%s\n' "$PR_PREVIEWS"
    return 0
  fi
  if [[ ! "$GITHUB_REPOSITORY" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    echo "GITHUB_REPOSITORY must be owner/name." >&2
    return 1
  fi
  if ! command -v gh >/dev/null || ! command -v jq >/dev/null; then
    echo "gh and jq are required to list pull requests." >&2
    return 1
  fi
  gh api --paginate \
    "/repos/${GITHUB_REPOSITORY}/pulls?state=open&base=main&per_page=100" \
    --jq ".[] | select(.head.repo.full_name == \"${GITHUB_REPOSITORY}\") | \"\(.number):\(.head.sha)\""
}

if [[ "$SKIP_FETCH" != "1" ]]; then
  fetch_refs
fi

MAIN_TREE=$(resolve_main_tree)
PROD_REF=$(choose_prod_ref)
PROD_TREE=$(resolve_tree "$PROD_REF")

rm -rf "${OUT_DIR:?}"
mkdir -p "$OUT_DIR"
extract_tree "$PROD_TREE" "$OUT_DIR"
clear_reserved_paths
extract_tree "$MAIN_TREE" "$OUT_DIR/dev"

SAFE_SW=$(mktemp)
trap 'rm -f "$SAFE_SW"' EXIT
git show "${MAIN_TREE}:sw.js" > "$SAFE_SW"
ISOLATE=0
if ! grep -q 'k !== CACHE_NAME).map' "$SAFE_SW"; then
  ISOLATE=1
fi

apply_isolated_sw() {
  local dest=$1
  [[ "$ISOLATE" == "1" && -f "$dest/sw.js" ]] || return 0
  if grep -q 'k !== CACHE_NAME).map' "$dest/sw.js"; then
    cp "$SAFE_SW" "$dest/sw.js"
    local rel=${dest#"$OUT_DIR"}
    echo "Replaced unsafe service worker in ${rel:-/}"
  fi
}

apply_isolated_sw "$OUT_DIR"
apply_isolated_sw "$OUT_DIR/dev"

if ! PR_LINES=$(collect_open_prs); then
  echo "Could not list pull requests. Leaving the current site in place." >&2
  exit 1
fi

PREVIEWS=()
while IFS= read -r spec || [[ -n "$spec" ]]; do
  [[ -z "$spec" ]] && continue
  num=${spec%%:*}
  rev=${spec#*:}
  if [[ ! "$num" =~ ^[0-9]+$ ]]; then
    echo "Invalid pull request spec '$spec'." >&2
    exit 1
  fi
  dest="$OUT_DIR/pr-$num"
  if [[ -v PR_PREVIEWS ]]; then
    if ! ref_ok "$rev"; then
      echo "Preview rev '$rev' for #$num does not resolve." >&2
      exit 1
    fi
    extract_tree "$rev" "$dest" || exit 1
  else
    if [[ ! "$rev" =~ ^[0-9a-f]{40}$ ]]; then
      echo "Unexpected head SHA for #$num." >&2
      exit 1
    fi
    git fetch --no-tags origin "refs/pull/${num}/head" || exit 1
    extract_tree FETCH_HEAD "$dest" || exit 1
  fi
  apply_isolated_sw "$dest"
  PREVIEWS+=("$num")
  echo "Preview #$num -> /pr-$num/"
done <<< "$PR_LINES"

touch "$OUT_DIR/.nojekyll"

[[ -f "$OUT_DIR/index.html" && -f "$OUT_DIR/dev/index.html" && -f "$OUT_DIR/dev/sw.js" ]]

echo "prod=${PROD_REF} dev=main previews=${PREVIEWS[*]:-none}"

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### Pages publish"
    echo
    echo "| Path | Ref |"
    echo "| --- | --- |"
    echo "| \`/\` | \`$PROD_REF\` |"
    echo "| \`/dev/\` | \`main\` |"
    if [[ ${#PREVIEWS[@]} -eq 0 ]]; then
      echo "| \`/pr-<n>/\` | no open pull requests |"
    else
      for num in "${PREVIEWS[@]}"; do
        echo "| \`/pr-${num}/\` | pull request ${num} |"
      done
    fi
  } >> "$GITHUB_STEP_SUMMARY"
fi
