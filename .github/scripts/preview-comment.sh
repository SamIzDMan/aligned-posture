#!/usr/bin/env bash
# Create or update the sticky preview comment on pull requests.
# TRIGGER_PR   one pull request (open comment, or "removed" when closed)
# COMMENT_OPEN when 1, refresh the comment on every open same-repo pull request
set -euo pipefail

REPO=${REPO:-${GITHUB_REPOSITORY:-}}
TRIGGER_PR=${TRIGGER_PR:-}
COMMENT_OPEN=${COMMENT_OPEN:-0}
DRY_RUN=${DRY_RUN:-0}
MARKER='<!-- aligned-pages-preview -->'
BASE='https://samizdman.github.io/aligned-posture'

if [[ ! "$REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  echo "REPO must be owner/name." >&2
  exit 1
fi

if [[ "$DRY_RUN" != "1" && -z "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]]; then
  echo "GH_TOKEN is required." >&2
  exit 1
fi

body_for() {
  local num=$1 state=$2 merged=$3 sha=$4
  local short="" url="${BASE}/pr-${num}/"
  if [[ "$sha" =~ ^[0-9a-f]{7,40}$ ]]; then
    short=${sha:0:7}
  fi
  if [[ "$state" == "OPEN" ]]; then
    cat <<EOF
${MARKER}
**Preview:** ${url}${short:+ (\`${short}\`)}

Each push to this pull request refreshes the preview. [Dev](${BASE}/dev/) is \`main\`. [Production](${BASE}/) is the latest \`v*\` tag. Publishing can take about a minute.
EOF
  elif [[ "$merged" == "true" ]]; then
    cat <<EOF
${MARKER}
Merged. This preview was removed. \`main\` is on [dev](${BASE}/dev/). Production stays on the latest \`v*\` tag until a release is published.
EOF
  else
    cat <<EOF
${MARKER}
Closed. This preview was removed.
EOF
  fi
}

upsert() {
  local num=$1 state=$2 merged=$3 sha=$4
  local body id current
  body=$(body_for "$num" "$state" "$merged" "$sha")
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '--- #%s ---\n%s\n' "$num" "$body"
    return 0
  fi
  id=$(gh api --paginate "/repos/${REPO}/issues/${num}/comments" \
    --jq ".[] | select(.body | contains(\"${MARKER}\")) | .id" | head -n 1 || true)
  if [[ -z "$id" ]]; then
    jq -n --arg body "$body" '{body:$body}' \
      | gh api --method POST --input - "/repos/${REPO}/issues/${num}/comments" >/dev/null
    echo "Commented on #$num"
    return 0
  fi
  current=$(gh api "/repos/${REPO}/issues/comments/${id}" --jq .body)
  if [[ "$current" == "$body" ]]; then
    echo "Comment on #$num is current"
    return 0
  fi
  jq -n --arg body "$body" '{body:$body}' \
    | gh api --method PATCH --input - "/repos/${REPO}/issues/comments/${id}" >/dev/null
  echo "Updated comment on #$num"
}

comment_one() {
  local num=$1 json state merged sha
  if [[ ! "$num" =~ ^[0-9]+$ ]]; then
    echo "Invalid pull request number '$num'." >&2
    exit 1
  fi
  if [[ "$DRY_RUN" == "1" && -n "${DRY_STATE:-}" ]]; then
    upsert "$num" "$DRY_STATE" "${DRY_MERGED:-false}" "${DRY_SHA:-}"
    return 0
  fi
  json=$(gh pr view "$num" --repo "$REPO" --json state,mergedAt,isCrossRepository,headRefOid)
  if [[ $(jq -r '.isCrossRepository' <<<"$json") == "true" ]]; then
    echo "Skipping fork pull request #$num"
    return 0
  fi
  state=$(jq -r '.state' <<<"$json")
  sha=$(jq -r '.headRefOid' <<<"$json")
  merged=false
  if [[ "$state" == "MERGED" || $(jq -r '.mergedAt' <<<"$json") != "null" ]]; then
    merged=true
    state=CLOSED
  fi
  upsert "$num" "$state" "$merged" "$sha"
}

if [[ -n "$TRIGGER_PR" ]]; then
  comment_one "$TRIGGER_PR"
fi

if [[ "$COMMENT_OPEN" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "Would refresh open pull request comments."
  else
    if ! nums=$(gh api --paginate "/repos/${REPO}/pulls?state=open&base=main&per_page=100" \
      --jq ".[] | select(.head.repo.full_name == \"${REPO}\") | .number"); then
      echo "Could not list open pull requests." >&2
      exit 1
    fi
    while IFS= read -r num || [[ -n "$num" ]]; do
      [[ -z "$num" ]] && continue
      comment_one "$num"
    done <<< "$nums"
  fi
fi
