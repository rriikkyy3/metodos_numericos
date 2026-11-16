#!/bin/bash
set -u

deny() {
  jq -cn --arg r "Bloqueado por hook: AN solo edita tests/. Pídele a Ricardo que haga este cambio: $1" \
    '{hookSpecificOutput:{hookEventName:"PreToolUse",permissionDecision:"deny",permissionDecisionReason:$r}}' 2>/dev/null ||
    printf '%s\n' '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"Bloqueado por hook: AN solo edita tests/. Pídele a Ricardo que haga este cambio."}}'
  exit 0
}

input=$(cat) || deny "(no se pudo leer stdin)"
path=$(printf '%s' "$input" | jq -er '.tool_input.file_path // .tool_input.notebook_path // empty' 2>/dev/null) ||
  deny "(stdin inválido o tool_input sin ruta)"
[ -n "$path" ] || deny "(tool_input sin ruta)"

case "$path" in
  */../* | */./* | ../* | ./* | */.. | */. | .. | .) deny "$path (ruta con segmentos relativos)" ;;
esac

case "$path" in
  /tmp/* | /private/tmp/*) exit 0 ;;
esac

projects="$HOME/.claude/projects/"
rest="${path#"$projects"}"
if [ "$rest" != "$path" ]; then
  slug="${rest%%/*}"
  [ -n "$slug" ] && [ "${rest#"$slug"/memory/}" != "$rest" ] && exit 0
fi

project="${CLAUDE_PROJECT_DIR:-$(printf '%s' "$input" | jq -r '.cwd // empty' 2>/dev/null)}"
[ -n "$project" ] || deny "$path (no se pudo determinar el repo)"

case "$path" in
  /*) abs="$path" ;;
  *) abs="$project/$path" ;;
esac
rel="${abs#"$project"/}"
[ "$rel" != "$abs" ] || deny "$path"

case "$rel" in
  tests/*) exit 0 ;;
esac
deny "$rel"
