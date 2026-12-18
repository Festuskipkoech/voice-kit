#!/usr/bin/env sh
# Writes /data/config.toml from the template if it is missing. If a config is
# already there, checks it with the server itself, so a config that is
# incomplete for this version is reported here and not as a crash later.
#
# The paths below are the ones inside the image. They can be overridden with
# environment variables; that exists so the script can be tested.
set -eu

CONFIG_PATH="${VOICEKIT_CONFIG_PATH:-/data/config.toml}"
TEMPLATE_PATH="${VOICEKIT_TEMPLATE_PATH:-/etc/voicekit/config.template.toml}"
REGISTRY_PATH="${VOICEKIT_REGISTRY_PATH:-/etc/voicekit/models.toml}"
SERVER_BIN="${VOICEKIT_SERVER_BIN:-/app/voicekit-server}"

if [ -f "$CONFIG_PATH" ]; then
    echo "[config-init] config.toml found - checking it..."

    if [ ! -x "$SERVER_BIN" ]; then
        echo "[config-init] WARNING: $SERVER_BIN not found; skipping the check" >&2
        exit 0
    fi

    if output=$("$SERVER_BIN" --check-config --config "$CONFIG_PATH" --registry "$REGISTRY_PATH" 2>&1); then
        echo "[config-init] config.toml is valid"
        exit 0
    fi

    echo "[config-init] ERROR: $CONFIG_PATH does not work with this version of voicekit:" >&2
    echo "$output" | sed 's/^/    /' >&2
    cat >&2 <<HINT

[config-init] A setting may be missing or renamed. To see the template for this version:
    docker compose run --rm --entrypoint cat config-init /etc/voicekit/config.template.toml
Add the setting named above to your config.toml, then start again.
HINT
    exit 1
fi

if [ ! -f "$TEMPLATE_PATH" ]; then
    echo "[config-init] ERROR: template not found: $TEMPLATE_PATH" >&2
    exit 1
fi

echo ""
echo "VOICEKIT - first run. No config.toml found."
echo "Writing defaults to: $CONFIG_PATH"
echo ""
echo "Review these settings before starting the server:"
echo "  [llm] system_prompt - assistant personality"
echo "  [tts] voice - TTS voice (default: af_heart)"
echo "  [server] host / port / max_connections"
echo "  [session_policy] allow_*_override - what clients may change"
echo ""
echo "Edit ./voicekit-data/config.toml then: docker compose up voicekit-server"
echo ""

mkdir -p "$(dirname "$CONFIG_PATH")"
chmod 777 "$(dirname "$CONFIG_PATH")"
cp "$TEMPLATE_PATH" "$CONFIG_PATH"
# The container runs as root; the operator edits this file as themselves.
chmod 666 "$CONFIG_PATH"

echo "[config-init] done."
exit 0
