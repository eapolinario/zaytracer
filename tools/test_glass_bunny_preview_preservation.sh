#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

tmpdir=$(mktemp -d)
had_original=0

if [ -f image.ppm ]; then
	cp image.ppm "$tmpdir/image.ppm"
	had_original=1
fi

cleanup() {
	status=$?
	trap - EXIT HUP INT TERM
	rm -f image.ppm
	if [ "$had_original" -eq 1 ]; then
		cp "$tmpdir/image.ppm" image.ppm
	fi
	rm -rf "$tmpdir"
	exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'glass-bunny-preview-preservation-sentinel\n' > image.ppm
cp image.ppm "$tmpdir/sentinel.ppm"

make glass-bunny-smoke
cmp "$tmpdir/sentinel.ppm" image.ppm
printf 'PASS: glass-bunny-smoke success restored image.ppm\n'

failure_log="$tmpdir/failure.log"
if make glass-bunny-smoke GLASS_BUNNY_WIDTH=not-a-number >"$failure_log" 2>&1; then
	cat "$failure_log"
	echo 'FAIL: glass-bunny-smoke unexpectedly succeeded with an invalid build width' >&2
	exit 1
fi
cat "$failure_log"
cmp "$tmpdir/sentinel.ppm" image.ppm
printf 'PASS: glass-bunny-smoke failure restored image.ppm\n'
