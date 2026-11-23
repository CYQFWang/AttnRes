#!/usr/bin/env bash
# Grep tracked files for common secret patterns; writes logs/secret_scan.txt; exit 1 if anything matches.
cd "$(dirname "$0")/.."
pat='(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[bap]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|(password|passwd|secret|api[_-]?key)\s*[:=]\s*["'"'"'][^"'"'"' ]{6,})'
hits=$(git ls-files -z | xargs -0 grep -I -n -E -i "$pat" 2>/dev/null | grep -v "scripts/secret_scan.sh")
{ echo "secret scan $(date -u '+%F %T') UTC on commit $(git rev-parse --short HEAD)"; echo "pattern: $pat"; if [ -z "$hits" ]; then echo "RESULT: no matches"; else echo "RESULT: MATCHES"; echo "$hits"; fi; } > logs/secret_scan.txt
cat logs/secret_scan.txt | tail -3
[ -z "$hits" ]
