#!/bin/sh
# Teams app package: manifest.json with the Azure Bot's app id + icons -> pi-chan-teams.zip
# (Teams admin center or "Upload a custom app"). Usage: ./build.sh <TEAMS_APP_ID>
set -eu
cd "$(dirname "$0")"
[ $# -eq 1 ] || { echo "usage: $0 <TEAMS_APP_ID>" >&2; exit 1; }
tmp=$(mktemp -d)
sed "s/{{TEAMS_APP_ID}}/$1/g" manifest.json > "$tmp/manifest.json"
cp color.png outline.png "$tmp/"
rm -f pi-chan-teams.zip
python3 -c "import sys,zipfile; z=zipfile.ZipFile('pi-chan-teams.zip','w'); [z.write(f'$tmp/'+n, n) for n in ('manifest.json','color.png','outline.png')]"
rm -r "$tmp"
echo "pi-chan-teams.zip"
