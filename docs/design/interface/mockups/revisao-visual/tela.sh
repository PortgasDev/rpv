#!/bin/bash
# uso: tela.sh nome...  (renderiza telas/<nome>.js em out/<nome>.png, até 4 por vez)
S=/media/SSD/claude-tmp/claude-1000/s/234166283647/scratchpad/mock; cd "$S"
um(){ n=$1; printf '<!doctype html><meta charset=utf-8><link rel=stylesheet href=../rpv.css><body><script src=../icons.js></script><script src=../rpv.js></script><script src=%s.js></script>' "$n" > telas/$n.html
 nice -n 19 timeout 60 google-chrome --headless=new --disable-gpu --hide-scrollbars --allow-file-access-from-files --user-data-dir=/media/SSD/claude-tmp/claude-1000/s/234166283647/scratchpad/chrome-$n --window-size=2560,1440 --virtual-time-budget=6000 --screenshot=out/$n.png "file://$S/telas/$n.html" >/dev/null 2>&1
 rm -rf /media/SSD/claude-tmp/claude-1000/s/234166283647/scratchpad/chrome-$n
 magick out/$n.png -resize 1920x -quality 90 out/$n.v.jpg && echo "$n $(identify -format '%wx%h' out/$n.png)"; }
export -f um; export S; printf '%s\n' "$@" | xargs -P4 -I{} bash -c 'um {}'
