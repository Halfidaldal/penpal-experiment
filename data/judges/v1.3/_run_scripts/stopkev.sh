for p in $(pgrep -f "[r]un_kev.sh|[k]ev.serve|[1]1_system1"); do kill $p; done; sleep 3
pgrep -af "[r]un_kev|[k]ev.serve" || echo stopped
