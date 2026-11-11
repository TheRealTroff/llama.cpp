#!/bin/bash
SP=/private/tmp/claude-501/-Users-troff-play/2bf66571-aac6-4eef-8078-2b7537aef967/scratchpad
echo "== E. ud pairwise decode KLD at width 8"
LINE=ud KSS="8" bash $SP/kld_splitk.sh > $SP/kld_splitk_ud.log 2>&1
grep -E "^---|Mean +KLD|Maximum KLD|99.9% +KLD|99.0% +KLD|Same top|RMS" $SP/kld_splitk_ud.log
echo "== F. controller config"
bash $SP/splitk_ctrl.sh
echo TAIL-DONE
